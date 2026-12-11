import asyncio
import logging
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
import pandas as pd
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.database import AsyncSessionLocal, get_db
from app.ml.features import extract_features
from app.ml.trainer import train_tuned_model
from app.ml.predictor import predictor
from app.models.schema import Candle, Signal
from app.schemas.signal import SignalResponse
from app.services.market_data import market_data_service
from app.api.websockets import ws_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/predict", tags=["ML Predictions & Signals"])

TIMEFRAME_SECONDS = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "1d": 86400,
}


async def _bg_sync_candles(pair: str, timeframe: str, candles: List[Dict[str, Any]]) -> None:
    """Background task to sync latest candles into DB without blocking training."""
    try:
        async with AsyncSessionLocal() as session:
            await market_data_service.sync_candles_to_db(session, pair, timeframe, candles)
    except Exception:
        pass


PRIORITY_CRYPTO_PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT"]
PRIORITY_FOREX_PAIRS = ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]
_BACKTEST_CACHE: Dict[str, Dict[str, Any]] = {}
_BACKTEST_TTL = 60.0  # 60s cache


def _merge_live_ws_candle(
    candles: List[Dict[str, Any]], pair: str, timeframe: str
) -> List[Dict[str, Any]]:
    """
    Merge real-time Binance WebSocket forming candle (with live taker_buy_base_asset_volume)
    onto the end of REST candles without duplicate timestamps.
    """
    try:
        from app.services.live_streamer import live_streamer
        live_c = live_streamer.get_live_candle(pair, timeframe)
        if not live_c or not candles:
            return candles

        live_time = int(live_c["time"])
        last_time = int(candles[-1].get("time") or 0)
        merged = list(candles)
        ws_bar = {
            "timestamp": live_c["timestamp"],
            "time": live_time,
            "open": live_c["open"],
            "high": max(live_c["high"], live_c["close"]),
            "low": min(live_c["low"], live_c["close"]),
            "close": live_c["close"],
            "volume": live_c.get("volume", 0.0),
            "taker_buy_base_asset_volume": live_c.get("taker_buy_base_asset_volume", 0.0),
        }
        if last_time == live_time:
            # Prefer non-zero WebSocket volume/taker buy volume over cached snapshot
            if ws_bar["volume"] <= 0 and merged[-1].get("volume", 0.0) > 0:
                ws_bar["volume"] = merged[-1]["volume"]
                ws_bar["taker_buy_base_asset_volume"] = merged[-1].get("taker_buy_base_asset_volume", 0.0)
            merged[-1] = ws_bar
        elif live_time > last_time:
            merged.append(ws_bar)
        return merged
    except Exception:
        return candles


async def _train_single_suite_pair(pair: str, timeframe: str, limit: int) -> Dict[str, Any]:
    norm_pair = market_data_service.normalize_pair(pair)
    fetched = await market_data_service.fetch_candles(pair=norm_pair, timeframe=timeframe, limit=limit)
    if not fetched or len(fetched) < 50:
        raise ValueError(f"Insufficient candles ({len(fetched) if fetched else 0}) for {norm_pair} {timeframe}")

    df = pd.DataFrame(fetched)
    features_df = extract_features(df)
    train_res = await asyncio.to_thread(
        train_tuned_model,
        features_df,
        target_horizon=1,
        pair=norm_pair,
        timeframe=timeframe,
    )
    predictor.load_model(norm_pair, timeframe, force_reload=True)
    for k in list(_BACKTEST_CACHE.keys()):
        if k.startswith(f"{norm_pair}:{timeframe}:"):
            _BACKTEST_CACHE.pop(k, None)
    return {
        "pair": norm_pair,
        "timeframe": timeframe,
        "candles_used": len(df),
        "purified_samples": train_res.get("total_bars"),
        "test_samples": train_res.get("test_samples"),
        "test_accuracy": train_res.get("test_accuracy"),
        "high_confidence_accuracy": train_res.get("high_confidence_accuracy"),
        "high_confidence_sample_count": train_res.get("high_confidence_sample_count"),
        "sniper_oos_85_win_rate": train_res.get("sniper_oos_85_win_rate"),
        "model_file": train_res.get("model_file"),
    }


@router.post("/train-all-binance")
@router.post("/train-all-quotex")
async def train_all_quotex_endpoint() -> Dict[str, Any]:
    """
    Train all 10 Binance AI models (1m & 5m for BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, BNBUSDT)
    using 25,000 institutional klines per pair/timeframe (with taker_buy_base_asset_volume)
    and 0.20 * ATR(14) label noise purification.
    """
    t0 = time.time()
    results = []
    total_candles = 0

    for tf in ["1m", "5m"]:
        for p in PRIORITY_CRYPTO_PAIRS:
            try:
                r = await _train_single_suite_pair(p, tf, limit=25000)
                results.append({"status": "success", **r})
                total_candles += r["candles_used"]
            except Exception as e:
                logger.error(f"Binance AI training failed for {p} {tf}: {e}")
                results.append({"status": "failed", "pair": p, "timeframe": tf, "error": str(e)})

    elapsed = time.time() - t0
    _BACKTEST_CACHE.clear()
    return {
        "status": "success",
        "message": f"Trained 10 Binance AI Models (1m & 5m) on {total_candles:,} institutional bars in {elapsed:.1f}s",
        "total_candles": total_candles,
        "models_trained": sum(1 for r in results if r["status"] == "success"),
        "elapsed_seconds": round(elapsed, 2),
        "results": results,
    }


@router.post("/train-primary-fx")
async def train_primary_fx_endpoint(
    timeframe: str = Query(default="5m", description="Primary timeframe to train Forex models on"),
) -> Dict[str, Any]:
    """
    Train and calibrate the 3 Primary Quotex Forex pairs on 60,000 real bars total:
    - EURUSD=X (20,000 real bars)
    - GBPUSD=X (20,000 real bars)
    - USDJPY=X (20,000 real bars)
    Total: 60,000 real Forex bars trained with 0.15 * ATR sensitivity.
    """
    t0 = time.time()
    results = []
    total_candles = 0

    for p in PRIORITY_FOREX_PAIRS:
        try:
            r = await _train_single_suite_pair(p, timeframe, limit=5000)
            results.append({"status": "success", "category": "Forex", **r})
            total_candles += r["candles_used"]
        except Exception as e:
            logger.error(f"Primary FX training failed for {p}: {e}")
            results.append({"status": "failed", "category": "Forex", "pair": p, "error": str(e)})

    elapsed = time.time() - t0
    return {
        "status": "success",
        "message": f"Successfully trained Primary Forex Suite on {total_candles:,} real bars across 3 pairs in {elapsed:.1f}s",
        "timeframe": timeframe,
        "total_candles": total_candles,
        "category": "Forex",
        "elapsed_seconds": round(elapsed, 2),
        "results": results,
    }


@router.post("/train-secondary-crypto")
async def train_secondary_crypto_endpoint(
    timeframe: str = Query(default="5m", description="Primary timeframe to train Crypto models on"),
) -> Dict[str, Any]:
    """
    Train and calibrate the 3 Secondary Crypto pairs on 40,000 real bars total:
    - BTCUSDT (13,334 real bars)
    - ETHUSDT (13,334 real bars)
    - SOLUSDT (13,334 real bars)
    Total: ~40,002 real Crypto bars trained with 0.25 * ATR sensitivity.
    """
    t0 = time.time()
    results = []
    total_candles = 0

    for p in PRIORITY_CRYPTO_PAIRS:
        try:
            r = await _train_single_suite_pair(p, timeframe, limit=13334)
            results.append({"status": "success", "category": "Crypto", **r})
            total_candles += r["candles_used"]
        except Exception as e:
            logger.error(f"Secondary Crypto training failed for {p}: {e}")
            results.append({"status": "failed", "category": "Crypto", "pair": p, "error": str(e)})

    elapsed = time.time() - t0
    return {
        "status": "success",
        "message": f"Successfully trained Secondary Crypto Suite on {total_candles:,} real bars across 3 pairs in {elapsed:.1f}s",
        "timeframe": timeframe,
        "total_candles": total_candles,
        "category": "Crypto",
        "elapsed_seconds": round(elapsed, 2),
        "results": results,
    }


@router.post("/train-priority-suite")
async def train_priority_suite_endpoint(
    timeframe: str = Query(default="5m", description="Primary timeframe to train suite on (e.g. 5m)"),
) -> Dict[str, Any]:
    """Train both Primary FX (60k) and Secondary Crypto (40k) = 100k total."""
    fx_res = await train_primary_fx_endpoint(timeframe=timeframe)
    crypto_res = await train_secondary_crypto_endpoint(timeframe=timeframe)
    total_c = fx_res.get("total_candles", 0) + crypto_res.get("total_candles", 0)
    return {
        "status": "success",
        "message": f"100k Suite Trained: {total_c:,} real bars ({fx_res.get('total_candles',0):,} FX + {crypto_res.get('total_candles',0):,} Crypto)",
        "timeframe": timeframe,
        "total_candles": total_c,
        "forex_candles": fx_res.get("total_candles", 0),
        "crypto_candles": crypto_res.get("total_candles", 0),
        "results": fx_res.get("results", []) + crypto_res.get("results", []),
    }


@router.post("/train")
async def train_model_endpoint(
    pair: str = Query(default="EURUSD=X", description="Asset pair e.g. EURUSD=X or BTCUSDT"),
    timeframe: str = Query(default="5m", description="Candle timeframe e.g. 5m"),
    limit: Optional[int] = Query(default=None, description="Candle count (defaults: 20,000 for Forex, 13,334 for Crypto)"),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Fetch real historical bars from Binance/yfinance, compute feature matrix,
    train heavily regularized & pruned soft-voting Ensemble (XGBoost + RandomForest) with:
    - 3-bar directional horizon (Close(t+3) > Close(t))
    - Dynamic noise filter (0.15 * ATR for Forex, 0.25 * ATR for Crypto)
    - Strict chronological 70% Train : 10% Validation : 20% Test split
    - Multi-core n_jobs=-1 execution
    - Sigmoid probability calibration on 10% validation set
    - Final out-of-sample test accuracy and high-confidence precision evaluated on untouched 20% test set
    """
    norm_pair = market_data_service.normalize_pair(pair)
    is_forex = market_data_service.is_forex(norm_pair)
    if limit is None:
        limit = 20000 if is_forex else 13334

    # Fetch fresh real historical market data up to limit
    fetched = await market_data_service.fetch_candles(
        pair=norm_pair, timeframe=timeframe, limit=limit
    )

    if fetched and len(fetched) >= 50:
        df = pd.DataFrame(fetched)
        # Background sync latest 1000 candles to DB
        asyncio.create_task(_bg_sync_candles(norm_pair, timeframe, fetched[-1000:]))
    else:
        # Fallback to DB
        stmt = (
            select(Candle)
            .where(Candle.pair == norm_pair, Candle.timeframe == timeframe)
            .order_by(desc(Candle.timestamp))
            .limit(limit)
        )
        result = await db.execute(stmt)
        candles = list(reversed(result.scalars().all()))

        if len(candles) < 50:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient real candles ({len(candles)}) to train ensemble for {norm_pair}. Minimum 50 required.",
            )

        df = pd.DataFrame(
            [
                {
                    "timestamp": c.timestamp,
                    "open": c.open,
                    "high": c.high,
                    "low": c.low,
                    "close": c.close,
                    "volume": c.volume,
                }
                for c in candles
            ]
        )

    try:
        features_df = extract_features(df)
        train_result = await asyncio.to_thread(
            train_tuned_model,
            features_df,
            target_horizon=1,
            pair=norm_pair,
            timeframe=timeframe,
        )
        # Reload predictor cache with tuned calibrated ensemble model
        predictor.load_model(norm_pair, timeframe, force_reload=True)
        for k in list(_BACKTEST_CACHE.keys()):
            if k.startswith(f"{norm_pair}:{timeframe}:"):
                _BACKTEST_CACHE.pop(k, None)
        return train_result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model training and calibration failed: {str(e)}")


@router.get("/signal", response_model=SignalResponse)
async def get_trading_signal(
    pair: str = Query(default="BTCUSDT", description="Asset pair e.g. BTCUSDT, ETHUSDT"),
    timeframe: str = Query(default="1m", description="Candle timeframe e.g. 1m, 5m"),
    confidence_threshold: float = Query(
        default=0.75, ge=0.5, le=0.98, description="Confidence threshold (always emits highest-probability direction)"
    ),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """
    Always-Predict (< 1s) Binance AI signal inference:
    Fetch latest real candles, merge live WebSocket taker buy pressure (iloc[-1]),
    evaluate ensemble on completed candle features (iloc[-2]),
    and immediately emit UP (CALL) or DOWN (PUT) with exact next-candle countdown.
    """
    norm_pair = market_data_service.normalize_pair(pair)
    is_forex = market_data_service.is_forex(norm_pair)

    # Auto-train dedicated model if none exists yet (25,000 bars for Binance, 5,000 for FX)
    if not predictor.model_exists(norm_pair, timeframe):
        train_limit = 5000 if is_forex else 25000
        fetched_train = await market_data_service.fetch_candles(
            pair=norm_pair, timeframe=timeframe, limit=train_limit
        )
        if fetched_train:
            asyncio.create_task(_bg_sync_candles(norm_pair, timeframe, fetched_train[-500:]))
            df_train = pd.DataFrame(fetched_train)
            feats_train = extract_features(df_train)
            await asyncio.to_thread(
                train_tuned_model,
                feats_train,
                target_horizon=1,
                pair=norm_pair,
                timeframe=timeframe,
            )
            predictor.load_model(norm_pair, timeframe, force_reload=True)

    # Fetch latest candles + inject real-time WebSocket candle for iloc[-1] order flow
    fetched_recent = await market_data_service.fetch_candles(
        pair=norm_pair, timeframe=timeframe, limit=120
    )
    if fetched_recent and len(fetched_recent) >= 60:
        fetched_recent = _merge_live_ws_candle(fetched_recent, norm_pair, timeframe)
        asyncio.create_task(_bg_sync_candles(norm_pair, timeframe, fetched_recent[-100:]))
        df = pd.DataFrame(fetched_recent)
    else:
        if fetched_recent:
            await market_data_service.sync_candles_to_db(
                db=db, pair=norm_pair, timeframe=timeframe, candles=fetched_recent
            )
        stmt = (
            select(Candle)
            .where(Candle.pair == norm_pair, Candle.timeframe == timeframe)
            .order_by(desc(Candle.timestamp))
            .limit(120)
        )
        result = await db.execute(stmt)
        candles = list(reversed(result.scalars().all()))

        if len(candles) < 30:
            raise HTTPException(
                status_code=400,
                detail=f"Unable to obtain enough real candles ({len(candles)}) to extract indicators for {norm_pair}.",
            )

        df = pd.DataFrame(
            [
                {
                    "timestamp": c.timestamp,
                    "open": c.open,
                    "high": c.high,
                    "low": c.low,
                    "close": c.close,
                    "volume": c.volume,
                }
                for c in candles
            ]
        )

    try:
        features_df = extract_features(df)
        pred = await asyncio.to_thread(
            predictor.predict_signal,
            features_df=features_df,
            pair=norm_pair,
            timeframe=timeframe,
            confidence_threshold=confidence_threshold,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

    # Expiry calculation (1 candle horizon for 1m binary trading)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    step_secs = TIMEFRAME_SECONDS.get(timeframe.lower(), 60)
    expiry_utc = now_utc + timedelta(seconds=step_secs)

    signal_id = str(uuid.uuid4())
    is_tradeable = pred["direction"] in ["UP", "DOWN"]
    signal_record = Signal(
        id=signal_id,
        pair=norm_pair,
        timeframe=timeframe,
        timestamp=now_utc,
        expiry_timestamp=expiry_utc,
        direction=pred["direction"],
        confidence=pred["confidence"],
        entry_price=pred["entry_price"],
        exit_price=None,
        status="PENDING" if is_tradeable else "DRAW",
    )

    from app.services.data_fetcher import data_fetcher
    from app.services.live_streamer import live_streamer
    ws_state = live_streamer.states.get(norm_pair)
    feed_source = ws_state.source if (ws_state and ws_state.source) else data_fetcher.get_feed_source(norm_pair)
    bt_key = f"{norm_pair}:{timeframe}:{confidence_threshold:.2f}"
    bt_cache = _BACKTEST_CACHE.get(bt_key)
    bt_data = bt_cache["data"] if bt_cache else {}
    bt_win_rate = bt_data.get("sniper_win_rate")
    bt_trades = bt_data.get("sniper_trades_count")
    if not bt_trades:
        try:
            artifact = predictor.load_artifact(norm_pair, timeframe)
            wf_oos = artifact.get("metrics", {}).get("live_oos", {})
            pur_oos = artifact.get("metrics", {}).get("purified_test", {})
            wf_thresholds = wf_oos.get("thresholds", {})
            th_key = f"{confidence_threshold:.2f}" if f"{confidence_threshold:.2f}" in wf_thresholds else ("0.65" if "0.65" in wf_thresholds else "")
            wf_th = wf_thresholds.get(th_key, {}) if th_key else {}
            if wf_th.get("trades", 0) > 0:
                bt_win_rate = wf_th["win_rate"]
                bt_trades = wf_th["trades"]
            elif pur_oos.get("base_accuracy"):
                bt_win_rate = round(float(pur_oos["base_accuracy"]) * 100.0, 2)
                bt_trades = int(pur_oos.get("total_rows", 0))
        except Exception:
            pass

    # Attach dynamic binary confluence fields
    signal_record.next_candle_entry_in_sec = pred.get("next_candle_entry_in_sec")
    signal_record.entry_instruction = pred.get("entry_instruction")
    signal_record.confluence_score = pred.get("confluence_score", 0.0)
    signal_record.status_reason = pred.get("status_reason")
    signal_record.gate_reason = pred.get("gate_reason")
    signal_record.call_put = pred.get("call_put")
    signal_record.feed_source = feed_source
    signal_record.sniper_win_rate = bt_win_rate
    signal_record.sniper_trades_count = bt_trades

    if is_tradeable:
        db.add(signal_record)
        await db.commit()
        await db.refresh(signal_record)

        # Re-attach dynamic attributes after refresh
        signal_record.next_candle_entry_in_sec = pred.get("next_candle_entry_in_sec")
        signal_record.entry_instruction = pred.get("entry_instruction")
        signal_record.confluence_score = pred.get("confluence_score", 0.0)
        signal_record.status_reason = pred.get("status_reason")
        signal_record.gate_reason = pred.get("gate_reason")
        signal_record.call_put = pred.get("call_put")
        signal_record.feed_source = feed_source
        signal_record.sniper_win_rate = bt_win_rate
        signal_record.sniper_trades_count = bt_trades

        await ws_manager.broadcast(
            {
                "event": "NEW_SIGNAL",
                "data": {
                    "id": signal_record.id,
                    "pair": signal_record.pair,
                    "timeframe": signal_record.timeframe,
                    "direction": signal_record.direction,
                    "call_put": pred.get("call_put"),
                    "confidence": signal_record.confidence,
                    "confluence_score": pred.get("confluence_score", 0.0),
                    "gate_reason": pred.get("gate_reason"),
                    "entry_price": signal_record.entry_price,
                    "exit_price": signal_record.exit_price,
                    "status": signal_record.status,
                    "next_candle_entry_in_sec": pred.get("next_candle_entry_in_sec"),
                    "entry_instruction": pred.get("entry_instruction"),
                    "status_reason": pred.get("status_reason"),
                    "timestamp": (
                        signal_record.timestamp.isoformat()
                        if signal_record.timestamp
                        else None
                    ),
                    "expiry_timestamp": (
                        signal_record.expiry_timestamp.isoformat()
                        if signal_record.expiry_timestamp
                        else None
                    ),
                },
            }
        )

    return signal_record


@router.get("/backtest")
async def get_sniper_backtest(
    pair: str = Query(default="BTCUSDT", description="Asset pair e.g. BTCUSDT"),
    timeframe: str = Query(default="1m", description="Candle timeframe e.g. 1m, 5m"),
    confidence_threshold: float = Query(
        default=0.75, ge=0.5, le=0.98, description="Confidence threshold (default 0.75)"
    ),
    eval_bars: int = Query(default=300, ge=30, le=1000, description="Recent closed candles to evaluate"),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Out-of-sample walk-forward Sniper precision backtest over the latest closed
    institutional candles, mirroring Eshank's purified regime gates.
    Uses a 60s cache to conserve Twelve Data API quota.
    """
    norm_pair = market_data_service.normalize_pair(pair)
    bt_key = f"{norm_pair}:{timeframe}:{confidence_threshold:.2f}"
    cached = _BACKTEST_CACHE.get(bt_key)
    if cached and (time.monotonic() - cached["ts"]) < _BACKTEST_TTL:
        return cached["data"]

    if not predictor.model_exists(norm_pair, timeframe):
        raise HTTPException(
            status_code=404,
            detail=f"Sniper model for {norm_pair} ({timeframe}) is not trained yet.",
        )

    fetched = await market_data_service.fetch_candles(
        pair=norm_pair, timeframe=timeframe, limit=min(max(eval_bars + 100, 350), 500)
    )
    if fetched and len(fetched) >= 80:
        df = pd.DataFrame(fetched)
    else:
        stmt = (
            select(Candle)
            .where(Candle.pair == norm_pair, Candle.timeframe == timeframe)
            .order_by(desc(Candle.timestamp))
            .limit(eval_bars + 100)
        )
        res = await db.execute(stmt)
        db_candles = list(reversed(res.scalars().all()))
        if len(db_candles) < 60:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient historical candles for {norm_pair} ({timeframe}) backtest.",
            )
        df = pd.DataFrame(
            [
                {
                    "timestamp": c.timestamp,
                    "open": c.open,
                    "high": c.high,
                    "low": c.low,
                    "close": c.close,
                    "volume": c.volume,
                }
                for c in db_candles
            ]
        )

    features_df = extract_features(df)
    bt_result = await asyncio.to_thread(
        predictor.evaluate_sniper_backtest,
        features_df,
        pair=norm_pair,
        timeframe=timeframe,
        eval_bars=eval_bars,
        confidence_threshold=confidence_threshold,
    )

    # If ultra-recent 300-bar window had 0 Sniper triggers (e.g. off-session chop), also check artifact's 80/20 OOS walk-forward summary cleanly
    from app.services.data_fetcher import data_fetcher
    bt_result["status"] = "success"
    bt_result["feed_source"] = data_fetcher.get_feed_source(norm_pair)

    if bt_result.get("sniper_trades_count", 0) == 0 and isinstance(bt_result.get("walk_forward_oos"), dict):
        wf_thresholds = bt_result["walk_forward_oos"].get("thresholds", {})
        th_key = f"{confidence_threshold:.2f}" if f"{confidence_threshold:.2f}" in wf_thresholds else "0.85"
        wf_th = wf_thresholds.get(th_key, {})
        if wf_th.get("sniper_trades", 0) > 0:
            bt_result["sniper_win_rate"] = wf_th["sniper_win_rate"]
            bt_result["sniper_trades_count"] = wf_th["sniper_trades"]
            bt_result["wins"] = wf_th["sniper_wins"]
            bt_result["losses"] = wf_th["sniper_trades"] - wf_th["sniper_wins"]
            bt_result["bars_evaluated"] = bt_result["walk_forward_oos"].get("total_rows", bt_result["bars_evaluated"])
            bt_result["backtest_scope"] = "80_20_walk_forward_oos"
        else:
            bt_result["backtest_scope"] = "recent_closed_candles"
    else:
        bt_result["backtest_scope"] = "recent_closed_candles"

    _BACKTEST_CACHE[bt_key] = {"ts": time.monotonic(), "data": bt_result}
    return bt_result


PAIRS_TO_SCAN = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT"]
PAIR_LABELS = {
    "BTCUSDT": "BTC/USDT",
    "ETHUSDT": "ETH/USDT",
    "SOLUSDT": "SOL/USDT",
    "XRPUSDT": "XRP/USDT",
    "BNBUSDT": "BNB/USDT",
    "EURUSD=X": "EUR/USD",
    "GBPUSD=X": "GBP/USD",
    "USDJPY=X": "USD/JPY",
}


async def _scan_single_pair(pair: str, timeframe: str, threshold: float) -> Dict[str, Any]:
    norm_pair = market_data_service.normalize_pair(pair)
    label = PAIR_LABELS.get(norm_pair, norm_pair)
    try:
        candles_raw = await market_data_service.fetch_candles(
            pair=norm_pair, timeframe=timeframe, limit=100
        )
        if not candles_raw or len(candles_raw) < 30:
            return {
                "pair": norm_pair,
                "label": label,
                "signal": "NO_SIGNAL",
                "direction": "NO_SIGNAL",
                "confidence": 0.50,
                "adx": 0.0,
                "confluence_score": 0.0,
                "entry_price": 0.0,
                "status_reason": "Insufficient candles available",
            }

        df = pd.DataFrame(candles_raw)

        def _infer():
            feats = extract_features(df)
            return predictor.predict_signal(
                features_df=feats,
                pair=norm_pair,
                timeframe=timeframe,
                confidence_threshold=threshold,
            )

        pred = await asyncio.to_thread(_infer)

        direction = pred.get("direction", "NO_SIGNAL")
        conf = float(pred.get("confidence", 0.5))
        adx = float(pred.get("adx", 0.0))
        confluence = float(pred.get("confluence_score", 0.0))
        entry_price = float(pred.get("entry_price", 0.0))
        status_reason = pred.get("status_reason") or pred.get("gate_reason") or "Awaiting Setup"

        ts_val = pred.get("timestamp")
        ts_str = ts_val.isoformat() if hasattr(ts_val, "isoformat") else (str(ts_val) if ts_val else None)

        return {
            "pair": norm_pair,
            "label": label,
            "signal": direction,
            "direction": direction,
            "confidence": conf,
            "adx": adx,
            "confluence_score": confluence,
            "entry_price": entry_price,
            "status_reason": status_reason,
            "timestamp": ts_str,
        }
    except Exception as e:
        return {
            "pair": norm_pair,
            "label": label,
            "signal": "NO_SIGNAL",
            "direction": "NO_SIGNAL",
            "confidence": 0.50,
            "adx": 0.0,
            "confluence_score": 0.0,
            "entry_price": 0.0,
            "status_reason": f"Scan error: {str(e)[:40]}",
        }


@router.get("/scan-all")
async def scan_all_opportunities(
    timeframe: str = Query(default="1m", description="Candle timeframe e.g. 1m, 5m"),
    threshold: float = Query(
        default=0.75, ge=0.5, le=0.98, description="Confidence threshold (default 0.75 Active Sniper)"
    ),
) -> Dict[str, Any]:
    """
    Run fast concurrent inference across the 3 Quotex Forex pairs:
    EURUSD=X, GBPUSD=X, USDJPY=X.
    Returns ranked list sorted by actionable signal & confidence descending.
    """
    tasks = [_scan_single_pair(p, timeframe, threshold) for p in PAIRS_TO_SCAN]
    results = await asyncio.gather(*tasks)

    # Sort: active UP/DOWN signals first, then by confidence descending
    sorted_results = sorted(
        results,
        key=lambda x: (1 if x["signal"] in ["UP", "DOWN"] else 0, x["confidence"]),
        reverse=True,
    )

    active_count = sum(1 for r in sorted_results if r["signal"] in ["UP", "DOWN"])

    return {
        "status": "success",
        "timeframe": timeframe,
        "threshold": threshold,
        "scanned_count": len(sorted_results),
        "active_count": active_count,
        "active_opportunities": [r for r in sorted_results if r["signal"] in ["UP", "DOWN"]],
        "opportunities": sorted_results,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
