import asyncio
from datetime import datetime, timezone
import logging
import time
from typing import Any, Dict, Optional
import httpx

logger = logging.getLogger(__name__)


class AssetState:
    def __init__(self, pair: str, default_price: float):
        self.pair = pair
        self.price = default_price
        self.anchor_price = default_price
        self.source = "Twelve Data Live"
        self.last_anchor_update = time.time()

        now_sec = int(time.time())
        self.candles: Dict[str, Dict[str, Any]] = {}
        for tf, secs in [("1m", 60), ("5m", 300), ("15m", 900)]:
            bucket_time = now_sec - (now_sec % secs)
            self.candles[tf] = {
                "time": bucket_time,
                "open": default_price,
                "high": default_price,
                "low": default_price,
                "close": default_price,
                "volume": 0.0,
            }


class LiveStreamer:
    """
    Institutional Real-Time Forex Market Streamer:
    - Dedicated to EURUSD=X, GBPUSD=X, USDJPY=X.
    - Primary Source: Twelve Data institutional live quotes (shared 15s cache, 8 req/min safe).
    - Zero Synthetic Drift: No artificial random walk or fake tick generation.
    - Strict UTC Unix Epoch timestamps for exact bucket synchronization.
    """

    QUOTEX_PAIRS = ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]

    TIMEFRAMES = {
        "1m": 60,
        "5m": 300,
        "15m": 900,
    }

    def __init__(self):
        self.states: Dict[str, AssetState] = {}
        self.is_running = False
        self._last_activity_ts: float = time.time()

    def touch_activity(self) -> None:
        self._last_activity_ts = time.time()

    def normalize_pair(self, pair: str) -> str:
        cleaned = pair.strip().upper().replace("/", "").replace("_OTC", "").replace("OTC", "")
        if cleaned.endswith("=X"):
            return cleaned
        if cleaned in {"EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "EURJPY", "GBPJPY", "NZDUSD", "USDCAD", "USDCHF"}:
            return f"{cleaned}=X"
        return cleaned

    def sync_external_bar(self, pair: str, tf: str, bar: Dict[str, Any]) -> None:
        """Synchronize AssetState candle & price directly from an institutional OHLC bar (0 API credits)."""
        norm = self.normalize_pair(pair)
        if tf not in self.TIMEFRAMES:
            return
        bar_time = int(bar["time"])
        close_p = float(bar["close"])
        open_p = float(bar["open"])
        high_p = float(bar["high"])
        low_p = float(bar["low"])
        vol = float(bar.get("volume", 0.0) or 0.0)

        if norm not in self.states:
            self.states[norm] = AssetState(norm, close_p)

        state = self.states[norm]
        state.anchor_price = close_p
        state.price = close_p
        state.last_anchor_update = time.time()

        now_sec = int(datetime.now(timezone.utc).timestamp())
        secs = self.TIMEFRAMES[tf]
        cur_bucket = now_sec - (now_sec % secs)
        if bar_time == cur_bucket:
            state.candles[tf] = {
                "time": cur_bucket,
                "open": open_p,
                "high": max(high_p, close_p),
                "low": min(low_p, close_p),
                "close": close_p,
                "volume": vol,
            }

    async def _get_db_fallback_price(self, pair: str) -> float:
        """Retrieve latest genuine closed candle price from DB as fallback."""
        try:
            from app.core.database import AsyncSessionLocal
            from app.models.schema import Candle
            from sqlalchemy import select, desc
            async with AsyncSessionLocal() as session:
                stmt = select(Candle.close).where(Candle.pair == pair).order_by(desc(Candle.timestamp)).limit(1)
                res = await session.execute(stmt)
                price = res.scalar_one_or_none()
                if price:
                    return float(price)
        except Exception:
            pass
        return 0.0

    def _apply_quote(self, pair: str, raw_price: float, source: str) -> None:
        p = float(raw_price)
        if p <= 0:
            return
        if pair not in self.states:
            self.states[pair] = AssetState(pair, p)
            self.states[pair].source = source
            return

        state = self.states[pair]
        # Authoritative Twelve Data feed should override stale/fallback quotes cleanly without clamping
        is_authoritative_upgrade = source == "Twelve Data Live" and (
            state.source != "Twelve Data Live" or (time.time() - state.last_anchor_update) > 90.0
        )
        max_jump = 0.0050  # Only guard against corrupt > 0.50% bad ticks on 1s updates
        if not is_authoritative_upgrade and state.price > 0 and abs(p - state.price) / state.price > max_jump:
            logger.warning(f"Clamped extreme outlier tick on {pair} ({source}): {p} -> {state.price}")
            step_dir = 1.0 if p > state.price else -1.0
            p = state.price + step_dir * (state.price * max_jump)

        state.anchor_price = p
        state.price = p
        state.source = source
        state.last_anchor_update = time.time()

    async def init_real_quotes(self):
        """Fetch genuine institutional quotes on boot before streaming begins."""
        from app.services.data_fetcher import data_fetcher

        td_prices = await data_fetcher.fetch_twelvedata_batch_prices()
        for pair, p in td_prices.items():
            if p > 0:
                self._apply_quote(pair, p, "Twelve Data Live")

        missing = [p for p in self.QUOTEX_PAIRS if p not in self.states or self.states[p].price <= 0]
        if missing:
            async with httpx.AsyncClient(timeout=4.0) as client:
                for pair in missing:
                    await self._fetch_yahoo_forex(client, pair)
                still_missing = [p for p in self.QUOTEX_PAIRS if p not in self.states or self.states[p].price <= 0]
                if still_missing:
                    await self._fetch_open_er_forex(client)

        for pair in self.QUOTEX_PAIRS:
            if pair not in self.states or self.states[pair].price <= 0:
                db_p = await self._get_db_fallback_price(pair)
                if db_p > 0:
                    self._apply_quote(pair, db_p, "Local DB Cache")

    def get_live_tick(self, pair: str, timeframe: str = "1m") -> Optional[Dict[str, Any]]:
        self.touch_activity()
        norm = self.normalize_pair(pair)
        state = self.states.get(norm)
        if not state:
            return None

        tf = timeframe.lower()
        if tf not in state.candles:
            tf = "1m"

        now_sec = int(datetime.now(timezone.utc).timestamp())
        self._update_candle_buckets(state, now_sec)

        c = state.candles[tf]
        dec = 3 if norm.endswith("JPY=X") else 5

        return {
            "status": "success",
            "pair": norm,
            "timeframe": tf,
            "source": state.source,
            "price": round(state.price, dec),
            "candle": {
                "time": c["time"],
                "open": round(c["open"], dec),
                "high": round(c["high"], dec),
                "low": round(c["low"], dec),
                "close": round(c["close"], dec),
                "volume": round(c["volume"], 2),
            },
            "timestamp": datetime.fromtimestamp(c["time"], tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    async def _fetch_yahoo_forex(self, client: httpx.AsyncClient, pair: str):
        """Fallback Yahoo quote sync (only when Twelve Data is unavailable)."""
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{pair}?interval=1m&range=1d"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        try:
            resp = await client.get(url, headers=headers, timeout=3.0)
            if resp.status_code == 200:
                data = resp.json()
                result = data.get("chart", {}).get("result", [])
                if result:
                    meta = result[0].get("meta", {})
                    reg_price = meta.get("regularMarketPrice")
                    if reg_price is not None:
                        self._apply_quote(pair, float(reg_price), "Yahoo Finance Fallback")
        except Exception as e:
            logger.debug(f"Yahoo forex quote sync error for {pair}: {e}")

    async def _fetch_open_er_forex(self, client: httpx.AsyncClient):
        """Fallback open.er-api.com spot quote sync."""
        url = "https://open.er-api.com/v6/latest/USD"
        try:
            resp = await client.get(url, timeout=3.5)
            if resp.status_code == 200:
                rates = resp.json().get("rates", {})
                if rates:
                    if "EUR" in rates and float(rates["EUR"]) > 0:
                        self._apply_quote("EURUSD=X", 1.0 / float(rates["EUR"]), "ER-API Fallback")
                    if "GBP" in rates and float(rates["GBP"]) > 0:
                        self._apply_quote("GBPUSD=X", 1.0 / float(rates["GBP"]), "ER-API Fallback")
                    if "JPY" in rates and float(rates["JPY"]) > 0:
                        self._apply_quote("USDJPY=X", float(rates["JPY"]), "ER-API Fallback")
        except Exception as e:
            logger.debug(f"Open.er-api fallback sync error: {e}")

    async def _sync_external_anchors(self):
        """
        Sync institutional FX quotes while strictly respecting Twelve Data free-tier rate limits
        (8 req/min, 800 req/day). Only refreshes Twelve Data batch quotes when clients are active.
        """
        from app.api.websockets import market_ws_manager
        from app.services.data_fetcher import data_fetcher

        async with httpx.AsyncClient() as client:
            while self.is_running:
                try:
                    has_ws_clients = len(market_ws_manager.active_connections) > 0
                    recently_active = (time.time() - self._last_activity_ts) < 60.0

                    if has_ws_clients or recently_active:
                        td_prices = await data_fetcher.fetch_twelvedata_batch_prices()
                        if td_prices:
                            for pair, p in td_prices.items():
                                if p > 0:
                                    self._apply_quote(pair, p, "Twelve Data Live")
                        else:
                            # Fallback only if Twelve Data failed / rate-limited
                            await asyncio.gather(
                                *[self._fetch_yahoo_forex(client, fx) for fx in self.QUOTEX_PAIRS],
                                return_exceptions=True,
                            )
                except Exception as e:
                    logger.debug(f"Anchor sync loop error: {e}")

                await asyncio.sleep(20.0)

    def _update_candle_buckets(self, state: AssetState, now_sec: int):
        """Update active candles across 1m, 5m, 15m strictly from genuine live price (zero drift)."""
        for tf, secs in self.TIMEFRAMES.items():
            bucket_time = now_sec - (now_sec % secs)
            c = state.candles.get(tf)

            if not c or c["time"] != bucket_time:
                prev_close = c["close"] if c else state.price
                state.candles[tf] = {
                    "time": bucket_time,
                    "open": prev_close,
                    "high": max(prev_close, state.price),
                    "low": min(prev_close, state.price),
                    "close": state.price,
                    "volume": 0.0,
                }
            else:
                c["high"] = max(c["high"], state.price)
                c["low"] = min(c["low"], state.price)
                c["close"] = state.price

    async def _streaming_loop(self):
        """Main 1-second live broadcasting loop (zero synthetic drift)."""
        from app.api.websockets import market_ws_manager, ws_manager

        logger.info("Started Institutional Live Forex Streamer (Twelve Data Primary, Zero Synthetic Drift).")

        while self.is_running:
            t0 = time.time()
            now_sec = int(datetime.now(timezone.utc).timestamp())

            ticks_payload: Dict[str, Any] = {}

            for pair, state in self.states.items():
                self._update_candle_buckets(state, now_sec)

                dec = 3 if "JPY" in pair else 5
                ticks_payload[pair] = {
                    "price": round(state.price, dec),
                    "anchor": round(state.anchor_price, dec),
                    "source": state.source,
                    "candles": {
                        tf: {
                            "time": c["time"],
                            "open": round(c["open"], dec),
                            "high": round(c["high"], dec),
                            "low": round(c["low"], dec),
                            "close": round(c["close"], dec),
                            "volume": round(c["volume"], 2),
                        }
                        for tf, c in state.candles.items()
                    },
                }

            msg = {
                "event": "MARKET_TICK",
                "timestamp": datetime.fromtimestamp(now_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "ticks": ticks_payload,
            }

            try:
                await market_ws_manager.broadcast(msg)
            except Exception as e:
                logger.debug(f"Market broadcast error: {e}")

            try:
                await ws_manager.broadcast(msg)
            except Exception as e:
                logger.debug(f"Signals ws broadcast error: {e}")

            elapsed = time.time() - t0
            sleep_time = max(0.05, 1.0 - elapsed)
            await asyncio.sleep(sleep_time)

    async def start(self):
        self.is_running = True
        logger.info("Initializing LiveStreamer background tasks...")
        await self.init_real_quotes()
        anchor_task = asyncio.create_task(self._sync_external_anchors())
        stream_task = asyncio.create_task(self._streaming_loop())

        try:
            await asyncio.gather(anchor_task, stream_task)
        except asyncio.CancelledError:
            self.is_running = False
            anchor_task.cancel()
            stream_task.cancel()
            logger.info("LiveStreamer stopped.")


live_streamer = LiveStreamer()
