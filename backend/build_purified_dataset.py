"""
build_purified_dataset.py
Standalone Institutional 25,000-Bar Binance Dataset Builder, Purification Pipeline & Model Trainer.

1. Paginates backwards on official Binance REST API (/api/v3/klines) to collect
   25,000 gap-free 1m and 5m candles (including taker_buy_base_asset_volume order flow)
   for BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, and BNBUSDT.
2. Saves raw snapshots to backend/data/raw/{pair}_{timeframe}.csv.
3. Engineers order-flow, candlestick microstructure, EMA(5/13/34), RSI(7), Stochastic,
   MACD acceleration, and Bollinger %B features.
4. Purifies training labels by dropping flat zero-move noise (|close[t+1] - close[t]| < 0.20 * ATR(14)),
   saves purified matrices to backend/data/purified/{pair}_{timeframe}_purified.csv,
   and trains calibrated XGBoost + RandomForest ensembles on strict 80/20 chronological split.
"""

import argparse
import asyncio
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.features import extract_features
from app.ml.trainer import train_tuned_model
from app.services.data_fetcher import data_fetcher

RAW_DIR = BACKEND_DIR / "data" / "raw"
PURIFIED_DIR = BACKEND_DIR / "data" / "purified"

TARGETS: List[Tuple[str, str, str]] = [
    ("BTCUSDT", "BTCUSDT", "1m"),
    ("BTCUSDT", "BTCUSDT", "5m"),
    ("ETHUSDT", "ETHUSDT", "1m"),
    ("ETHUSDT", "ETHUSDT", "5m"),
    ("SOLUSDT", "SOLUSDT", "1m"),
    ("SOLUSDT", "SOLUSDT", "5m"),
    ("XRPUSDT", "XRPUSDT", "1m"),
    ("XRPUSDT", "XRPUSDT", "5m"),
    ("BNBUSDT", "BNBUSDT", "1m"),
    ("BNBUSDT", "BNBUSDT", "5m"),
]


def _fmt_bucket(th_data: Dict[str, Any], use_sniper: bool = False) -> str:
    n_key = "sniper_trades" if use_sniper else "trades"
    wr_key = "sniper_win_rate" if use_sniper else "win_rate"
    n = th_data.get(n_key, 0)
    wr = th_data.get(wr_key, 0.0)
    if n == 0:
        return "   - (0)"
    return f"{wr:5.1f}% ({n})"


async def build_and_train_all(use_cached_raw: bool = False, bar_limit: int = 25000) -> List[Dict[str, Any]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PURIFIED_DIR.mkdir(parents=True, exist_ok=True)

    reports: List[Dict[str, Any]] = []
    t_start = time.time()

    print("=" * 108)
    print(f" TOP-NOTCH {bar_limit:,}-BAR BINANCE ORDER-FLOW DATASET & CALIBRATED ENSEMBLE PIPELINE (10 MODELS)")
    print("=" * 108)

    for idx, (pair_api, pair_short, tf) in enumerate(TARGETS):
        raw_csv_path = RAW_DIR / f"{pair_short}_{tf}.csv"
        df_raw: pd.DataFrame

        if use_cached_raw and raw_csv_path.exists():
            print(f"\n[{idx + 1}/{len(TARGETS)}] Loading cached Binance snapshot: {raw_csv_path.name} ...", flush=True)
            df_raw = pd.read_csv(raw_csv_path)
        else:
            print(f"\n[{idx + 1}/{len(TARGETS)}] Paginating {bar_limit:,} Binance {tf} klines for {pair_short} ...", flush=True)
            bars = await data_fetcher.fetch_binance_raw_ohlcv(
                pair=pair_api, timeframe=tf, limit=bar_limit
            )
            if bars:
                df_raw = pd.DataFrame(bars)
                df_raw = df_raw.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
                df_raw.to_csv(raw_csv_path, index=False)
                print(f"  -> Saved {len(df_raw):,} gap-free klines (with taker_buy_base_asset_volume) to {raw_csv_path.name}", flush=True)
            elif raw_csv_path.exists():
                print(f"  -> Binance REST unavailable; falling back to existing {raw_csv_path.name}", flush=True)
                df_raw = pd.read_csv(raw_csv_path)
            else:
                raise RuntimeError(f"Failed to download Binance klines for {pair_short}_{tf}")

        features_df = extract_features(df_raw)
        train_res = await asyncio.to_thread(
            train_tuned_model,
            features_df,
            target_horizon=1,
            pair=pair_api,
            timeframe=tf,
            save_purified_csv=True,
        )
        reports.append(train_res)
        print(
            f"  -> Trained {train_res['model_key']} | cal={train_res['calibration_method']} | "
            f"train={train_res['train_samples']:,} | pur_test={train_res['test_samples']:,} | "
            f"pur_base={train_res['test_accuracy']*100:.1f}%",
            flush=True,
        )

    elapsed = time.time() - t_start
    print("\n" + "=" * 108)
    print(f" VERIFIED 80/20 CHRONOLOGICAL WALK-FORWARD PRECISION REPORT (Total Time: {elapsed:.1f}s)")
    print("=" * 108)
    header = (
        f"{'Model':<11} | {'Train/Test':<12} | {'Cal':<8} | "
        f"{'PurBase':<8} | {'Pur>=0.60':<13} | {'Pur>=0.65':<13} | "
        f"{'Pur>=0.70':<13} | {'LiveOOS>=0.65'}"
    )
    print(header)
    print("-" * len(header))

    for r in reports:
        pur_th = r["purified_test"]["thresholds"]
        live_th = r["live_oos"]["thresholds"]
        tr_te = f"{r['train_samples']}/{r['test_samples']}"
        print(
            f"{r['model_key']:<11} | {tr_te:<12} | {r['calibration_method']:<8} | "
            f"{r['test_accuracy']*100:5.1f}%  | {_fmt_bucket(pur_th['0.60']):<13} | "
            f"{_fmt_bucket(pur_th['0.65']):<13} | {_fmt_bucket(pur_th['0.70']):<13} | "
            f"{_fmt_bucket(live_th['0.65'])}"
        )

    print("-" * len(header))
    print("Note: 'PurBase' = Untouched 20% future chronological purified test set (|move| >= 0.20*ATR14).")
    print("      'LiveOOS>=0.65' = Calibrated probability >= 0.65 on unfiltered chronological future bars.")
    print("=" * 108)
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 25,000-bar purified Binance datasets and train 10 ensemble models.")
    parser.add_argument("--cached", action="store_true", help="Reuse existing backend/data/raw CSV files instead of downloading fresh.")
    parser.add_argument("--limit", type=int, default=25000, help="Number of klines per pair/timeframe (default 25000).")
    args = parser.parse_args()

    asyncio.run(build_and_train_all(use_cached_raw=args.cached, bar_limit=args.limit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
