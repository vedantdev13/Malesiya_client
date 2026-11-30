"""
build_purified_dataset.py
Standalone Institutional Dataset Builder, Purification Pipeline & Model Trainer.

1. Downloads up to 5,000 institutional OHLC bars (1min & 5min) from Twelve Data
   for EUR/USD, GBP/USD, and USD/JPY, removes duplicates & zero-range bars, and
   saves raw snapshots to backend/data/raw/{pair}_{timeframe}.csv.
2. Computes institutional binary microstructure & price-action features.
3. Applies Eshank's Strict Dataset Purification Rules (eliminating 50/50 chop),
   saves purified matrices to backend/data/purified/{pair}_{timeframe}_purified.csv,
   trains calibrated ensembles using an 80/20 chronological walk-forward split,
   and prints a detailed precision report across confidence >=0.80, >=0.85, >=0.88.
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
    ("EURUSD=X", "EURUSD", "1m"),
    ("EURUSD=X", "EURUSD", "5m"),
    ("GBPUSD=X", "GBPUSD", "1m"),
    ("GBPUSD=X", "GBPUSD", "5m"),
    ("USDJPY=X", "USDJPY", "1m"),
    ("USDJPY=X", "USDJPY", "5m"),
]


def _fmt_bucket(th_data: Dict[str, Any], use_sniper: bool = False) -> str:
    n_key = "sniper_trades" if use_sniper else "trades"
    wr_key = "sniper_win_rate" if use_sniper else "win_rate"
    n = th_data.get(n_key, 0)
    wr = th_data.get(wr_key, 0.0)
    if n == 0:
        return "   - (0)"
    return f"{wr:5.1f}% ({n})"


async def build_and_train_all(use_cached_raw: bool = False) -> List[Dict[str, Any]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PURIFIED_DIR.mkdir(parents=True, exist_ok=True)

    reports: List[Dict[str, Any]] = []
    t_start = time.time()

    print("=" * 98)
    print(" ESHANK'S INSTITUTIONAL DATASET PURIFICATION & 90%-TARGET PRECISION PIPELINE")
    print("=" * 98)

    for idx, (pair_api, pair_short, tf) in enumerate(TARGETS):
        raw_csv_path = RAW_DIR / f"{pair_short}_{tf}.csv"
        df_raw: pd.DataFrame

        if use_cached_raw and raw_csv_path.exists():
            print(f"\n[{idx + 1}/6] Loading cached raw Twelve Data snapshot: {raw_csv_path.name} ...", flush=True)
            df_raw = pd.read_csv(raw_csv_path)
        else:
            print(f"\n[{idx + 1}/6] Fetching 5,000 institutional {tf} bars from Twelve Data for {pair_short} ...", flush=True)
            bars = await data_fetcher.fetch_twelvedata_raw_ohlcv(
                pair=pair_api, timeframe=tf, outputsize=5000, remove_zero_range=True
            )
            if bars:
                df_raw = pd.DataFrame(bars)
                df_raw = df_raw.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
                df_raw = df_raw[df_raw["high"] > df_raw["low"]].reset_index(drop=True)
                df_raw.to_csv(raw_csv_path, index=False)
                print(f"  -> Saved {len(df_raw):,} clean OHLC bars to {raw_csv_path}", flush=True)
            elif raw_csv_path.exists():
                print(f"  -> Twelve Data unavailable; falling back to existing {raw_csv_path.name}", flush=True)
                df_raw = pd.read_csv(raw_csv_path)
            else:
                raise RuntimeError(f"Failed to download Twelve Data bars for {pair_short}_{tf}")

        # Extract features & run purified walk-forward ensemble training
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
            f"train={train_res['train_samples']} | pur_test={train_res['test_samples']} | "
            f"purified_csv={Path(train_res['purified_csv']).name}",
            flush=True,
        )

        # Space Twelve Data 5000-bar calls across minutes cleanly to respect 8 req/min free-tier quota
        if not use_cached_raw and idx < len(TARGETS) - 1:
            await asyncio.sleep(10.5)

    elapsed = time.time() - t_start
    print("\n" + "=" * 98)
    print(f" VERIFIED 80/20 OUT-OF-SAMPLE WALK-FORWARD PRECISION REPORT (Total Time: {elapsed:.1f}s)")
    print("=" * 98)
    header = (
        f"{'Model':<11} | {'Train/Test':<10} | {'Cal':<8} | "
        f"{'Pur>=0.80':<12} | {'Pur>=0.85':<12} | {'Pur>=0.88':<12} | "
        f"{'LiveOOS>=0.85':<14} | {'SniperGate>=0.85'}"
    )
    print(header)
    print("-" * len(header))

    for r in reports:
        pur_th = r["purified_test"]["thresholds"]
        live_th = r["live_oos"]["thresholds"]
        tr_te = f"{r['train_samples']}/{r['test_samples']}"
        print(
            f"{r['model_key']:<11} | {tr_te:<10} | {r['calibration_method']:<8} | "
            f"{_fmt_bucket(pur_th['0.80']):<12} | {_fmt_bucket(pur_th['0.85']):<12} | {_fmt_bucket(pur_th['0.88']):<12} | "
            f"{_fmt_bucket(live_th['0.85']):<14} | {_fmt_bucket(live_th['0.85'], use_sniper=True)}"
        )

    print("-" * len(header))
    print("Note: 'Pur>=...' = Untouched 20% future chronological purified test set.")
    print("      'LiveOOS>=0.85' = All predictions with calibrated prob >= 0.85 on unfiltered future timeline.")
    print("      'SniperGate>=0.85' = Step 4 live gates (ADX>=20, Body>=50%, Ribbon match, RSI7 zone, Prob>=0.85).")
    print("=" * 98)
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description="Build purified Twelve Data datasets and train 6 Quotex Sniper models.")
    parser.add_argument("--cached", action="store_true", help="Reuse existing backend/data/raw CSV files instead of downloading fresh.")
    args = parser.parse_args()

    asyncio.run(build_and_train_all(use_cached_raw=args.cached))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

