import numpy as np
import pandas as pd
from typing import Any, List, Tuple

# Top-notch Binance 25k Order-Flow, Micro-Structure, Binary EMA & Momentum feature set
FEATURE_COLUMNS: List[str] = [
    # 1. Binance Order-Flow & Taker Buy Pressure + Volume Surge
    "taker_buy_ratio",
    "taker_buy_pressure",
    "taker_buy_ratio_ma3",
    "taker_buy_surge",
    "volume_surge",
    "order_flow_momentum",
    "net_taker_delta_norm",
    # 2. Candlestick Micro-Structure & Rejection Pressure
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "wick_imbalance",
    "signed_body",
    # 3. Binary Fast EMAs (EMA 5, EMA 13, EMA 34) Slopes, Separations & Ribbon
    "ema_5_slope",
    "ema_13_slope",
    "ema_34_slope",
    "ema_5_13_spread",
    "ema_13_34_spread",
    "close_ema5_spread",
    "ema_ribbon_align",
    # 4. Trend Strength & Directional Movement (ADX 14)
    "adx_14",
    "plus_di_14",
    "minus_di_14",
    "di_spread",
    # 5. Fast Binary Momentum Oscillators & MACD Acceleration
    "rsi_7",
    "rsi_14",
    "stoch_k",
    "stoch_d",
    "stoch_cross",
    "macd_hist",
    "macd_hist_slope",
    "macd_hist_accel",
    "macd_hist_norm",
    # 6. Bollinger Bands (20, 2) & ATR Volatility
    "bb_percent_b",
    "bb_width",
    "atr_14_pct",
    # 7. Multi-Bar Return & 3-Candle Momentum Streak
    "ret_1",
    "ret_2",
    "ret_3",
    "candle_streak_3",
    "atr_norm_return",
]


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Relative Strength Index using Wilder's exponential smoothing."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / (avg_loss + 1e-10)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Compute Average Directional Index (ADX) along with +DI and -DI (14-period).
    """
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    high_low = high - low
    high_close = (high - close.shift(1)).abs()
    low_close = (low - close.shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

    tr_smoothed = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    plus_dm_smoothed = (
        pd.Series(plus_dm, index=high.index)
        .ewm(alpha=1.0 / period, min_periods=period, adjust=False)
        .mean()
    )
    minus_dm_smoothed = (
        pd.Series(minus_dm, index=high.index)
        .ewm(alpha=1.0 / period, min_periods=period, adjust=False)
        .mean()
    )

    plus_di = 100.0 * (plus_dm_smoothed / (tr_smoothed + 1e-10))
    minus_di = 100.0 * (minus_dm_smoothed / (tr_smoothed + 1e-10))

    di_diff = (plus_di - minus_di).abs()
    di_sum = plus_di + minus_di + 1e-10
    dx = 100.0 * (di_diff / di_sum)

    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx, plus_di, minus_di


def compute_confluence_score(row: Any) -> float:
    """
    Multi-indicator binary confluence score in [0.0, 1.0]:
    Combines EMA(5/13/34) ribbon, Binance taker buy pressure, ADX trend strength,
    RSI-7 momentum, MACD acceleration, and Stochastic (14,3,3).
    """
    def _get(key: str, default: float = 0.0) -> float:
        if isinstance(row, dict):
            val = row.get(key, default)
        elif hasattr(row, "get"):
            val = row.get(key, default)
        else:
            try:
                val = row[key]
            except Exception:
                val = default
        try:
            return float(val) if val is not None and not pd.isna(val) else default
        except Exception:
            return default

    adx = _get("adx_14", _get("ADX_14", 0.0))
    ema_5 = _get("ema_5", _get("ema_9", 0.0))
    ema_13 = _get("ema_13", _get("ema_21", 0.0))
    ema_34 = _get("ema_34", _get("ema_50", 0.0))
    rsi_7 = _get("rsi_7", _get("RSI_7", 50.0))
    macd_hist = _get("macd_hist", _get("MACD_hist", 0.0))
    macd_accel = _get("macd_hist_accel", 0.0)
    tb_ratio = _get("taker_buy_ratio", 0.5)
    stoch_raw = _get("stoch_k", _get("Stoch_K", 50.0))
    stoch_norm = stoch_raw / 100.0 if stoch_raw > 1.0 else stoch_raw

    is_bullish_stack = (ema_5 > ema_13) and (ema_13 > ema_34)
    is_bearish_stack = (ema_5 < ema_13) and (ema_13 < ema_34)

    score = 0.25  # baseline for active signal flow
    if is_bullish_stack or is_bearish_stack:
        score += 0.25
    elif ema_5 > ema_13 or ema_5 < ema_13:
        score += 0.12

    if adx >= 22.0:
        score += 0.20
    elif adx >= 14.0:
        score += 0.14
    else:
        score += 0.06

    # Order-flow taker buy confirmation
    if is_bullish_stack and tb_ratio >= 0.53:
        score += 0.15
    elif is_bearish_stack and tb_ratio <= 0.47:
        score += 0.15
    elif abs(tb_ratio - 0.5) >= 0.05:
        score += 0.08

    # Momentum alignment
    if is_bullish_stack and (rsi_7 > 50.0) and (macd_hist > 0.0 or macd_accel > 0.0):
        score += 0.15
    elif is_bearish_stack and (rsi_7 < 50.0) and (macd_hist < 0.0 or macd_accel < 0.0):
        score += 0.15
    elif (0.20 <= stoch_norm <= 0.85):
        score += 0.07

    return round(float(min(1.0, max(0.0, score))), 4)


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute high-alpha binary options microstructure, order-flow (taker buy pressure),
    EMA(5/13/34), RSI(7), Stochastic %K/%D, MACD acceleration, and Bollinger %B features.
    Zero lookahead leakage.
    """
    required_cols = {"open", "high", "low", "close"}
    if not required_cols.issubset(set(df.columns)):
        missing = required_cols - set(df.columns)
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    feat = df.copy()
    if "volume" not in feat.columns:
        feat["volume"] = 0.0
    if "taker_buy_base_asset_volume" not in feat.columns:
        feat["taker_buy_base_asset_volume"] = np.nan

    # Ensure strict chronological ascending order before rolling/EWM computation
    if "time" in feat.columns:
        feat["time"] = pd.to_numeric(feat["time"], errors="coerce")
        feat = feat.sort_values("time", kind="mergesort").reset_index(drop=True)
    elif "timestamp" in feat.columns:
        ts_parsed = pd.to_datetime(feat["timestamp"], utc=True, errors="coerce")
        if ts_parsed.notna().all() and not ts_parsed.is_monotonic_increasing:
            feat = feat.assign(_sort_ts=ts_parsed).sort_values("_sort_ts", kind="mergesort").drop(columns=["_sort_ts"]).reset_index(drop=True)

    for col in ["open", "high", "low", "close", "volume", "taker_buy_base_asset_volume"]:
        feat[col] = pd.to_numeric(feat[col], errors="coerce")

    close = feat["close"]
    open_p = feat["open"]
    high = feat["high"]
    low = feat["low"]
    volume = feat["volume"].fillna(0.0)
    tb_vol = feat["taker_buy_base_asset_volume"]

    # 1. Candle Micro-Structure & Wick Rejection Pressure
    total_range = high - low
    safe_range = total_range + 1e-9
    upper_bound = np.maximum(open_p, close)
    lower_bound = np.minimum(open_p, close)

    body_ratio = (close - open_p).abs() / safe_range
    upper_wick = (high - upper_bound) / safe_range
    lower_wick = (lower_bound - low) / safe_range
    signed_body = (close - open_p) / safe_range

    feat["body_ratio"] = body_ratio
    feat["upper_wick_ratio"] = upper_wick
    feat["lower_wick_ratio"] = lower_wick
    feat["wick_imbalance"] = lower_wick - upper_wick
    feat["signed_body"] = signed_body

    # 2. Multi-Candle Order-Flow & Volume Surge (Binance Taker Buy Pressure)
    # When live taker buy volume is present and volume > 0, use exact Binance ratio;
    # otherwise cleanly fall back to normalized directional proxy so secondary FX stays valid.
    proxy_ratio = np.clip(0.5 + 0.5 * signed_body, 0.0, 1.0)
    has_real_tb = (volume > 0) & tb_vol.notna() & (tb_vol >= 0)
    raw_tb_ratio = np.where(has_real_tb, np.clip(tb_vol / (volume + 1e-9), 0.0, 1.0), proxy_ratio)

    tb_series = pd.Series(raw_tb_ratio, index=feat.index)
    vol_mean_20 = volume.rolling(window=20).mean()
    volume_surge = np.where(vol_mean_20 > 0, np.clip(volume / (vol_mean_20 + 1e-9), 0.0, 10.0), 1.0)

    feat["taker_buy_ratio"] = tb_series
    feat["taker_buy_pressure"] = tb_series - 0.5
    feat["taker_buy_ratio_ma3"] = tb_series.rolling(window=3).mean()
    feat["taker_buy_surge"] = tb_series - tb_series.rolling(window=10).mean()
    feat["volume_surge"] = volume_surge
    feat["volume_ratio"] = volume_surge
    feat["order_flow_momentum"] = feat["taker_buy_pressure"] * feat["volume_surge"]

    net_delta = np.where(
        has_real_tb,
        (2.0 * tb_vol.fillna(0.0) - volume),
        (signed_body * volume),
    )
    feat["net_taker_delta_norm"] = np.where(vol_mean_20 > 0, net_delta / (vol_mean_20 + 1e-9), feat["taker_buy_pressure"])

    # 3. Binary EMAs (EMA 5, EMA 13, EMA 34) + Compatibility EMAs (9, 21, 50)
    ema_5 = close.ewm(span=5, adjust=False).mean()
    ema_13 = close.ewm(span=13, adjust=False).mean()
    ema_34 = close.ewm(span=34, adjust=False).mean()

    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()

    feat["ema_5"] = ema_5
    feat["ema_13"] = ema_13
    feat["ema_34"] = ema_34
    feat["ema_9"] = ema_9
    feat["ema_21"] = ema_21
    feat["ema_50"] = ema_50

    feat["ema_5_slope"] = (ema_5 - ema_5.shift(2)) / (close + 1e-10)
    feat["ema_13_slope"] = (ema_13 - ema_13.shift(3)) / (close + 1e-10)
    feat["ema_34_slope"] = (ema_34 - ema_34.shift(5)) / (close + 1e-10)
    feat["ema_5_13_spread"] = (ema_5 - ema_13) / (close + 1e-10)
    feat["ema_13_34_spread"] = (ema_13 - ema_34) / (close + 1e-10)
    feat["close_ema5_spread"] = (close - ema_5) / (close + 1e-10)

    bullish_stack = (ema_5 > ema_13) & (ema_13 > ema_34)
    bearish_stack = (ema_5 < ema_13) & (ema_13 < ema_34)
    ribbon = np.where(bullish_stack, 1.0, np.where(bearish_stack, -1.0, 0.0))
    feat["ema_ribbon_align"] = ribbon

    # 4. Trend Strength & Directional Movement (ADX 14)
    adx, plus_di, minus_di = compute_adx(high, low, close, period=14)
    feat["adx_14"] = adx
    feat["plus_di_14"] = plus_di
    feat["minus_di_14"] = minus_di
    feat["di_spread"] = plus_di - minus_di

    # 5. Volatility (ATR 14 & ATR%)
    high_low = high - low
    high_close = (high - close.shift(1)).abs()
    low_close = (low - close.shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr_14 = true_range.ewm(alpha=1.0 / 14, min_periods=14, adjust=False).mean()
    feat["atr_14"] = atr_14
    feat["atr_14_pct"] = atr_14 / (close + 1e-10)

    # 6. Oscillators (RSI 7, RSI 14, Stochastic 14,3,3, MACD + Acceleration)
    feat["rsi_14"] = compute_rsi(close, period=14)
    feat["rsi_7"] = compute_rsi(close, period=7)

    low_14 = low.rolling(window=14).min()
    high_14 = high.rolling(window=14).max()
    raw_stoch = 100.0 * (close - low_14) / (high_14 - low_14 + 1e-10)
    stoch_k = raw_stoch.rolling(window=3).mean()
    stoch_d = stoch_k.rolling(window=3).mean()

    feat["stoch_k"] = stoch_k
    feat["stoch_d"] = stoch_d
    feat["stoch_cross"] = stoch_k - stoch_d

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_sig
    macd_hist_slope = macd_hist - macd_hist.shift(1)
    macd_hist_accel = macd_hist_slope - macd_hist_slope.shift(1)

    feat["MACD"] = macd
    feat["MACD_Signal"] = macd_sig
    feat["macd_hist"] = macd_hist
    feat["macd_hist_slope"] = macd_hist_slope
    feat["macd_hist_accel"] = macd_hist_accel
    feat["macd_hist_norm"] = macd_hist / (atr_14 + 1e-10)

    # 7. Bollinger Bands (20, 2)
    sma_20 = close.rolling(window=20).mean()
    std_20 = close.rolling(window=20).std()
    bb_upper = sma_20 + (2.0 * std_20)
    bb_lower = sma_20 - (2.0 * std_20)
    feat["bb_percent_b"] = (close - bb_lower) / (bb_upper - bb_lower + 1e-10)
    feat["bb_width"] = (bb_upper - bb_lower) / (sma_20 + 1e-10)

    # 8. Multi-Bar Momentum & 3-Candle Directional Streak
    feat["ret_1"] = np.log(close / (close.shift(1) + 1e-10))
    feat["ret_2"] = np.log(close / (close.shift(2) + 1e-10))
    feat["ret_3"] = np.log(close / (close.shift(3) + 1e-10))

    candle_dir = np.where(close > open_p, 1.0, np.where(close < open_p, -1.0, 0.0))
    streak_3 = pd.Series(candle_dir, index=feat.index).rolling(window=3).sum()
    feat["candle_streak_3"] = streak_3
    feat["atr_norm_return"] = (close - close.shift(1)) / (atr_14 + 1e-10)

    # 9. Session UTC Hour (non-feature reference)
    if "timestamp" in feat.columns:
        ts_utc = pd.to_datetime(feat["timestamp"], utc=True, errors="coerce")
        if ts_utc.notna().any():
            feat["utc_hour"] = ts_utc.dt.hour.fillna(12).astype(int)
        elif "time" in feat.columns:
            feat["utc_hour"] = pd.to_datetime(feat["time"], unit="s", utc=True, errors="coerce").dt.hour.fillna(12).astype(int)
        else:
            feat["utc_hour"] = 12
    elif "time" in feat.columns:
        feat["utc_hour"] = pd.to_datetime(feat["time"], unit="s", utc=True, errors="coerce").dt.hour.fillna(12).astype(int)
    else:
        feat["utc_hour"] = 12

    # 10. Deterministic Confluence Score (vectorized)
    ema5_a = feat["ema_5"].values
    ema13_a = feat["ema_13"].values
    ema34_a = feat["ema_34"].values
    adx_a = feat["adx_14"].values
    rsi7_a = feat["rsi_7"].values
    macd_a = feat["macd_hist"].values
    tb_a = feat["taker_buy_ratio"].values
    stoch_a = feat["stoch_k"].values / 100.0

    is_bull = (ema5_a > ema13_a) & (ema13_a > ema34_a)
    is_bear = (ema5_a < ema13_a) & (ema13_a < ema34_a)
    score = np.full(len(feat), 0.25, dtype=float)
    score += np.where(is_bull | is_bear, 0.25, np.where(ema5_a != ema13_a, 0.12, 0.0))
    score += np.where(adx_a >= 22.0, 0.20, np.where(adx_a >= 14.0, 0.14, 0.06))
    score += np.where(
        (is_bull & (tb_a >= 0.53)) | (is_bear & (tb_a <= 0.47)),
        0.15,
        np.where(np.abs(tb_a - 0.5) >= 0.05, 0.08, 0.0),
    )
    score += np.where(
        (is_bull & (rsi7_a > 50.0) & (macd_a > 0.0))
        | (is_bear & (rsi7_a < 50.0) & (macd_a < 0.0)),
        0.15,
        np.where((stoch_a >= 0.20) & (stoch_a <= 0.85), 0.07, 0.0),
    )
    feat["confluence_score"] = np.round(np.clip(score, 0.0, 1.0), 4)

    feat = feat.replace([np.inf, -np.inf], np.nan)
    cleaned_feat = feat.dropna().copy()
    return cleaned_feat
