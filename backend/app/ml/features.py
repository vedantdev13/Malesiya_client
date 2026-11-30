import numpy as np
import pandas as pd
from typing import Any, List, Tuple

# Institutional binary microstructure, trend & momentum feature set
FEATURE_COLUMNS: List[str] = [
    # Candle Microstructure & Price Action
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    # Moving Average Slopes, Normalized Spreads & Ribbon Alignment
    "ema_9_slope",
    "ema_21_slope",
    "ema_50_slope",
    "ema_9_21_spread",
    "ema_21_50_spread",
    "close_ema9_spread",
    "ema_ribbon_align",
    # Trend Strength & Directional Movement (ADX System)
    "adx_14",
    "plus_di_14",
    "minus_di_14",
    "di_spread",
    # Momentum & Oscillators
    "rsi_7",
    "rsi_14",
    "stoch_k",
    "stoch_d",
    "stoch_cross",
    "macd_hist",
    "macd_hist_slope",
    "macd_hist_norm",
    # Volatility & Bollinger Bands
    "bb_percent_b",
    "bb_width",
    "atr_14_pct",
    # Multi-Bar Momentum & Session Liquidity
    "ret_1",
    "ret_2",
    "ret_3",
    "candle_streak_3",
    "atr_norm_return",
    "is_high_liquidity_session",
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
    Measures trend strength to filter out sideways/choppy market noise.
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
    Deterministic multi-indicator confluence score between 0.0 and 1.0.
    Uses ADX trend strength, EMA ribbon alignment, RSI-7/14 & MACD momentum, and Stochastic (14,3,3).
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
    ema_9 = _get("ema_9", _get("EMA_9", 0.0))
    ema_21 = _get("ema_21", _get("EMA_21", 0.0))
    ema_50 = _get("ema_50", _get("EMA_50", 0.0))
    rsi_14 = _get("rsi_14", _get("RSI_14", 50.0))
    macd_hist = _get("macd_hist", _get("MACD_hist", _get("MACD_Hist", 0.0)))
    stoch_raw = _get("stoch_k", _get("Stoch_K", 50.0))
    stoch_norm = stoch_raw / 100.0 if stoch_raw > 1.0 else stoch_raw

    is_bullish_stack = (ema_9 > ema_21) and (ema_21 > ema_50)
    is_bearish_stack = (ema_9 < ema_21) and (ema_21 < ema_50)
    emas_conflict = not (is_bullish_stack or is_bearish_stack)

    if adx <= 18.0 or emas_conflict:
        chop_score = min(0.45, 0.15 + (adx / 100.0))
        return round(float(chop_score), 4)

    score = 0.0
    if adx >= 24.0:
        score += 0.35
    elif adx >= 20.0:
        score += 0.28
    else:
        score += 0.20

    if is_bullish_stack or is_bearish_stack:
        score += 0.30

    if is_bullish_stack:
        if rsi_14 > 52.0 and macd_hist > 0.0:
            score += 0.25
        elif rsi_14 > 50.0 or macd_hist > 0.0:
            score += 0.12
    elif is_bearish_stack:
        if rsi_14 < 48.0 and macd_hist < 0.0:
            score += 0.25
        elif rsi_14 < 50.0 or macd_hist < 0.0:
            score += 0.12

    if is_bullish_stack and (0.20 <= stoch_norm <= 0.85):
        score += 0.10
    elif is_bearish_stack and (0.15 <= stoch_norm <= 0.80):
        score += 0.10

    return round(float(min(1.0, max(0.0, score))), 4)


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute institutional binary microstructure, trend, momentum, and session features
    from an OHLC (and optional volume) DataFrame. Zero lookahead leakage.
    """
    required_cols = {"open", "high", "low", "close"}
    if not required_cols.issubset(set(df.columns)):
        missing = required_cols - set(df.columns)
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    feat = df.copy()
    if "volume" not in feat.columns:
        feat["volume"] = 0.0

    # Ensure chronological ascending order before rolling/EWM computation
    if "time" in feat.columns:
        feat["time"] = pd.to_numeric(feat["time"], errors="coerce")
        feat = feat.sort_values("time", kind="mergesort").reset_index(drop=True)
    elif "timestamp" in feat.columns:
        ts_parsed = pd.to_datetime(feat["timestamp"], utc=True, errors="coerce")
        if ts_parsed.notna().all() and not ts_parsed.is_monotonic_increasing:
            feat = feat.assign(_sort_ts=ts_parsed).sort_values("_sort_ts", kind="mergesort").drop(columns=["_sort_ts"]).reset_index(drop=True)

    for col in ["open", "high", "low", "close", "volume"]:
        feat[col] = pd.to_numeric(feat[col], errors="coerce")

    close = feat["close"]
    open_p = feat["open"]
    high = feat["high"]
    low = feat["low"]
    volume = feat["volume"]

    # 1. Candle Microstructure & Price Action
    total_range = high - low
    safe_range = total_range + 1e-9
    upper_bound = np.maximum(open_p, close)
    lower_bound = np.minimum(open_p, close)

    body_ratio = (close - open_p).abs() / safe_range
    upper_wick = (high - upper_bound) / safe_range
    lower_wick = (lower_bound - low) / safe_range

    feat["body_ratio"] = body_ratio
    feat["upper_wick_ratio"] = upper_wick
    feat["lower_wick_ratio"] = lower_wick
    feat["Body_Range_Ratio"] = body_ratio
    feat["Upper_Wick_Ratio"] = upper_wick
    feat["Lower_Wick_Ratio"] = lower_wick

    # 2. Moving Averages (EMA 9, 21, 50), Slopes, Normalized Spreads & Ribbon Alignment
    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()

    feat["ema_9"] = ema_9
    feat["ema_21"] = ema_21
    feat["ema_50"] = ema_50
    feat["EMA_9"] = ema_9
    feat["EMA_21"] = ema_21
    feat["EMA_50"] = ema_50

    feat["ema_9_slope"] = (ema_9 - ema_9.shift(3)) / (close + 1e-10)
    feat["ema_21_slope"] = (ema_21 - ema_21.shift(3)) / (close + 1e-10)
    feat["ema_50_slope"] = (ema_50 - ema_50.shift(3)) / (close + 1e-10)
    feat["ema_9_21_spread"] = (ema_9 - ema_21) / (close + 1e-10)
    feat["ema_21_50_spread"] = (ema_21 - ema_50) / (close + 1e-10)
    feat["close_ema9_spread"] = (close - ema_9) / (close + 1e-10)

    # Aliases
    feat["EMA_9_Slope"] = feat["ema_9_slope"]
    feat["EMA_21_Slope"] = feat["ema_21_slope"]
    feat["EMA_50_Slope"] = feat["ema_50_slope"]
    feat["EMA_9_21_Spread"] = feat["ema_9_21_spread"]
    feat["EMA_21_50_Spread"] = feat["ema_21_50_spread"]

    bullish_stack = (ema_9 > ema_21) & (ema_21 > ema_50)
    bearish_stack = (ema_9 < ema_21) & (ema_21 < ema_50)
    ribbon = np.where(bullish_stack, 1.0, np.where(bearish_stack, -1.0, 0.0))
    feat["ema_ribbon_align"] = ribbon
    feat["Trend_Align"] = ribbon

    # 3. Trend Strength & Directional Movement (ADX 14)
    adx, plus_di, minus_di = compute_adx(high, low, close, period=14)
    feat["adx_14"] = adx
    feat["plus_di_14"] = plus_di
    feat["minus_di_14"] = minus_di
    feat["di_spread"] = plus_di - minus_di
    feat["ADX_14"] = adx
    feat["Plus_DI_14"] = plus_di
    feat["Minus_DI_14"] = minus_di

    # 4. Volatility (ATR 14 & ATR%)
    high_low = high - low
    high_close = (high - close.shift(1)).abs()
    low_close = (low - close.shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr_14 = true_range.ewm(alpha=1.0 / 14, min_periods=14, adjust=False).mean()
    feat["atr_14"] = atr_14
    feat["ATR_14"] = atr_14
    feat["atr_14_pct"] = atr_14 / (close + 1e-10)

    # 5. Momentum & Oscillators (RSI 7, RSI 14, Stochastic 14,3,3, MACD)
    rsi_14 = compute_rsi(close, period=14)
    rsi_7 = compute_rsi(close, period=7)
    feat["rsi_14"] = rsi_14
    feat["rsi_7"] = rsi_7
    feat["RSI_14"] = rsi_14
    feat["RSI_7"] = rsi_7

    low_14 = low.rolling(window=14).min()
    high_14 = high.rolling(window=14).max()
    raw_stoch = 100.0 * (close - low_14) / (high_14 - low_14 + 1e-10)
    stoch_k = raw_stoch.rolling(window=3).mean()
    stoch_d = stoch_k.rolling(window=3).mean()
    stoch_cross = stoch_k - stoch_d

    feat["stoch_k"] = stoch_k
    feat["stoch_d"] = stoch_d
    feat["stoch_cross"] = stoch_cross
    feat["Stoch_K"] = stoch_k
    feat["Stoch_D"] = stoch_d
    feat["Stoch_Cross"] = stoch_cross

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_sig
    macd_hist_slope = macd_hist - macd_hist.shift(1)

    feat["MACD"] = macd
    feat["MACD_Signal"] = macd_sig
    feat["macd_hist"] = macd_hist
    feat["macd_hist_slope"] = macd_hist_slope
    feat["macd_hist_norm"] = macd_hist / (atr_14 + 1e-10)
    feat["MACD_hist"] = macd_hist
    feat["MACD_Hist"] = macd_hist
    feat["MACD_Hist_Slope"] = macd_hist_slope

    # 6. Bollinger Bands (20, 2)
    sma_20 = close.rolling(window=20).mean()
    std_20 = close.rolling(window=20).std()
    bb_upper = sma_20 + (2.0 * std_20)
    bb_lower = sma_20 - (2.0 * std_20)
    bb_percent_b = (close - bb_lower) / (bb_upper - bb_lower + 1e-10)
    bb_width = (bb_upper - bb_lower) / (sma_20 + 1e-10)

    feat["bb_percent_b"] = bb_percent_b
    feat["bb_width"] = bb_width
    feat["BB_upper"] = bb_upper
    feat["BB_lower"] = bb_lower
    feat["BB_pct"] = bb_percent_b
    feat["BB_Width"] = bb_width

    # 7. Volume Ratio (kept as non-feature reference)
    vol_mean_20 = volume.rolling(window=20).mean()
    feat["volume_ratio"] = volume / (vol_mean_20 + 1e-8)

    # 8. Multi-Bar Momentum & 3-Candle Directional Streak
    feat["ret_1"] = np.log(close / (close.shift(1) + 1e-10))
    feat["ret_2"] = np.log(close / (close.shift(2) + 1e-10))
    feat["ret_3"] = np.log(close / (close.shift(3) + 1e-10))
    feat["Return_1"] = feat["ret_1"]
    feat["Return_3"] = feat["ret_3"]
    feat["Return_5"] = np.log(close / (close.shift(5) + 1e-10))

    candle_dir = np.where(close > open_p, 1.0, np.where(close < open_p, -1.0, 0.0))
    streak_3 = pd.Series(candle_dir, index=feat.index).rolling(window=3).sum()
    atr_norm_ret = (close - close.shift(1)) / (atr_14 + 1e-10)
    feat["candle_streak_3"] = streak_3
    feat["atr_norm_return"] = atr_norm_ret
    feat["Candle_Streak_3"] = streak_3
    feat["ATR_Norm_Return"] = atr_norm_ret

    # 9. Institutional UTC Session Filter (07:00-17:00 UTC London/NY overlap)
    utc_hour: pd.Series
    if "timestamp" in feat.columns:
        ts_utc = pd.to_datetime(feat["timestamp"], utc=True, errors="coerce")
        if ts_utc.notna().any():
            utc_hour = ts_utc.dt.hour.fillna(12).astype(int)
        elif "time" in feat.columns:
            utc_hour = pd.to_datetime(feat["time"], unit="s", utc=True, errors="coerce").dt.hour.fillna(12).astype(int)
        else:
            utc_hour = pd.Series(12, index=feat.index, dtype=int)
    elif "time" in feat.columns:
        utc_hour = pd.to_datetime(feat["time"], unit="s", utc=True, errors="coerce").dt.hour.fillna(12).astype(int)
    elif isinstance(feat.index, pd.DatetimeIndex):
        idx_utc = feat.index.tz_convert("UTC") if feat.index.tz is not None else feat.index
        utc_hour = pd.Series(idx_utc.hour, index=feat.index, dtype=int)
    else:
        utc_hour = pd.Series(12, index=feat.index, dtype=int)

    feat["utc_hour"] = utc_hour
    feat["is_high_liquidity_session"] = ((utc_hour >= 7) & (utc_hour < 17)).astype(float)

    # 10. Deterministic Confluence Score
    adx_arr = feat["adx_14"].values
    ema_9_arr = feat["ema_9"].values
    ema_21_arr = feat["ema_21"].values
    ema_50_arr = feat["ema_50"].values
    rsi_14_arr = feat["rsi_14"].values
    macd_hist_arr = feat["macd_hist"].values
    stoch_norm_arr = feat["stoch_k"].values / 100.0

    is_bullish = (ema_9_arr > ema_21_arr) & (ema_21_arr > ema_50_arr)
    is_bearish = (ema_9_arr < ema_21_arr) & (ema_21_arr < ema_50_arr)
    emas_conflict = ~(is_bullish | is_bearish)
    is_chop = (adx_arr <= 18.0) | emas_conflict

    c_score = np.where(adx_arr >= 24.0, 0.35, np.where(adx_arr >= 20.0, 0.28, 0.20))
    c_score += np.where(is_bullish | is_bearish, 0.30, 0.0)

    bull_mom = np.where(
        is_bullish & (rsi_14_arr > 52.0) & (macd_hist_arr > 0.0),
        0.25,
        np.where(is_bullish & ((rsi_14_arr > 50.0) | (macd_hist_arr > 0.0)), 0.12, 0.0),
    )
    bear_mom = np.where(
        is_bearish & (rsi_14_arr < 48.0) & (macd_hist_arr < 0.0),
        0.25,
        np.where(is_bearish & ((rsi_14_arr < 50.0) | (macd_hist_arr < 0.0)), 0.12, 0.0),
    )
    c_score += bull_mom + bear_mom

    stoch_score = np.where(
        (is_bullish & (stoch_norm_arr >= 0.20) & (stoch_norm_arr <= 0.85))
        | (is_bearish & (stoch_norm_arr >= 0.15) & (stoch_norm_arr <= 0.80)),
        0.10,
        0.0,
    )
    c_score += stoch_score
    c_score = np.clip(c_score, 0.0, 1.0)

    chop_score = np.minimum(0.45, 0.15 + (adx_arr / 100.0))
    feat["confluence_score"] = np.round(np.where(is_chop, chop_score, c_score), 4)

    feat = feat.replace([np.inf, -np.inf], np.nan)
    cleaned_feat = feat.dropna().copy()
    return cleaned_feat
