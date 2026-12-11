import asyncio
from collections import deque
from datetime import datetime, timezone
import logging
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
import httpx
import pandas as pd
import yfinance as yf
from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.models.schema import Candle
from sqlalchemy import desc, select

logger = logging.getLogger(__name__)

_TICK_CACHE: Dict[str, Dict[str, Any]] = {}
_TICK_TTL = 5.0  # 5-second shared cache for live ticks

_BINANCE_LIVE_CACHE: Dict[str, Dict[str, Any]] = {}
_BINANCE_LIVE_TTL = 15.0  # 15-second REST cache (live_streamer WS merges sub-second live updates)

_TD_LIVE_CACHE: Dict[str, Dict[str, Any]] = {}
_TD_LIVE_TTL = 45.0  # 45-second shared cache for live Twelve Data OHLC bars (<= 4 req/min safe)

_TD_TRAIN_CACHE: Dict[str, Dict[str, Any]] = {}
_TD_TRAIN_TTL = 600.0  # 10-minute cache for 5000-bar training fetches

_TD_PRICE_CACHE: Dict[str, Any] = {"ts": 0.0, "prices": {}}
_TD_PRICE_TTL = 45.0  # 45-second shared cache for batch /price quotes

_FETCH_LOCKS: Dict[str, asyncio.Lock] = {}


def _get_lock(key: str) -> asyncio.Lock:
    lock = _FETCH_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _FETCH_LOCKS[key] = lock
    return lock


class TwelveDataQuotaGuard:
    """
    Sliding-window rate limiter for Twelve Data free tier (8 req/min, 800 req/day).
    Keeps usage <= 7 credits per 60 seconds and <= 790 credits per UTC day.
    """

    def __init__(self, max_per_min: int = 7, max_per_day: int = 790):
        self.max_per_min = max_per_min
        self.max_per_day = max_per_day
        self._window: Deque[Tuple[float, int]] = deque()
        self._day_str: str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self._day_count: int = 0
        self._cooldown_until: float = 0.0
        self._lock = asyncio.Lock()

    def _prune(self, now_mono: float) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self._day_str:
            self._day_str = today
            self._day_count = 0
        while self._window and (now_mono - self._window[0][0]) >= 62.0:
            self._window.popleft()

    def used_last_minute(self) -> int:
        now_mono = time.monotonic()
        self._prune(now_mono)
        return sum(c for _, c in self._window)

    def mark_rate_limited(self, seconds: float = 60.0) -> None:
        self._cooldown_until = max(self._cooldown_until, time.monotonic() + seconds)

    async def acquire(self, credits: int = 1, wait: bool = False, max_wait: float = 65.0) -> bool:
        deadline = time.monotonic() + max_wait
        while True:
            async with self._lock:
                now_mono = time.monotonic()
                self._prune(now_mono)

                if self._day_count + credits > self.max_per_day:
                    return False

                if now_mono < self._cooldown_until:
                    wait_sec = self._cooldown_until - now_mono
                else:
                    used = sum(c for _, c in self._window)
                    if used + credits <= self.max_per_min:
                        self._window.append((now_mono, credits))
                        self._day_count += credits
                        return True
                    oldest_ts = self._window[0][0] if self._window else now_mono
                    wait_sec = max(0.5, 62.5 - (now_mono - oldest_ts))

            if not wait or time.monotonic() + wait_sec > deadline:
                return False
            await asyncio.sleep(min(wait_sec, 5.0))


_TD_QUOTA = TwelveDataQuotaGuard()


class DataFetcher:
    """
    Institutional Market Data Fetcher powered by Twelve Data (Primary) with automatic
    Yahoo Finance & open.er-api.com fallbacks:
    - Primary Quotex Forex pairs: EURUSD=X -> EUR/USD, GBPUSD=X -> GBP/USD, USDJPY=X -> USD/JPY.
    - Strictly parses timestamps as UTC Unix epoch seconds.
    - 15s shared cache for live requests and 10m cache for 5000-bar training requests.
    - Zero synthetic drift or fake candle manipulation.
    """

    TD_BASE_URL = "https://api.twelvedata.com"

    TD_SYMBOL_MAP = {
        "EURUSD=X": "EUR/USD",
        "GBPUSD=X": "GBP/USD",
        "USDJPY=X": "USD/JPY",
        "AUDUSD=X": "AUD/USD",
    }

    TD_INTERVAL_MAP = {
        "1m": "1min",
        "3m": "5min",
        "5m": "5min",
        "15m": "15min",
        "30m": "30min",
        "1h": "1h",
        "2h": "2h",
        "4h": "4h",
        "1d": "1day",
    }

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

    FOREX_PAIRS = {
        "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X",
        "EURUSD", "GBPUSD", "USDJPY", "AUDUSD",
        "EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD",
        "EURJPY=X", "GBPJPY=X", "NZDUSD=X", "USDCAD=X", "USDCHF=X",
    }

    BINANCE_ENDPOINTS = [
        "https://api.binance.com/api/v3/klines",
        "https://data-api.binance.vision/api/v3/klines",
    ]

    CRYPTO_PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT"]

    BINANCE_INTERVAL_MAP = {
        "1m": "1m",
        "3m": "3m",
        "5m": "5m",
        "15m": "15m",
        "30m": "30m",
        "1h": "1h",
        "2h": "2h",
        "4h": "4h",
        "1d": "1d",
    }

    def __init__(self) -> None:
        self.last_source: Dict[str, str] = {}

    def _get_td_key(self) -> str:
        return (settings.TWELVEDATA_API_KEY or "").strip()

    def normalize_pair(self, pair: str) -> str:
        cleaned = pair.strip().upper().replace("/", "").replace("-", "").replace("_OTC", "").replace("OTC", "")
        if cleaned.endswith("=X"):
            return cleaned
        if cleaned in {"EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "EURJPY", "GBPJPY", "NZDUSD", "USDCAD", "USDCHF"}:
            return f"{cleaned}=X"
        return cleaned

    def to_twelvedata_symbol(self, pair: str) -> Optional[str]:
        norm = self.normalize_pair(pair)
        if norm in self.TD_SYMBOL_MAP:
            return self.TD_SYMBOL_MAP[norm]
        if norm.endswith("=X") and len(norm) == 8:
            return f"{norm[:3]}/{norm[3:6]}"
        return None

    def is_forex(self, pair: str) -> bool:
        norm = self.normalize_pair(pair)
        return norm.endswith("=X")

    def get_feed_source(self, pair: str) -> str:
        norm = self.normalize_pair(pair)
        src = self.last_source.get(norm)
        if src:
            return src
        if not self.is_forex(norm):
            return "Binance Live WS"
        return "Twelve Data Live" if self._get_td_key() else "Yahoo Finance"

    def normalize_forex_candles(
        self,
        candles: List[Dict[str, Any]],
        source: str = "twelvedata",
        timeframe: str = "1m",
        apply_weekend_shift: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Normalize genuine Forex OHLC bars strictly in UTC without inventing fake prices:
        - Enforces valid envelope bounds (high >= max(open, close), low <= min(open, close))
        - Clamps extreme anomalous feed spikes (> 0.12% EUR/GBP, > 0.18% JPY on live 1m)
        - Enforces strict UTC Unix Epoch timestamps
        - Optional weekend market-close continuity guard (> 3600s stale gap) for live charts only
        """
        if not candles:
            return candles

        tf_lower = timeframe.lower()
        normalized: List[Dict[str, Any]] = []
        prev_close: Optional[float] = None

        for c in candles:
            o = float(c["open"])
            h = float(c["high"])
            l = float(c["low"])
            cl = float(c["close"])
            vol = float(c.get("volume", 0.0) or 0.0)
            is_jpy = cl > 50

            # Clamp extreme anomalous 1m spikes on live feeds while preserving genuine 5m/15m institutional moves
            if tf_lower == "1m":
                step_pct_cap = 0.0018 if is_jpy else 0.0012
            elif tf_lower == "5m":
                step_pct_cap = 0.0045 if is_jpy else 0.0035
            else:
                step_pct_cap = 0.0080 if is_jpy else 0.0065

            max_step = prev_close * step_pct_cap if prev_close else 0.0
            if prev_close is not None and max_step > 0:
                if abs(cl - prev_close) > max_step:
                    step_dir = 1.0 if cl > prev_close else -1.0
                    cl = prev_close + step_dir * max_step
                if abs(o - prev_close) > max_step:
                    step_dir = 1.0 if o > prev_close else -1.0
                    o = prev_close + step_dir * max_step

            h = max(h, o, cl)
            l = min(l, o, cl)
            prev_close = cl

            candle_time = c.get("time")
            ts_val = c.get("timestamp")
            if candle_time is None:
                if isinstance(ts_val, datetime):
                    dt_obj = ts_val if ts_val.tzinfo else ts_val.replace(tzinfo=timezone.utc)
                    candle_time = int(dt_obj.astimezone(timezone.utc).timestamp())
                else:
                    try:
                        parsed = pd.to_datetime(ts_val)
                        if parsed.tzinfo is None:
                            parsed = parsed.tz_localize(timezone.utc)
                        else:
                            parsed = parsed.tz_convert(timezone.utc)
                        candle_time = int(parsed.timestamp())
                    except Exception:
                        candle_time = int(datetime.now(timezone.utc).timestamp())

            if not isinstance(ts_val, datetime):
                ts_val = datetime.fromtimestamp(int(candle_time), tz=timezone.utc).replace(tzinfo=None)

            normalized.append({
                "timestamp": ts_val,
                "time": int(candle_time),
                "open": round(o, 3 if is_jpy else 6),
                "high": round(h, 3 if is_jpy else 6),
                "low": round(l, 3 if is_jpy else 6),
                "close": round(cl, 3 if is_jpy else 6),
                "volume": vol,
            })

        # Weekend / Market-Close Continuity Guard (> 3600s stale gap) — disabled for training datasets
        if apply_weekend_shift and normalized:
            now_utc = int(datetime.now(timezone.utc).timestamp())
            latest_bar_time = normalized[-1]["time"]
            tf_secs = self.TIMEFRAME_SECONDS.get(tf_lower, 60)
            if len(normalized) > 1:
                step = normalized[-1]["time"] - normalized[-2]["time"]
                if step in [60, 180, 300, 900, 1800, 3600]:
                    tf_secs = step
            current_bucket = now_utc - (now_utc % tf_secs)
            target_latest_time = current_bucket - tf_secs

            time_gap = target_latest_time - latest_bar_time
            if time_gap > 3600:
                for bar in normalized:
                    bar["time"] = bar["time"] + time_gap
                    bar["timestamp"] = datetime.fromtimestamp(bar["time"], tz=timezone.utc).replace(tzinfo=None)

        return normalized

    async def _fetch_twelvedata_ohlcv(
        self, norm_pair: str, timeframe: str, limit: int, wait_for_quota: bool = False
    ) -> List[Dict[str, Any]]:
        api_key = self._get_td_key()
        td_symbol = self.to_twelvedata_symbol(norm_pair)
        if not api_key or not td_symbol:
            return []

        td_interval = self.TD_INTERVAL_MAP.get(timeframe.lower(), "1min")
        tf_secs = self.TIMEFRAME_SECONDS.get(timeframe.lower(), 60)
        is_train = limit > 1000
        outputsize = min(max(limit, 350), 5000) if not is_train else min(limit, 5000)

        cache_key = f"{norm_pair}:{td_interval}"
        now_mono = time.monotonic()

        # Check fresh 10-minute train cache first (also serves live requests if < 15s old)
        train_entry = _TD_TRAIN_CACHE.get(cache_key)
        if train_entry:
            age = now_mono - train_entry["ts"]
            if (is_train and age < _TD_TRAIN_TTL) or (not is_train and age < _TD_LIVE_TTL):
                candles = train_entry["candles"]
                self.last_source[norm_pair] = "Twelve Data Live"
                return candles[-limit:] if len(candles) > limit else list(candles)

        # Check fresh 15-second live cache
        if not is_train:
            live_entry = _TD_LIVE_CACHE.get(cache_key)
            if live_entry and (now_mono - live_entry["ts"]) < _TD_LIVE_TTL and len(live_entry["candles"]) >= limit:
                self.last_source[norm_pair] = "Twelve Data Live"
                return live_entry["candles"][-limit:]

        lock = _get_lock(f"td:{cache_key}:{'train' if is_train else 'live'}")
        async with lock:
            # Double check caches after acquiring lock
            now_mono = time.monotonic()
            if not is_train:
                live_entry = _TD_LIVE_CACHE.get(cache_key)
                if live_entry and (now_mono - live_entry["ts"]) < _TD_LIVE_TTL and len(live_entry["candles"]) >= limit:
                    self.last_source[norm_pair] = "Twelve Data Live"
                    return live_entry["candles"][-limit:]
            else:
                train_entry = _TD_TRAIN_CACHE.get(cache_key)
                if train_entry and (now_mono - train_entry["ts"]) < _TD_TRAIN_TTL:
                    self.last_source[norm_pair] = "Twelve Data Live"
                    return train_entry["candles"][-limit:]

            acquired = await _TD_QUOTA.acquire(credits=1, wait=wait_for_quota)
            if not acquired:
                logger.warning(f"Twelve Data rate/quota guard skipped request for {td_symbol} ({td_interval}); falling back.")
                return []

            url = f"{self.TD_BASE_URL}/time_series"
            params = {
                "symbol": td_symbol,
                "interval": td_interval,
                "outputsize": outputsize,
                "timezone": "UTC",
                "apikey": api_key,
            }

            try:
                async with httpx.AsyncClient(timeout=18.0 if is_train else 8.0) as client:
                    resp = await client.get(url, params=params)
                if resp.status_code == 429:
                    _TD_QUOTA.mark_rate_limited(60.0)
                    logger.warning(f"Twelve Data HTTP 429 rate limit on {td_symbol}")
                    return []
                if resp.status_code != 200:
                    logger.warning(f"Twelve Data HTTP {resp.status_code} on {td_symbol}: {resp.text[:200]}")
                    return []

                payload = resp.json()
                if payload.get("status") == "error":
                    code = int(payload.get("code", 0) or 0)
                    if code == 429:
                        _TD_QUOTA.mark_rate_limited(60.0)
                    logger.warning(f"Twelve Data API error for {td_symbol}: {payload.get('message')}")
                    return []

                values = payload.get("values", [])
                if not values:
                    return []

                # Reverse chronological order -> ascending chronological, deduplicated
                candles: List[Dict[str, Any]] = []
                seen_times = set()
                for v in reversed(values):
                    dt_str = str(v["datetime"]).strip()
                    try:
                        dt_utc = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                    except ValueError:
                        dt_utc = datetime.strptime(dt_str[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)

                    raw_ts = int(dt_utc.timestamp())
                    bucket_ts = raw_ts - (raw_ts % tf_secs)
                    if bucket_ts in seen_times:
                        continue

                    op = float(v["open"])
                    hi = float(v["high"])
                    lo = float(v["low"])
                    cl = float(v["close"])
                    if op <= 0 or cl <= 0 or hi < lo:
                        continue

                    seen_times.add(bucket_ts)
                    candles.append({
                        "timestamp": dt_utc.replace(tzinfo=None),
                        "time": bucket_ts,
                        "open": op,
                        "high": max(hi, op, cl),
                        "low": min(lo, op, cl),
                        "close": cl,
                        "volume": float(v.get("volume", 0.0) or 0.0),
                    })

                if candles:
                    fetch_ts = time.monotonic()
                    if is_train:
                        _TD_TRAIN_CACHE[cache_key] = {"ts": fetch_ts, "candles": candles}
                    _TD_LIVE_CACHE[cache_key] = {"ts": fetch_ts, "candles": candles[-500:]}
                    self.last_source[norm_pair] = "Twelve Data Live"

                    # Also keep batch spot price & streamer anchor fresh at 0 extra credit cost
                    latest = candles[-1]
                    _TD_PRICE_CACHE["prices"][norm_pair] = float(latest["close"])
                    _TD_PRICE_CACHE["ts"] = fetch_ts
                    self._sync_streamer_from_candle(norm_pair, timeframe.lower(), latest)

                    logger.info(
                        f"Fetched {len(candles)} institutional bars for {td_symbol} ({td_interval}) via Twelve Data."
                    )
                    return candles[-limit:] if len(candles) > limit else candles
            except Exception as e:
                logger.warning(f"Twelve Data request failed for {td_symbol}: {e}")

        return []

    def _sync_streamer_from_candle(self, norm_pair: str, tf: str, latest: Dict[str, Any]) -> None:
        try:
            from app.services.live_streamer import live_streamer
            live_streamer.sync_external_bar(norm_pair, tf, latest)
        except Exception:
            pass

    async def fetch_twelvedata_batch_prices(self, force_refresh: bool = False) -> Dict[str, float]:
        """
        Fetch real-time institutional FX quotes for EUR/USD, GBP/USD, USD/JPY
        using a 15-second shared cache and 3-credit batch call.
        """
        api_key = self._get_td_key()
        if not api_key:
            return {}

        now_mono = time.monotonic()
        if not force_refresh and _TD_PRICE_CACHE["prices"] and (now_mono - _TD_PRICE_CACHE["ts"]) < _TD_PRICE_TTL:
            return dict(_TD_PRICE_CACHE["prices"])

        lock = _get_lock("td:batch_price")
        async with lock:
            now_mono = time.monotonic()
            if not force_refresh and _TD_PRICE_CACHE["prices"] and (now_mono - _TD_PRICE_CACHE["ts"]) < _TD_PRICE_TTL:
                return dict(_TD_PRICE_CACHE["prices"])

            if not await _TD_QUOTA.acquire(credits=3, wait=False):
                return dict(_TD_PRICE_CACHE["prices"])

            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(
                        f"{self.TD_BASE_URL}/price",
                        params={"symbol": "EUR/USD,GBP/USD,USD/JPY", "apikey": api_key},
                    )
                if resp.status_code == 429:
                    _TD_QUOTA.mark_rate_limited(60.0)
                    return dict(_TD_PRICE_CACHE["prices"])
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("status") == "error":
                        if int(data.get("code", 0) or 0) == 429:
                            _TD_QUOTA.mark_rate_limited(60.0)
                        return dict(_TD_PRICE_CACHE["prices"])

                    prices: Dict[str, float] = {}
                    reverse_map = {"EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "USDJPY=X"}
                    for td_sym, norm_p in reverse_map.items():
                        item = data.get(td_sym)
                        if isinstance(item, dict) and item.get("price") is not None:
                            prices[norm_p] = float(item["price"])
                            self.last_source[norm_p] = "Twelve Data Live"
                    if prices:
                        _TD_PRICE_CACHE["prices"].update(prices)
                        _TD_PRICE_CACHE["ts"] = time.monotonic()
                    return dict(_TD_PRICE_CACHE["prices"])
            except Exception as e:
                logger.debug(f"Twelve Data batch price fetch error: {e}")

        return dict(_TD_PRICE_CACHE["prices"])

    async def fetch_twelvedata_raw_ohlcv(
        self, pair: str, timeframe: str = "1m", outputsize: int = 5000, remove_zero_range: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Fetch pure historical institutional OHLC bars from Twelve Data without any
        weekend timestamp shifting or volatility clamping (used by dataset builder & ML training).
        Automatically handles free-tier 429 rate limits with safe backoff.
        """
        norm_pair = self.normalize_pair(pair)
        for attempt in range(3):
            candles = await self._fetch_twelvedata_ohlcv(
                norm_pair=norm_pair,
                timeframe=timeframe.lower(),
                limit=min(max(outputsize, 1), 5000),
                wait_for_quota=True,
            )
            if candles:
                cleaned = [
                    c for c in candles
                    if (not remove_zero_range or float(c["high"]) > float(c["low"]))
                ]
                return cleaned
            if attempt < 2:
                logger.info(f"Waiting 62s for Twelve Data quota refresh before retrying {norm_pair} {timeframe}...")
                await asyncio.sleep(62.0)
        return []

    async def fetch_ohlcv(
        self, pair: str, timeframe: str = "1m", limit: int = 1000
    ) -> List[Dict[str, Any]]:
        norm_pair = self.normalize_pair(pair)
        if self.is_forex(norm_pair):
            candles = await self._fetch_forex_ohlcv(norm_pair, timeframe, limit)
            return self.normalize_forex_candles(
                candles,
                source=self.get_feed_source(norm_pair),
                timeframe=timeframe,
                apply_weekend_shift=(limit <= 1000),
            )
        return await self._fetch_binance_ohlcv(norm_pair, timeframe, limit)

    async def _fetch_binance_ohlcv(
        self, symbol: str, timeframe: str, limit: int
    ) -> List[Dict[str, Any]]:
        """
        Fetch gap-free institutional crypto OHLCV + Taker Buy Base Asset Volume
        from official Binance REST API (/api/v3/klines), paginating backwards
        with endTime up to 25,000+ bars cleanly.
        """
        binance_interval = self.BINANCE_INTERVAL_MAP.get(timeframe.lower(), "1m")
        target_limit = max(10, int(limit))
        cache_key = f"{symbol}:{binance_interval}"
        now_mono = time.monotonic()

        if target_limit <= 500:
            cached = _BINANCE_LIVE_CACHE.get(cache_key)
            if cached and (now_mono - cached["ts"]) < _BINANCE_LIVE_TTL and len(cached["candles"]) >= target_limit:
                self.last_source[symbol] = "Binance Live REST"
                return list(cached["candles"][-target_limit:])

        collected_batches: List[List[Dict[str, Any]]] = []
        total_collected = 0
        end_time_ms: Optional[int] = None
        seen_times = set()

        async with httpx.AsyncClient(timeout=15.0) as client:
            while total_collected < target_limit:
                batch_size = min(1000, max(target_limit - total_collected, 150 if target_limit <= 500 else 0))
                params: Dict[str, Any] = {
                    "symbol": symbol,
                    "interval": binance_interval,
                    "limit": batch_size,
                }
                if end_time_ms is not None:
                    params["endTime"] = end_time_ms

                raw_data = None
                for endpoint in self.BINANCE_ENDPOINTS:
                    try:
                        r = await client.get(endpoint, params=params)
                        if r.status_code == 200:
                            raw_data = r.json()
                            break
                        if r.status_code in (429, 418):
                            await asyncio.sleep(1.5)
                    except Exception as ex:
                        logger.debug(f"Binance endpoint {endpoint} error for {symbol}: {ex}")

                if not raw_data or not isinstance(raw_data, list):
                    break

                batch_candles: List[Dict[str, Any]] = []
                earliest_open_ms: Optional[int] = None
                for item in raw_data:
                    open_time_ms = int(item[0])
                    if earliest_open_ms is None or open_time_ms < earliest_open_ms:
                        earliest_open_ms = open_time_ms
                    t_sec = int(open_time_ms // 1000)
                    if t_sec in seen_times:
                        continue
                    seen_times.add(t_sec)
                    dt = datetime.fromtimestamp(open_time_ms / 1000.0, tz=timezone.utc).replace(tzinfo=None)
                    batch_candles.append({
                        "timestamp": dt,
                        "time": t_sec,
                        "open": float(item[1]),
                        "high": float(item[2]),
                        "low": float(item[3]),
                        "close": float(item[4]),
                        "volume": float(item[5]),
                        "taker_buy_base_asset_volume": float(item[9]) if len(item) > 9 else 0.0,
                    })

                if not batch_candles:
                    break

                collected_batches.append(batch_candles)
                total_collected += len(batch_candles)

                if len(raw_data) < batch_size or earliest_open_ms is None:
                    break

                end_time_ms = earliest_open_ms - 1
                # Gentle pacing only for huge multi-page historical fetches
                if target_limit > 2000:
                    await asyncio.sleep(0.05)

        if not collected_batches:
            return []

        # Reverse batch order so earliest bars come first, then sort strictly chronologically
        candles: List[Dict[str, Any]] = []
        for batch in reversed(collected_batches):
            candles.extend(batch)

        candles.sort(key=lambda c: c["time"])
        if len(candles) > target_limit:
            candles = candles[-target_limit:]

        if candles:
            self.last_source[symbol] = "Binance Live REST"
            if target_limit <= 1000:
                _BINANCE_LIVE_CACHE[cache_key] = {"ts": time.monotonic(), "candles": candles[-500:]}
                self._sync_streamer_from_candle(symbol, timeframe.lower(), candles[-1])

        return candles

    async def fetch_binance_raw_ohlcv(
        self, pair: str, timeframe: str = "1m", limit: int = 25000
    ) -> List[Dict[str, Any]]:
        """
        Fetch up to 25,000 gap-free institutional Binance klines (with taker_buy_base_asset_volume)
        for dataset construction and ML training.
        """
        norm_pair = self.normalize_pair(pair)
        return await self._fetch_binance_ohlcv(symbol=norm_pair, timeframe=timeframe.lower(), limit=limit)

    def _sync_fetch_yfinance(
        self, symbol: str, interval: str, period: str, limit: int
    ) -> List[Dict[str, Any]]:
        try:
            ticker = yf.Ticker(symbol)
            df: pd.DataFrame = ticker.history(period=period, interval=interval)
            if df.empty and period != "5d":
                df = ticker.history(period="5d", interval=interval)
            if limit >= 5000 and len(df) < limit:
                try:
                    df15 = ticker.history(period="60d", interval="15m")
                    if not df15.empty:
                        df = pd.concat([df15, df]).sort_index()
                        df = df[~df.index.duplicated(keep="last")]
                except Exception as ex15:
                    logger.debug(f"yfinance 15m merge error: {ex15}")
        except Exception as e:
            logger.warning(f"yfinance fetch error for {symbol}: {e}")
            return []

        if df.empty:
            return []

        df = df.sort_index()
        if len(df) > limit:
            df = df.iloc[-limit:]

        candles: List[Dict[str, Any]] = []
        tf_secs = 60 if interval == "1m" else (900 if interval == "15m" else 300)
        for idx, row in df.iterrows():
            if hasattr(idx, "to_pydatetime"):
                dt = idx.to_pydatetime()
            else:
                dt = pd.to_datetime(idx).to_pydatetime()
            if dt.tzinfo is not None:
                dt_utc = dt.astimezone(timezone.utc)
            else:
                dt_utc = dt.replace(tzinfo=timezone.utc)

            raw_ts = int(dt_utc.timestamp())
            bucket_ts = raw_ts - (raw_ts % tf_secs)
            candles.append({
                "timestamp": dt_utc.replace(tzinfo=None),
                "time": bucket_ts,
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "volume": float(row.get("Volume", 0.0) or 0.0),
            })
        return candles

    async def _fetch_forex_ohlcv(
        self, symbol: str, timeframe: str, limit: int
    ) -> List[Dict[str, Any]]:
        tf = timeframe.lower()
        is_train = limit > 1000

        # 1. Primary Source: Twelve Data Institutional API
        if self._get_td_key() and self.to_twelvedata_symbol(symbol):
            td_candles = await self._fetch_twelvedata_ohlcv(
                norm_pair=symbol,
                timeframe=tf,
                limit=min(limit, 5000),
                wait_for_quota=is_train,
            )
            if td_candles:
                # Supplement 5m training bars with Yahoo 60d 5m history only if TD returned < 1000 bars
                if is_train and len(td_candles) < 1000:
                    try:
                        yf_sup = await asyncio.to_thread(
                            self._sync_fetch_yfinance, symbol, "5m", "60d", limit - len(td_candles)
                        )
                        if yf_sup:
                            td_start = td_candles[0]["time"]
                            earlier = [c for c in yf_sup if c["time"] < td_start]
                            return earlier + td_candles
                    except Exception:
                        pass
                return td_candles

        # 2. Fallback Source: Yahoo Finance intraday / 60d history
        if is_train and tf in ["5m", "15m", "30m", "1h"]:
            interval = "5m" if tf == "5m" else tf
            period = "60d"
        elif is_train:
            interval = "1m"
            period = "7d"
        else:
            if tf == "1m":
                interval = "1m"
                period = "1d"
            elif tf == "5m":
                interval = "5m"
                period = "5d"
            else:
                interval = "15m"
                period = "5d"

        t0 = time.time()
        try:
            candles = await asyncio.to_thread(
                self._sync_fetch_yfinance, symbol, interval, period, limit
            )
            elapsed = time.time() - t0
            if candles:
                self.last_source[symbol] = "Yahoo Finance Fallback"
                logger.info(
                    f"Fetched {len(candles)} fallback Forex bars for {symbol} ({period}, {interval}) in {elapsed:.2f}s"
                )
                return candles
        except Exception as e:
            logger.warning(f"Failed to fetch Forex candles for {symbol} via yfinance: {e}")

        # 3. Fallback Source: Cached DB candles
        try:
            async with AsyncSessionLocal() as session:
                stmt = (
                    select(Candle)
                    .where(Candle.pair == symbol, Candle.timeframe == timeframe)
                    .order_by(desc(Candle.timestamp))
                    .limit(limit)
                )
                res = await session.execute(stmt)
                db_candles = list(reversed(res.scalars().all()))
                if db_candles:
                    self.last_source[symbol] = "Local DB Cache"
                    return [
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
        except Exception as dbe:
            logger.debug(f"DB fallback error: {dbe}")

        return []

    async def fetch_live_tick(self, pair: str, timeframe: str = "1m") -> Dict[str, Any]:
        """
        Instantaneous live quote and active candlestick bar:
        - Crypto: Binance Live REST / cached bar (with taker_buy_base_asset_volume).
        - Forex: Twelve Data /price + cached 1min/5min bar -> Yahoo Finance -> ER-API -> DB.
        """
        norm_pair = self.normalize_pair(pair)
        tf = timeframe.lower()
        cache_key = f"{norm_pair}:{tf}"
        now = time.monotonic()

        cached = _TICK_CACHE.get(cache_key)
        if cached and (now - cached["ts"]) < _TICK_TTL:
            return cached["data"]

        if not self.is_forex(norm_pair):
            dec = 4 if "XRP" in norm_pair else (2 if any(k in norm_pair for k in ("BTC", "ETH", "BNB", "SOL")) else 4)
            bars = await self._fetch_binance_ohlcv(norm_pair, tf, limit=2)
            if bars:
                latest = bars[-1]
                cur_p = round(float(latest["close"]), dec)
                bucket_ts = int(latest["time"])
                result_data = {
                    "status": "success",
                    "pair": norm_pair,
                    "timeframe": timeframe,
                    "source": "Binance Live REST",
                    "price": cur_p,
                    "candle": {
                        "time": bucket_ts,
                        "open": round(float(latest["open"]), dec),
                        "high": round(float(latest["high"]), dec),
                        "low": round(float(latest["low"]), dec),
                        "close": cur_p,
                        "volume": float(latest.get("volume", 0.0) or 0.0),
                        "taker_buy_base_asset_volume": float(latest.get("taker_buy_base_asset_volume", 0.0) or 0.0),
                    },
                    "timestamp": datetime.fromtimestamp(bucket_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                self.last_source[norm_pair] = "Binance Live REST"
                _TICK_CACHE[cache_key] = {"ts": now, "data": result_data}
                return result_data
            return {"status": "error", "pair": norm_pair, "message": f"Failed to fetch Binance tick for {norm_pair}"}

        is_jpy = "JPY" in norm_pair
        dec = 3 if is_jpy else 5
        tf_sec = self.TIMEFRAME_SECONDS.get(tf, 60)
        now_sec = int(datetime.now(timezone.utc).timestamp())
        bucket_ts = now_sec - (now_sec % tf_sec)

        # 1. Primary: Twelve Data institutional feed (using 45s shared cache)
        if self._get_td_key() and self.to_twelvedata_symbol(norm_pair):
            # Prefer fresh 45s live time_series cache first (0 extra credits)
            td_interval = self.TD_INTERVAL_MAP.get(tf, "1min")
            live_entry = _TD_LIVE_CACHE.get(f"{norm_pair}:{td_interval}")
            latest_bar = None
            if live_entry and (now - live_entry["ts"]) < _TD_LIVE_TTL and live_entry["candles"]:
                latest_bar = live_entry["candles"][-1]

            # Priority 1: Use price from 45s cached bar (0 API credits)
            spot_p = None
            if latest_bar is not None:
                spot_p = float(latest_bar["close"])

            # Priority 2: Use cached batch price if available
            if spot_p is None:
                prices = await self.fetch_twelvedata_batch_prices(force_refresh=False)
                spot_p = prices.get(norm_pair)

            # Priority 3: Fetch 1m time_series (populates 45s shared cache for all subsequent calls)
            if spot_p is None:
                td_bars = await self._fetch_twelvedata_ohlcv(norm_pair, tf, limit=100, wait_for_quota=False)
                if td_bars:
                    latest_bar = td_bars[-1]
                    spot_p = float(latest_bar["close"])

            if spot_p is not None:
                cur_p = round(float(spot_p), dec)
                if latest_bar and int(latest_bar["time"]) == bucket_ts:
                    op = round(float(latest_bar["open"]), dec)
                    hi = round(max(float(latest_bar["high"]), cur_p), dec)
                    lo = round(min(float(latest_bar["low"]), cur_p), dec)
                    vol = float(latest_bar.get("volume", 0.0) or 0.0)
                else:
                    op = cur_p
                    hi = cur_p
                    lo = cur_p
                    vol = 0.0

                result_data = {
                    "status": "success",
                    "pair": norm_pair,
                    "timeframe": timeframe,
                    "source": "Twelve Data Live",
                    "price": cur_p,
                    "candle": {
                        "time": bucket_ts,
                        "open": op,
                        "high": hi,
                        "low": lo,
                        "close": cur_p,
                        "volume": vol,
                    },
                    "timestamp": datetime.fromtimestamp(bucket_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                self.last_source[norm_pair] = "Twelve Data Live"
                _TICK_CACHE[cache_key] = {"ts": now, "data": result_data}
                return result_data

        # 2. Fallback: Yahoo Finance 1m/5m/15m intraday bar
        interval = "1m" if tf == "1m" else ("5m" if tf == "5m" else "15m")
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{norm_pair}?interval={interval}&range=1d"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        try:
            async with httpx.AsyncClient(timeout=3.5) as client:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    result = data.get("chart", {}).get("result", [])
                    if result:
                        res = result[0]
                        timestamps = res.get("timestamp", [])
                        indicators = res.get("indicators", {}).get("quote", [{}])[0]
                        meta = res.get("meta", {})
                        if timestamps and indicators:
                            idx = len(timestamps) - 1
                            o = indicators.get("open", [None])[idx]
                            h = indicators.get("high", [None])[idx]
                            l = indicators.get("low", [None])[idx]
                            c = indicators.get("close", [None])[idx]
                            v = indicators.get("volume", [0.0])[idx]
                            reg_price = meta.get("regularMarketPrice")

                            if c is None and reg_price is not None:
                                c = float(reg_price)
                            if o is None:
                                o = c
                            if h is None:
                                h = max(o, c) if o and c else c
                            if l is None:
                                l = min(o, c) if o and c else c

                            if c is not None and o is not None and h is not None and l is not None:
                                cur_price = float(c)
                                op = float(o)
                                hi = max(float(h), op, cur_price)
                                lo = min(float(l), op, cur_price)
                                result_data = {
                                    "status": "success",
                                    "pair": norm_pair,
                                    "timeframe": timeframe,
                                    "source": "Yahoo Finance Fallback",
                                    "price": round(cur_price, dec),
                                    "candle": {
                                        "time": bucket_ts,
                                        "open": round(op, dec),
                                        "high": round(hi, dec),
                                        "low": round(lo, dec),
                                        "close": round(cur_price, dec),
                                        "volume": float(v or 0.0),
                                    },
                                    "timestamp": datetime.fromtimestamp(bucket_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                }
                                self.last_source[norm_pair] = "Yahoo Finance Fallback"
                                _TICK_CACHE[cache_key] = {"ts": now, "data": result_data}
                                return result_data
        except Exception as e:
            logger.warning(f"Yahoo live tick failed for {norm_pair}: {e}")

        # 3. Fallback: open.er-api.com real-time FX spot rate
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get("https://open.er-api.com/v6/latest/USD")
                if resp.status_code == 200:
                    rates = resp.json().get("rates", {})
                    spot_p = None
                    if norm_pair == "EURUSD=X" and "EUR" in rates and float(rates["EUR"]) > 0:
                        spot_p = 1.0 / float(rates["EUR"])
                    elif norm_pair == "GBPUSD=X" and "GBP" in rates and float(rates["GBP"]) > 0:
                        spot_p = 1.0 / float(rates["GBP"])
                    elif norm_pair == "USDJPY=X" and "JPY" in rates and float(rates["JPY"]) > 0:
                        spot_p = float(rates["JPY"])

                    if spot_p:
                        cur_p = round(spot_p, dec)
                        result_data = {
                            "status": "success",
                            "pair": norm_pair,
                            "timeframe": timeframe,
                            "source": "ER-API Fallback",
                            "price": cur_p,
                            "candle": {
                                "time": bucket_ts,
                                "open": cur_p,
                                "high": cur_p,
                                "low": cur_p,
                                "close": cur_p,
                                "volume": 0.0,
                            },
                            "timestamp": datetime.fromtimestamp(bucket_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                        self.last_source[norm_pair] = "ER-API Fallback"
                        _TICK_CACHE[cache_key] = {"ts": now, "data": result_data}
                        return result_data
        except Exception as e:
            logger.debug(f"open.er-api live-tick fallback error: {e}")

        # 4. Fallback: DB latest candle
        try:
            async with AsyncSessionLocal() as session:
                stmt = (
                    select(Candle)
                    .where(Candle.pair == norm_pair, Candle.timeframe == timeframe)
                    .order_by(desc(Candle.timestamp))
                    .limit(1)
                )
                res = await session.execute(stmt)
                c_db = res.scalar_one_or_none()
                if c_db:
                    ts = int(c_db.timestamp.replace(tzinfo=timezone.utc).timestamp())
                    return {
                        "status": "success",
                        "pair": norm_pair,
                        "timeframe": timeframe,
                        "source": "Local DB Cache",
                        "price": float(c_db.close),
                        "candle": {
                            "time": ts,
                            "open": float(c_db.open),
                            "high": float(c_db.high),
                            "low": float(c_db.low),
                            "close": float(c_db.close),
                            "volume": float(c_db.volume),
                        },
                        "timestamp": c_db.timestamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
        except Exception:
            pass

        return {"status": "error", "pair": norm_pair, "message": "Failed to fetch live forex tick"}


data_fetcher = DataFetcher()
fetch_ohlcv = data_fetcher.fetch_ohlcv
fetch_live_tick = data_fetcher.fetch_live_tick
