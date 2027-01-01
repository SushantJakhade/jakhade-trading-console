"""
Professional Technical Indicators Library
All indicators used across strategies, optimized with NumPy.
"""

import functools
import math
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from indicator_windows import TrailingWindows


# ═══════════════════════════════════════════════════════════
# Memo: strategies evaluated on the same bar each recompute the same
# indicator on the same window (ADX and Bollinger four times per backtest
# bar). Results are keyed on the exact input bytes, so a hit is the value
# the function would have returned, and copies go out so a caller that
# edits its array cannot change the cached one.
# ═══════════════════════════════════════════════════════════
_MEMO_ENTRIES = 512
_MEMO_MAX_LEN = 4096
_memo_local = threading.local()


def round_price(price: float) -> float:
    """A price to the paisa, or to five significant digits when it is below 10.

    Two decimals are a 7% step on a coin at $0.13: stops rounded that way could
    land on the wrong side of the entry.
    """
    size = abs(price)
    return float(round(price, 4 - math.floor(math.log10(size)) if 0 < size < 10 else 2))


def price_text(price: float) -> str:
    """A price inside a sentence: whole units from 100 up, five significant digits below."""
    return f"{price:.0f}" if price >= 100 else f"{round_price(price):g}"


def _memo_key(name, args, kwargs):
    key = [name]
    for a in (*args, *sorted(kwargs.items())):
        if type(a) is tuple:  # a (name, value) keyword pair
            key.append(a[0])
            a = a[1]
        if type(a) is np.ndarray:
            if a.ndim != 1 or len(a) > _MEMO_MAX_LEN:
                return None
            key.append(a.dtype.char)
            key.append(a.tobytes())
        elif isinstance(a, (int, float, bool, str)) or a is None:
            key.append(a)
        else:
            return None
    return tuple(key)


def _copy_result(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    # Result dataclasses hold only arrays; skip dataclasses.replace's validation.
    clone = object.__new__(type(value))
    clone.__dict__.update({k: v.copy() for k, v in value.__dict__.items()})
    return clone


# ═══════════════════════════════════════════════════════════
# Prepared windows: a backtest asks for the same indicators on the last 101
# bars, once per bar. After prepare_windows() a slice of those price arrays is
# recognised by where it points, and its row of the batch is returned.
# ═══════════════════════════════════════════════════════════
_prepared = threading.local()


def prepare_windows(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, length: int) -> None:
    """Compute indicators for all trailing windows of `length` bars of these arrays together.

    Applies to this thread, for as long as `closes` is alive. Nothing changes
    but the time taken: slices of any other shape or origin, and series with
    missing prices, take the ordinary path.
    """
    if len(closes) < length or not all(a.base is None and a.dtype == np.float64 and np.isfinite(a).all()
                                       for a in (highs, lows, closes)):
        return
    state, key = _prepared.__dict__, id(closes)
    table = state.setdefault("table", {})

    def forget(_):
        table.pop(key, None)
        state.pop("last", None)
    table[key] = (weakref.ref(closes, forget), TrailingWindows(highs, lows, closes, length),
                  closes.__array_interface__["data"][0])


def _window_of(series) -> tuple:
    """(batch, row) of a slice of a prepared array, or (None, 0)."""
    table = _prepared.__dict__.get("table")
    if not table:
        return None, 0
    last = _prepared.__dict__.get("last")
    if last is not None and last[0]() is series:     # strategies share one slice per bar
        return last[1], last[2]
    if type(series) is not np.ndarray:
        return None, 0
    found = (None, 0)
    entry = table.get(id(series.base))
    if entry is not None and entry[0]() is series.base and len(series) == entry[1].length and series.strides == (8,):
        found = (entry[1], (series.__array_interface__["data"][0] - entry[2]) // 8)
    _prepared.last = (weakref.ref(series), *found)
    return found


def _memoized(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        key = _memo_key(fn.__name__, args, kwargs)
        if key is None:
            return fn(*args, **kwargs)
        cache = getattr(_memo_local, "cache", None)
        if cache is None:
            cache = _memo_local.cache = OrderedDict()
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            return _copy_result(hit)
        value = fn(*args, **kwargs)
        cache[key] = _copy_result(value)
        if len(cache) > _MEMO_ENTRIES:
            cache.popitem(last=False)
        return value
    return wrapper


# ═══════════════════════════════════════════════════════════
# EMA (Exponential Moving Average)
# ═══════════════════════════════════════════════════════════
def ema(data: np.ndarray, period: int) -> np.ndarray:
    batch, row = _window_of(data)
    if batch is not None:
        return batch.result("ema", (period,))[row]
    result = np.full_like(data, np.nan, dtype=float)
    if len(data) < period:
        return result
    # Recursive filters run on Python floats: identical IEEE arithmetic, but
    # far cheaper than indexing numpy arrays one element at a time.
    values = np.asarray(data, dtype=float)
    prev = float(np.mean(data[:period]))
    out = [prev]
    k = 2.0 / (period + 1)
    keep = 1 - k
    for x in values[period:].tolist():
        prev = x * k + prev * keep
        out.append(prev)
    result[period - 1:] = out
    return result


# ═══════════════════════════════════════════════════════════
# RSI (Relative Strength Index)
# ═══════════════════════════════════════════════════════════
def rsi(closes: np.ndarray, period: int = 14) -> np.ndarray:
    result = np.full(len(closes), 50.0)
    if len(closes) < period + 1:
        return result

    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        if avg_loss < 1e-10:
            result[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            result[i + 1] = 100.0 - (100.0 / (1.0 + rs))

    return result


# ═══════════════════════════════════════════════════════════
# VWAP (Volume Weighted Average Price)
# Resets each day. Input: prices, volumes, day_indices
# ═══════════════════════════════════════════════════════════
def vwap(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
         volumes: np.ndarray, candles_per_day: int = 75,
         timestamps=None) -> np.ndarray:
    """Calculate intraday VWAP that resets each day.

    Pass `timestamps` to reset on real date changes; without them the reset
    falls back to every `candles_per_day` bars, which drifts after any short day.
    """
    n = len(closes)
    result = np.zeros(n)
    typical_price = (highs + lows + closes) / 3.0
    use_dates = timestamps is not None and len(timestamps) == n

    cum_tp_vol = 0.0
    cum_vol = 0.0

    for i in range(n):
        if use_dates:
            new_session = i == 0 or str(timestamps[i])[:10] != str(timestamps[i - 1])[:10]
        else:
            new_session = i % candles_per_day == 0

        # Reset at day start
        if new_session:
            cum_tp_vol = 0.0
            cum_vol = 0.0

        cum_tp_vol += typical_price[i] * volumes[i]
        cum_vol += volumes[i]

        result[i] = cum_tp_vol / cum_vol if cum_vol > 0 else closes[i]

    return result


# ═══════════════════════════════════════════════════════════
# SUPERTREND
# Direction: +1 = uptrend (bullish), -1 = downtrend (bearish)
# ═══════════════════════════════════════════════════════════
@dataclass
class SuperTrendResult:
    values: np.ndarray       # SuperTrend line values
    direction: np.ndarray    # +1 = up (buy), -1 = down (sell)


def supertrend(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
               period: int = 10, multiplier: float = 3.0) -> SuperTrendResult:
    """Calculate SuperTrend indicator."""
    n = len(closes)
    atr = _atr(highs, lows, closes, period)
    hl2 = (highs + lows) / 2.0

    # Python lists: the loop below reads and writes single elements, which
    # numpy arrays do slowly.
    upper_band = (hl2 + multiplier * atr).tolist()
    lower_band = (hl2 - multiplier * atr).tolist()
    closes = np.asarray(closes, dtype=float).tolist()
    st_values = [0.0] * n
    direction = [1.0] * n  # Start bullish

    for i in range(1, n):
        # Adjust bands
        if lower_band[i] > lower_band[i - 1] or closes[i - 1] < lower_band[i - 1]:
            pass
        else:
            lower_band[i] = lower_band[i - 1]

        if upper_band[i] < upper_band[i - 1] or closes[i - 1] > upper_band[i - 1]:
            pass
        else:
            upper_band[i] = upper_band[i - 1]

        # Direction
        if direction[i - 1] == 1:  # Was bullish
            if closes[i] < lower_band[i]:
                direction[i] = -1
                st_values[i] = upper_band[i]
            else:
                direction[i] = 1
                st_values[i] = lower_band[i]
        else:  # Was bearish
            if closes[i] > upper_band[i]:
                direction[i] = 1
                st_values[i] = lower_band[i]
            else:
                direction[i] = -1
                st_values[i] = upper_band[i]

    return SuperTrendResult(values=np.array(st_values), direction=np.array(direction, dtype=float))


# ═══════════════════════════════════════════════════════════
# ATR (Average True Range)
# ═══════════════════════════════════════════════════════════
def _true_range(highs, lows, closes) -> np.ndarray:
    """max(high - low, |high - prev close|, |low - prev close|), vectorised.

    fmax skips a NaN previous close the way Python's max() did, so a single
    missing bar does not poison every later ATR value.
    """
    h = np.asarray(highs, dtype=float)
    lo = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    tr = h - lo
    if len(c) > 1:
        prev = c[:-1]
        hl = tr[1:]
        gap = np.fmax(hl, np.fmax(np.abs(h[1:] - prev), np.abs(lo[1:] - prev)))
        tr[1:] = np.where(np.isnan(hl), hl, gap)
    return tr


def _atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
         period: int = 14) -> np.ndarray:
    batch, row = _window_of(closes)
    if batch is not None and highs.base is batch.highs and lows.base is batch.lows:
        return batch.result("atr", (period,))[row]
    return _wilder_atr(highs, lows, closes, period)


@_memoized
def _wilder_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> np.ndarray:
    n = len(closes)
    atr_vals = np.zeros(n)
    if n < 2:
        return atr_vals

    tr = _true_range(highs, lows, closes)
    if n >= period:
        prev = float(np.mean(tr[:period]))
        out = [prev]
        for x in tr[period:].tolist():
            prev = (prev * (period - 1) + x) / period
            out.append(prev)
        atr_vals[period - 1:] = out

    return atr_vals


def atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
        period: int = 14) -> np.ndarray:
    return _atr(highs, lows, closes, period)


# ═══════════════════════════════════════════════════════════
# VOLUME ANALYSIS
# ═══════════════════════════════════════════════════════════
def volume_ratio(volumes: np.ndarray) -> float:
    """The newest bar's volume against the average of the 19 before it, 1.0 when that cannot be known.

    Indices and many coin bars come without volume. 0 / 0 is NaN, which is not "below" any minimum:
    it passed the volume check and gave the signal full confidence.
    """
    usual = np.mean(volumes[-20:-1]) if len(volumes) > 20 else 0
    return volumes[-1] / usual if usual > 0 else 1.0


def relative_volume(volumes: np.ndarray, period: int = 20) -> np.ndarray:
    """RVOL = current volume / average volume over period."""
    volumes = np.asarray(volumes, dtype=float)
    result = np.ones(len(volumes))
    if len(volumes) > period:
        before = np.lib.stride_tricks.sliding_window_view(volumes, period)[:-1].copy().mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            result[period:] = np.where(before > 0, volumes[period:] / before, 1.0)
    return result


# ═══════════════════════════════════════════════════════════
# RSI DIVERGENCE DETECTION
# ═══════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════
# BOLLINGER BANDS
# ═══════════════════════════════════════════════════════════
@dataclass
class BollingerResult:
    upper: np.ndarray
    middle: np.ndarray
    lower: np.ndarray
    bandwidth: np.ndarray       # (upper - lower) / middle
    percent_b: np.ndarray       # (close - lower) / (upper - lower)


def bollinger_bands(closes: np.ndarray, period: int = 20,
                    std_dev: float = 2.0) -> BollingerResult:
    batch, row = _window_of(closes)
    if batch is not None:
        return BollingerResult(*(a[row] for a in batch.result("bollinger_bands", (period, std_dev))))
    return _bollinger(closes, period, std_dev)


@_memoized
def _bollinger(closes: np.ndarray, period: int, std_dev: float) -> BollingerResult:
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    upper = np.full(n, np.nan)
    middle = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    bandwidth = np.full(n, np.nan)
    percent_b = np.full(n, np.nan)

    if n >= period:
        # Vectorized rolling window: backtests call this once per candle,
        # and the per-window Python loop dominated SJ backtest time.
        windows = np.lib.stride_tricks.sliding_window_view(closes, period)
        sma = windows.mean(axis=1)
        std = windows.std(axis=1, ddof=1) if period > 1 else np.zeros(len(sma))
        tail = slice(period - 1, n)
        middle[tail] = sma
        upper[tail] = sma + std_dev * std
        lower[tail] = sma - std_dev * std
        bw = upper[tail] - lower[tail]
        with np.errstate(divide="ignore", invalid="ignore"):
            bandwidth[tail] = np.where(sma > 0, bw / sma, 0)
            percent_b[tail] = np.where(bw > 0, (closes[tail] - lower[tail]) / bw, 0.5)

    return BollingerResult(upper=upper, middle=middle, lower=lower,
                           bandwidth=bandwidth, percent_b=percent_b)


# ═══════════════════════════════════════════════════════════
# MACD (Moving Average Convergence Divergence)
# ═══════════════════════════════════════════════════════════
@dataclass
class MACDResult:
    macd_line: np.ndarray
    signal_line: np.ndarray
    histogram: np.ndarray


def macd(closes: np.ndarray, fast: int = 12, slow: int = 26,
         signal_period: int = 9) -> MACDResult:
    batch, row = _window_of(closes)
    if batch is not None:
        return MACDResult(*(a[row] for a in batch.result("macd", (fast, slow, signal_period))))
    return _macd(closes, fast, slow, signal_period)


@_memoized
def _macd(closes: np.ndarray, fast: int, slow: int, signal_period: int) -> MACDResult:
    ema_fast = ema(closes, fast)
    ema_slow = ema(closes, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line[~np.isnan(macd_line)], signal_period)

    # Align signal line back to full array
    full_signal = np.full_like(macd_line, np.nan)
    if len(signal_line) > 0:
        offset = len(full_signal) - len(signal_line)
        full_signal[offset:] = signal_line

    histogram = macd_line - full_signal

    return MACDResult(macd_line=macd_line, signal_line=full_signal,
                      histogram=histogram)


# ═══════════════════════════════════════════════════════════
# STOCHASTIC OSCILLATOR
# ═══════════════════════════════════════════════════════════
@dataclass
class StochasticResult:
    k: np.ndarray       # Fast %K
    d: np.ndarray       # Slow %D (SMA of %K)


def stochastic(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
               k_period: int = 14, d_period: int = 3) -> StochasticResult:
    batch, row = _window_of(closes)
    if batch is not None and highs.base is batch.highs and lows.base is batch.lows:
        return StochasticResult(*(a[row] for a in batch.result("stochastic", (k_period, d_period))))
    return _stochastic(highs, lows, closes, k_period, d_period)


@_memoized
def _stochastic(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
                k_period: int, d_period: int) -> StochasticResult:
    highs = np.asarray(highs, dtype=float)
    lows = np.asarray(lows, dtype=float)
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    k_vals = np.full(n, 50.0)

    if n >= k_period:
        h_max = np.lib.stride_tricks.sliding_window_view(highs[:n], k_period).max(axis=1)
        l_min = np.lib.stride_tricks.sliding_window_view(lows[:n], k_period).min(axis=1)
        rng = h_max - l_min
        with np.errstate(divide="ignore", invalid="ignore"):
            k_vals[k_period - 1:] = np.where(rng > 0, (closes[k_period - 1:] - l_min) / rng * 100, 50.0)

    # %D = SMA of %K
    d_vals = np.full(n, 50.0)
    start = k_period + d_period - 2
    if n > start:
        means = np.lib.stride_tricks.sliding_window_view(k_vals, d_period).mean(axis=1)
        d_vals[start:] = means[start - d_period + 1:]

    return StochasticResult(k=k_vals, d=d_vals)


# ═══════════════════════════════════════════════════════════
# ADX (Average Directional Index) — Trend strength
# ═══════════════════════════════════════════════════════════
@dataclass
class ADXResult:
    adx: np.ndarray
    plus_di: np.ndarray
    minus_di: np.ndarray


def adx(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
        period: int = 14) -> ADXResult:
    batch, row = _window_of(closes)
    if batch is not None and highs.base is batch.highs and lows.base is batch.lows:
        return ADXResult(*(a[row] for a in batch.result("adx", (period,))))
    return _adx(highs, lows, closes, period)


@_memoized
def _adx(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> ADXResult:
    n = len(closes)
    adx_vals = np.zeros(n)
    plus_di = np.zeros(n)
    minus_di = np.zeros(n)

    if n < period + 1:
        return ADXResult(adx=adx_vals, plus_di=plus_di, minus_di=minus_di)

    atr_vals = _atr(highs, lows, closes, period).tolist()

    # Directional movement
    h = np.asarray(highs, dtype=float)
    lo = np.asarray(lows, dtype=float)
    up_move = np.diff(h)
    down_move = lo[:-1] - lo[1:]
    plus_dm = [0.0] + np.where((up_move > down_move) & (up_move > 0), up_move, 0.0).tolist()
    minus_dm = [0.0] + np.where((down_move > up_move) & (down_move > 0), down_move, 0.0).tolist()

    # Smoothed DI
    smooth_plus = [0.0] * n
    smooth_minus = [0.0] * n
    pdi = [0.0] * n
    mdi = [0.0] * n
    adx_list = [0.0] * n
    if n >= period:
        smooth_plus[period] = float(np.sum(np.array(plus_dm[1:period + 1])))
        smooth_minus[period] = float(np.sum(np.array(minus_dm[1:period + 1])))
        for i in range(period + 1, n):
            smooth_plus[i] = smooth_plus[i - 1] - smooth_plus[i - 1] / period + plus_dm[i]
            smooth_minus[i] = smooth_minus[i - 1] - smooth_minus[i - 1] / period + minus_dm[i]

        for i in range(period, n):
            if atr_vals[i] > 0:
                pdi[i] = (smooth_plus[i] / atr_vals[i]) * 100
                mdi[i] = (smooth_minus[i] / atr_vals[i]) * 100

            dx_sum = pdi[i] + mdi[i]
            dx = abs(pdi[i] - mdi[i]) / dx_sum * 100 if dx_sum > 0 else 0

            if i == 2 * period - 1:
                adx_list[i] = dx
            elif i > 2 * period - 1:
                adx_list[i] = (adx_list[i - 1] * (period - 1) + dx) / period

    adx_vals[:] = adx_list
    plus_di[:] = pdi
    minus_di[:] = mdi
    return ADXResult(adx=adx_vals, plus_di=plus_di, minus_di=minus_di)


# ═══════════════════════════════════════════════════════════
# OBV (On-Balance Volume)
# ═══════════════════════════════════════════════════════════
def obv(closes: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    n = len(closes)
    result = np.zeros(n)
    result[0] = volumes[0]
    for i in range(1, n):
        if closes[i] > closes[i - 1]:
            result[i] = result[i - 1] + volumes[i]
        elif closes[i] < closes[i - 1]:
            result[i] = result[i - 1] - volumes[i]
        else:
            result[i] = result[i - 1]
    return result


# ═══════════════════════════════════════════════════════════
# KELTNER CHANNELS
# ═══════════════════════════════════════════════════════════
@dataclass
class KeltnerResult:
    upper: np.ndarray
    middle: np.ndarray
    lower: np.ndarray


def keltner_channels(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
                     ema_period: int = 20, atr_period: int = 10,
                     multiplier: float = 1.5) -> KeltnerResult:
    mid = ema(closes, ema_period)
    atr_vals = _atr(highs, lows, closes, atr_period)
    upper = mid + multiplier * atr_vals
    lower = mid - multiplier * atr_vals
    return KeltnerResult(upper=upper, middle=mid, lower=lower)


# ═══════════════════════════════════════════════════════════
# RSI DIVERGENCE DETECTION
# ═══════════════════════════════════════════════════════════
def detect_rsi_divergence(closes: np.ndarray, rsi_vals: np.ndarray,
                          lookback: int = 20, min_gap: int = 5) -> tuple[bool, bool]:
    """
    Detect bullish/bearish RSI divergence on the latest bar.
    Bullish: price closes below the lowest close of the previous `lookback`
             bars while RSI stays above its reading at that low.
    Bearish: price closes above the highest close of the previous `lookback`
             bars while RSI stays below its reading at that high.

    The earlier swing must be at least `min_gap` bars back, so two adjacent
    bars of one move do not count as two lows. The current bar is never part
    of the window it is compared with (otherwise a new low is impossible).

    Returns: (bullish_divergence, bearish_divergence)
    """
    closes = np.asarray(closes, dtype=float)
    rsi_vals = np.asarray(rsi_vals, dtype=float)
    min_gap = max(1, int(min_gap))
    if len(closes) < lookback + 2 or lookback < min_gap or len(rsi_vals) != len(closes):
        return False, False

    # Bars t-lookback .. t-min_gap, where t is the current bar.
    window = slice(-lookback - 1, -min_gap)
    price_slice = closes[window]
    rsi_slice = rsi_vals[window]
    current_price = closes[-1]
    current_rsi = rsi_vals[-1]
    if not (np.isfinite(current_price) and np.isfinite(current_rsi)) or not np.isfinite(price_slice).all():
        return False, False

    low_idx = int(np.argmin(price_slice))
    high_idx = int(np.argmax(price_slice))
    bullish = bool(current_price < price_slice[low_idx] and np.isfinite(rsi_slice[low_idx])
                   and current_rsi > rsi_slice[low_idx])
    bearish = bool(current_price > price_slice[high_idx] and np.isfinite(rsi_slice[high_idx])
                   and current_rsi < rsi_slice[high_idx])
    return bullish, bearish


# ═══════════════════════════════════════════════════════════
# SJ ALGO INDICATORS
# ═══════════════════════════════════════════════════════════

# ── Market Regime Classifier ──
@dataclass
class RegimeResult:
    regime: np.ndarray        # 1=trending_up, -1=trending_down, 0=ranging
    strength: np.ndarray      # 0-1 regime strength
    volatility: np.ndarray    # normalized volatility (ATR / close)


def market_regime(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
                  adx_period: int = 14, vol_period: int = 20) -> RegimeResult:
    """
    Classify market regime using ADX + EMA alignment + volatility.
    Returns regime direction, strength, and normalized volatility.
    """
    n = len(closes)
    regime = np.zeros(n)
    strength = np.zeros(n)
    volatility = np.zeros(n)

    adx_r = adx(highs, lows, closes, adx_period)
    ema_fast = ema(closes, 8)
    ema_mid = ema(closes, 21)
    ema_slow = ema(closes, 50)
    atr_vals = _atr(highs, lows, closes, vol_period)

    for i in range(50, n):
        # Normalized volatility
        volatility[i] = atr_vals[i] / closes[i] if closes[i] > 0 else 0

        adx_val = adx_r.adx[i]
        ef = ema_fast[i]
        em = ema_mid[i]
        es = ema_slow[i]

        if np.isnan(ef) or np.isnan(em) or np.isnan(es):
            continue

        # EMA alignment score: +3 = perfect uptrend, -3 = perfect downtrend
        alignment = 0
        if ef > em:
            alignment += 1
        else:
            alignment -= 1
        if em > es:
            alignment += 1
        else:
            alignment -= 1
        if closes[i] > ef:
            alignment += 1
        else:
            alignment -= 1

        # Regime classification
        if adx_val > 20 and abs(alignment) >= 2:
            regime[i] = 1 if alignment > 0 else -1
            strength[i] = min(1.0, adx_val / 50) * (abs(alignment) / 3)
        else:
            regime[i] = 0
            strength[i] = max(0, 1.0 - adx_val / 25)

    return RegimeResult(regime=regime, strength=strength, volatility=volatility)


# ── Swing High/Low Detection ──
@dataclass
class SwingPoints:
    swing_highs: np.ndarray     # indices of swing highs
    swing_lows: np.ndarray      # indices of swing lows
    last_swing_high: float      # most recent swing high price
    last_swing_low: float       # most recent swing low price


def detect_swings(highs: np.ndarray, lows: np.ndarray,
                  lookback: int = 5) -> SwingPoints:
    """
    Detect swing highs and lows using N-bar lookback.
    A swing high is a bar whose high is higher than `lookback` bars on each side.
    """
    n = len(highs)
    sh_indices = []
    sl_indices = []

    for i in range(lookback, n - lookback):
        if highs[i] == np.max(highs[i - lookback:i + lookback + 1]):
            sh_indices.append(i)
        if lows[i] == np.min(lows[i - lookback:i + lookback + 1]):
            sl_indices.append(i)

    last_sh = highs[sh_indices[-1]] if sh_indices else highs[-1]
    last_sl = lows[sl_indices[-1]] if sl_indices else lows[-1]

    return SwingPoints(
        swing_highs=np.array(sh_indices),
        swing_lows=np.array(sl_indices),
        last_swing_high=last_sh,
        last_swing_low=last_sl,
    )


# ── Structure Break Detection (BOS / CHoCH) ──
def detect_structure_break(highs: np.ndarray, lows: np.ndarray,
                           closes: np.ndarray, lookback: int = 5) -> tuple[int, float]:
    """
    Detect Break of Structure.
    +1 = bullish BOS (close above last swing high)
    -1 = bearish BOS (close below last swing low)
     0 = no break
    Returns: (direction, break_strength as multiple of ATR)
    """
    if len(closes) < lookback * 3:
        return 0, 0.0

    swings = detect_swings(highs, lows, lookback)
    close = closes[-1]
    atr_val = _atr(highs, lows, closes, 14)[-1]

    if atr_val <= 0:
        return 0, 0.0

    if close > swings.last_swing_high:
        strength = (close - swings.last_swing_high) / atr_val
        return 1, min(strength, 3.0)

    if close < swings.last_swing_low:
        strength = (swings.last_swing_low - close) / atr_val
        return -1, min(strength, 3.0)

    return 0, 0.0


# ── EMA Ribbon Alignment Score ──
def ema_alignment_score(closes: np.ndarray) -> float:
    """
    +1.0 = perfect bullish alignment (close > 8 > 13 > 21 > 50)
    -1.0 = perfect bearish alignment
     0.0 = mixed/no trend
    """
    if len(closes) < 55:
        return 0.0

    e8 = ema(closes, 8)[-1]
    e13 = ema(closes, 13)[-1]
    e21 = ema(closes, 21)[-1]
    e50 = ema(closes, 50)[-1]
    c = closes[-1]

    if any(np.isnan(x) for x in [e8, e13, e21, e50]):
        return 0.0

    score = 0.0
    pairs = [(c, e8), (e8, e13), (e13, e21), (e21, e50)]
    for upper, lower in pairs:
        if upper > lower:
            score += 0.25
        else:
            score -= 0.25

    return score


# ── Volume Imbalance Detection ──
def volume_imbalance(closes: np.ndarray, volumes: np.ndarray,
                     lookback: int = 20) -> float:
    """
    Detect buying vs selling volume pressure.
    Normalized to [-1, 1]. Positive = net buying, Negative = net selling.
    """
    if len(closes) < lookback + 1:
        return 0.0

    buy_vol = 0.0
    sell_vol = 0.0
    for i in range(-lookback, 0):
        if closes[i] > closes[i - 1]:
            buy_vol += volumes[i]
        elif closes[i] < closes[i - 1]:
            sell_vol += volumes[i]

    total = buy_vol + sell_vol
    if total <= 0:
        return 0.0

    return (buy_vol - sell_vol) / total


# ── Pullback Detection ──
def is_pullback_to_ema(closes: np.ndarray, ema_period: int = 21,
                       tolerance_pct: float = 0.003) -> tuple[bool, float]:
    """
    Check if price has pulled back to EMA zone.
    Returns: (is_pullback, distance_from_ema_pct)
    """
    if len(closes) < ema_period + 5:
        return False, 0.0

    ema_vals = ema(closes, ema_period)
    if np.isnan(ema_vals[-1]):
        return False, 0.0

    current = closes[-1]
    ema_val = ema_vals[-1]
    distance = (current - ema_val) / ema_val

    recent_distances = []
    for j in range(-5, -1):
        if not np.isnan(ema_vals[j]):
            recent_distances.append(abs((closes[j] - ema_vals[j]) / ema_vals[j]))

    if not recent_distances:
        return False, distance

    was_away = max(recent_distances) > tolerance_pct * 3
    is_near = abs(distance) <= tolerance_pct

    return was_away and is_near, distance


# ── Candle Strength Score ──
def candle_strength(opens: np.ndarray, highs: np.ndarray,
                    lows: np.ndarray, closes: np.ndarray) -> float:
    """
    Score the current candle's strength: +1 = strong bullish, -1 = strong bearish.
    """
    if len(closes) < 2:
        return 0.0

    o, h, l, c = opens[-1], highs[-1], lows[-1], closes[-1]
    total_range = h - l
    if total_range <= 0:
        return 0.0

    body = c - o
    body_ratio = abs(body) / total_range

    if body >= 0:
        upper_wick = h - c
        lower_wick = o - l
    else:
        upper_wick = h - o
        lower_wick = c - l

    upper_ratio = upper_wick / total_range
    lower_ratio = lower_wick / total_range

    direction = 1 if body > 0 else -1
    score = direction * body_ratio

    if direction == 1:
        score -= upper_ratio * 0.3
        score += lower_ratio * 0.2
    else:
        score += upper_ratio * 0.2
        score -= lower_ratio * 0.3

    if closes[-2] > 0:
        momentum = (c - closes[-2]) / closes[-2]
        score += momentum * 10

    return max(-1.0, min(1.0, score))
