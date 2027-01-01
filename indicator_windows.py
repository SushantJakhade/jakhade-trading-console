"""Indicators for every trailing window of a price series, computed together.

An intraday backtest shows its strategies the last 101 bars, once per bar, and
each indicator starts afresh on each of those windows. Done one window at a
time that is tens of thousands of short Python loops. Here the loop runs once
over the positions inside a window, and each step handles all windows at once.

Every result equals what the function in indicators.py gives for that window,
bit for bit: the same additions and multiplications happen in the same order,
only side by side. tests/trading/test_indicator_windows.py holds it to that.

indicators.prepare_windows() is the way in; live trading never comes here.
"""

import weakref

import numpy as np


class TrailingWindows:
    """All full-length trailing windows of one symbol. Row s covers bars s to s + length - 1.

    The price arrays are held weakly: the backtest that owns them decides how
    long they, and with them these results, stay in memory.
    """

    def __init__(self, highs, lows, closes, length):
        self._series = tuple(weakref.ref(a) for a in (highs, lows, closes))
        self.length = length
        self._done = {}

    highs = property(lambda self: self._series[0]())
    lows = property(lambda self: self._series[1]())
    closes = property(lambda self: self._series[2]())

    def result(self, name, params):
        """One indicator on every window: an array or a tuple of arrays, windows x bars."""
        key = (name, params)
        if key not in self._done:
            value = getattr(self, "_" + name)(*params)
            for arr in value if isinstance(value, tuple) else (value,):
                arr.flags.writeable = False     # rows are handed out without copying
            self._done[key] = value
        return self._done[key]

    def _cut(self, series):
        """Windows of a full-length series, as a contiguous copy."""
        return np.lib.stride_tricks.sliding_window_view(series, self.length).copy()

    def _ema(self, period):
        return _ema(self._cut(self.closes), period)

    def _atr(self, period):
        out = np.zeros((len(self.closes) - self.length + 1, self.length))
        if self.length < max(2, period):
            return out
        from indicators import _true_range
        ranges = self._cut(_true_range(self.highs, self.lows, self.closes))
        ranges[:, 0] = (self.highs - self.lows)[:len(ranges)]      # a window's first bar has no previous close
        prev = ranges[:, :period].mean(axis=1)
        out[:, period - 1] = prev
        for i in range(period, self.length):
            prev = (prev * (period - 1) + ranges[:, i]) / period
            out[:, i] = prev
        return out

    # Bollinger bands and the stochastic look back a fixed number of bars, so a
    # window's values are the whole series' values, except near its start.

    def _bollinger_bands(self, period, std_dev):
        from indicators import _bollinger
        full = _bollinger(self.closes, period, std_dev)
        out = []
        for series in (full.upper, full.middle, full.lower, full.bandwidth, full.percent_b):
            cut = self._cut(series)
            cut[:, :period - 1] = np.nan
            out.append(cut)
        return tuple(out)

    def _stochastic(self, k_period, d_period):
        from indicators import _stochastic
        full = _stochastic(self.highs, self.lows, self.closes, k_period, d_period)
        k, d = self._cut(full.k), self._cut(full.d)
        k[:, :k_period - 1] = 50.0
        d[:, :k_period + d_period - 2] = 50.0
        return k, d

    def _macd(self, fast, slow, signal_period):
        closes = self._cut(self.closes)
        line = _ema(closes, fast) - _ema(closes, slow)
        first = min(max(fast, slow) - 1, self.length)
        signal = np.full_like(line, np.nan)
        signal[:, first:] = _ema(line[:, first:].copy(), signal_period)
        return line, signal, line - signal

    def _adx(self, period):
        shape = (len(self.closes) - self.length + 1, self.length)
        adx, plus_di, minus_di = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        if self.length < period + 1:
            return adx, plus_di, minus_di
        atr = self.result("atr", (period,))
        up, down = np.diff(self.highs), self.lows[:-1] - self.lows[1:]
        plus = self._cut(np.concatenate([[0.0], np.where((up > down) & (up > 0), up, 0.0)]))
        minus = self._cut(np.concatenate([[0.0], np.where((down > up) & (down > 0), down, 0.0)]))
        smooth_plus, smooth_minus = plus[:, 1:period + 1].sum(axis=1), minus[:, 1:period + 1].sum(axis=1)
        prev = None
        with np.errstate(divide="ignore", invalid="ignore"):
            for i in range(period, self.length):
                if i > period:
                    smooth_plus = smooth_plus - smooth_plus / period + plus[:, i]
                    smooth_minus = smooth_minus - smooth_minus / period + minus[:, i]
                known = atr[:, i] > 0
                p = np.where(known, (smooth_plus / atr[:, i]) * 100, 0.0)
                m = np.where(known, (smooth_minus / atr[:, i]) * 100, 0.0)
                total = p + m
                dx = np.where(total > 0, np.abs(p - m) / total * 100, 0.0)
                plus_di[:, i], minus_di[:, i] = p, m
                if i >= 2 * period - 1:
                    prev = dx if prev is None else (prev * (period - 1) + dx) / period
                    adx[:, i] = prev
        return adx, plus_di, minus_di


def _ema(windows: np.ndarray, period: int) -> np.ndarray:
    out = np.full(windows.shape, np.nan)
    if windows.shape[1] < period:
        return out
    prev = windows[:, :period].mean(axis=1)
    out[:, period - 1] = prev
    k = 2.0 / (period + 1)
    keep = 1 - k
    for i in range(period, windows.shape[1]):
        prev = windows[:, i] * k + prev * keep
        out[:, i] = prev
    return out
