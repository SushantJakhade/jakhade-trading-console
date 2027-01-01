"""Batched backtest indicators must equal the one-window-at-a-time functions, bit for bit."""

import contextlib
import gc
import io

import numpy as np
import pytest

import backtest
import indicators
import strategies

pytestmark = [pytest.mark.trading, pytest.mark.unit]

LENGTH = 101
CALLS = [
    ("ema", lambda h, lo, c: indicators.ema(c, 3)), ("ema", lambda h, lo, c: indicators.ema(c, 21)),
    ("ema longer than the window", lambda h, lo, c: indicators.ema(c, 150)),
    ("atr", lambda h, lo, c: indicators.atr(h, lo, c, 14)), ("atr 1", lambda h, lo, c: indicators.atr(h, lo, c, 1)),
    ("bollinger", lambda h, lo, c: indicators.bollinger_bands(c, 20, 2.0)),
    ("bollinger 7", lambda h, lo, c: indicators.bollinger_bands(c, 7, 1.5)),
    ("macd", lambda h, lo, c: indicators.macd(c, 12, 26, 9)), ("macd reversed", lambda h, lo, c: indicators.macd(c, 26, 12, 9)),
    ("stochastic", lambda h, lo, c: indicators.stochastic(h, lo, c, 14, 3)),
    ("adx", lambda h, lo, c: indicators.adx(h, lo, c, 14)), ("adx 5", lambda h, lo, c: indicators.adx(h, lo, c, 5)),
]


def bars(n=420, seed=0, flat=False):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.004, n))
    if flat:                                             # runs of identical prices: zero ranges and zero ATR
        close[60:190] = close[60]
        close[250:300] = close[250]
    high, low = close * (1 + rng.random(n) * 0.003 * (not flat)), close * (1 - rng.random(n) * 0.003 * (not flat))
    return np.array(high), np.array(low), np.array(close)


def fields(result):
    return [result] if isinstance(result, np.ndarray) else list(vars(result).values())


@pytest.fixture(autouse=True)
def nothing_prepared():
    indicators._prepared.__dict__.clear()
    yield
    indicators._prepared.__dict__.clear()


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("name,call", CALLS, ids=[f"{i}-{n}" for i, (n, _) in enumerate(CALLS)])
def test_every_window_is_bit_identical(name, call, flat):
    h, lo, c = bars(flat=flat)
    alone = [call(h[s:s + LENGTH].copy(), lo[s:s + LENGTH].copy(), c[s:s + LENGTH].copy()) for s in range(len(c) - LENGTH + 1)]
    indicators.prepare_windows(h, lo, c, LENGTH)
    batch = [call(h[s:s + LENGTH], lo[s:s + LENGTH], c[s:s + LENGTH]) for s in range(len(c) - LENGTH + 1)]
    assert indicators._prepared.table, "the batch was never used"
    for s, (a, b) in enumerate(zip(alone, batch)):
        for x, y in zip(fields(a), fields(b)):
            assert np.array_equal(x, y, equal_nan=True), (name, s)


def test_the_batch_is_used_and_only_where_it_applies(monkeypatch):
    h, lo, c = bars()
    indicators.prepare_windows(h, lo, c, LENGTH)
    assert indicators._window_of(c[10:10 + LENGTH])[1] == 10
    for other in (c[:80], c[5:5 + LENGTH + 1], c[::2][:LENGTH], h[:LENGTH], c[:LENGTH].copy(), c[10:10 + LENGTH].tolist()):
        assert indicators._window_of(other)[0] is None
    # Slices of another stock's highs must not be answered from this stock's batch.
    h2, lo2, _ = bars(seed=9)
    mixed = indicators.adx(h2[:LENGTH], lo2[:LENGTH], c[:LENGTH], 14)
    assert np.array_equal(mixed.adx, indicators._adx(h2[:LENGTH].copy(), lo2[:LENGTH].copy(), c[:LENGTH].copy(), 14).adx)


def test_series_with_gaps_or_shared_memory_take_the_ordinary_path():
    h, lo, c = bars()
    holed = c.copy()
    holed[200] = np.nan
    for args in ((h, lo, holed), (h[:], lo[:], c[:]), (h, lo, c.astype(np.float32)), (h[:50].copy(), lo[:50].copy(), c[:50].copy())):
        indicators.prepare_windows(*args, LENGTH)
    assert not indicators._prepared.__dict__.get("table")


def test_nothing_stays_in_memory_after_a_backtest():
    with contextlib.redirect_stdout(io.StringIO()):
        result = backtest.run_backtest(initial_capital=100000, days=8, verbose=False)
    gc.collect()
    assert result["total_trades"] and not indicators._prepared.table and "last" not in indicators._prepared.__dict__


def test_backtest_matches_a_run_without_the_batch(monkeypatch):
    def run():
        with contextlib.redirect_stdout(io.StringIO()):
            return backtest.run_backtest(initial_capital=100000, days=12, verbose=False)
    fast = run()
    monkeypatch.setattr(backtest, "prepare_windows", lambda *a: None)
    assert run() == fast and fast["total_trades"] > 20


def test_strategies_cannot_change_a_shared_row():
    h, lo, c = bars()
    indicators.prepare_windows(h, lo, c, LENGTH)
    with pytest.raises(ValueError):
        indicators.ema(c[:LENGTH], 9)[50] = 0.0


def test_live_calls_never_touch_the_batch():
    """The paper engine prepares nothing, so the lookup must cost it one dictionary read."""
    h, lo, c = bars(n=150)
    strategies.SignalAggregator().evaluate_all("QA", 149, 10, c, h, lo, np.full(150, 1e5), c, np.ones(150), np.full(150, 50.0))
    assert "table" not in indicators._prepared.__dict__


def _loop_relative_volume(volumes, period=20):
    result = np.ones(len(volumes))
    for i in range(period, len(volumes)):
        avg = np.mean(volumes[max(0, i - period):i])
        if avg > 0:
            result[i] = volumes[i] / avg
    return result


def _loop_supertrend(highs, lows, closes, period=10, multiplier=3.0):
    n, atr = len(closes), indicators.atr(highs, lows, closes, period)
    hl2 = (highs + lows) / 2.0
    up, low = np.array([hl2[i] + multiplier * atr[i] for i in range(n)]), np.array([hl2[i] - multiplier * atr[i] for i in range(n)])
    values, direction = np.zeros(n), np.ones(n)
    for i in range(1, n):
        if not (low[i] > low[i - 1] or closes[i - 1] < low[i - 1]):
            low[i] = low[i - 1]
        if not (up[i] < up[i - 1] or closes[i - 1] > up[i - 1]):
            up[i] = up[i - 1]
        if direction[i - 1] == 1:
            direction[i] = -1 if closes[i] < low[i] else 1
        else:
            direction[i] = 1 if closes[i] > up[i] else -1
        values[i] = low[i] if direction[i] == 1 else up[i]
    return values, direction


@pytest.mark.parametrize("seed", range(5))
def test_rewritten_loops_are_bit_identical(seed):
    h, lo, c = bars(n=300, seed=seed, flat=seed == 4)
    rng = np.random.default_rng(seed)
    volume = rng.integers(0, 90_000, 300).astype(float)
    volume[40:75] = 0
    assert np.array_equal(indicators.relative_volume(volume), _loop_relative_volume(volume))
    assert np.array_equal(indicators.relative_volume(volume[:20]), np.ones(20))
    st = indicators.supertrend(h, lo, c)
    values, direction = _loop_supertrend(h, lo, c)
    assert np.array_equal(st.values, values) and np.array_equal(st.direction, direction)
