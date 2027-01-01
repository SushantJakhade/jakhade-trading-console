"""Regression tests for the 2026-11 performance pass: faster code must return identical numbers."""

import numpy as np
import pytest

import indicators

pytestmark = [pytest.mark.trading, pytest.mark.unit]


def _python_true_range(h, lo, c):
    """The pre-vectorisation formulation, kept as the reference."""
    tr = [h[0] - lo[0]]
    for i in range(1, len(c)):
        tr.append(max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1])))
    return np.array(tr)


def test_vectorised_true_range_matches_python_max_including_nans():
    rng = np.random.default_rng(11)
    for _ in range(500):
        n = int(rng.integers(2, 40))
        c = rng.normal(100, 2, n)
        h, lo = c + rng.random(n), c - rng.random(n)
        for arr in (c, h, lo):
            arr[rng.random(n) < 0.15] = np.nan
        assert np.array_equal(_python_true_range(h, lo, c), indicators._true_range(h, lo, c), equal_nan=True)


def _python_ema(data, period):
    out = np.full(len(data), np.nan)
    if len(data) < period:
        return out
    prev = float(np.mean(data[:period]))
    out[period - 1] = prev
    k = 2.0 / (period + 1)
    for i in range(period, len(data)):
        prev = data[i] * k + prev * (1 - k)
        out[i] = prev
    return out


def test_ema_is_bit_identical_to_the_reference_loop():
    rng = np.random.default_rng(12)
    for period in (3, 8, 9, 12, 21, 26, 50):
        data = np.cumsum(rng.normal(0, 1, 300)) + 100
        assert np.array_equal(_python_ema(data, period), indicators.ema(data, period), equal_nan=True)


def test_memoised_results_cannot_be_corrupted_by_callers():
    rng = np.random.default_rng(13)
    c = np.cumsum(rng.normal(0, 1, 120)) + 100
    h, lo = c + 1, c - 1
    first = indicators.adx(h, lo, c)
    expected = first.adx.copy()
    first.adx[:] = -1.0                       # a caller editing its result in place
    second = indicators.adx(h, lo, c)
    assert np.array_equal(second.adx, expected)
    band = indicators.bollinger_bands(c)
    band.upper[:] = 0
    assert not np.array_equal(indicators.bollinger_bands(c).upper[-5:], np.zeros(5))


def test_memo_keys_on_exact_bytes_not_identity():
    c = np.linspace(100, 120, 60)
    a = indicators._atr(c + 1, c - 1, c, 14)
    shifted = c.copy()
    shifted[-1] += 5                         # same shape, one changed value
    b = indicators._atr(shifted + 1, shifted - 1, shifted, 14)
    assert a[-1] != b[-1]


def test_memo_stays_bounded():
    rng = np.random.default_rng(14)
    for _ in range(indicators._MEMO_ENTRIES + 50):
        c = rng.normal(100, 1, 40)
        indicators.stochastic(c + 1, c - 1, c)
    assert len(indicators._memo_local.cache) <= indicators._MEMO_ENTRIES


def test_backtest_trades_carry_bar_time_not_wall_clock():
    import contextlib
    import io

    import backtest
    with contextlib.redirect_stdout(io.StringIO()):
        result = backtest.run_backtest(initial_capital=100000, days=15, verbose=False)
    trades = result["trade_history"]
    assert trades
    stamps = set()
    for t in trades:
        assert t["entry_time"] <= t["exit_time"]
        assert len(t["entry_time"]) <= 19 and "T" not in t["entry_time"]   # bar format, not isoformat()
        stamps.add(t["exit_time"][:10])
    assert len(stamps) > 1            # spread over sessions, not all "today"


def test_live_risk_manager_still_uses_the_clock():
    from datetime import datetime
    from types import SimpleNamespace

    from risk_manager import RiskManager
    from strategies import Side, StrategyName

    rm = RiskManager(initial_capital=100000, state_file=None)
    signal = SimpleNamespace(symbol="QA", side=Side.LONG, strategy=StrategyName.ORB, entry_price=100.0,
                             stop_loss=98.0, target_1=102.0, target_2=104.0, confidence=0.7)
    pos = rm.open_position(signal, 10)
    assert datetime.fromisoformat(pos.entry_time).date() == datetime.now().date()


def test_new_decision_kinds_are_recorded():
    import decision_memory
    assert {"price_moved", "broker_failed"} <= decision_memory.DECISIONS


def test_sj_history_cache_round_trips(tmp_path):
    import sj_swing
    from marketdata import swing_history
    hist = swing_history(symbols=3, n=50)
    path = str(tmp_path / "daily.npz")
    sj_swing._write_history_cache(path, hist)
    back = sj_swing._read_history_cache(path)
    assert set(back) == set(hist)
    for sym, frame in hist.items():
        assert np.array_equal(back[sym][frame.columns].to_numpy(), frame.to_numpy())
        assert back[sym].index.equals(frame.index)
