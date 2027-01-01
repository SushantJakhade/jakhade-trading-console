"""Backtest integrity for SJ v2 swing: determinism, no look-ahead, sane accounting,
and robustness to the bad bars Yahoo actually serves."""

import math

import numpy as np
import pytest

import sj_swing

pytestmark = [pytest.mark.trading, pytest.mark.integration]

CAPITAL = 500_000


@pytest.fixture(scope="module")
def history():
    from marketdata import swing_history

    return swing_history()


@pytest.fixture(scope="module")
def result(history):
    return sj_swing.backtest(history, capital=CAPITAL)


def _truncate(history, n):
    return {s: f.iloc[:n] for s, f in history.items()}


def test_fixture_produces_trades(result):
    # Guards the other tests: an empty trade log would make them vacuous.
    assert result["total_trades"] >= 5


def test_backtest_is_deterministic(history, result):
    again = sj_swing.backtest(history, capital=CAPITAL)
    assert again["equity_curve"] == result["equity_curve"]
    assert again["trade_history"] == result["trade_history"]


@pytest.mark.parametrize("cut", [380, 450, 520])
def test_no_look_ahead_future_bars_do_not_change_the_past(history, result, cut):
    short = sj_swing.backtest(_truncate(history, cut), capital=CAPITAL)
    n = len(short["equity_curve"])
    assert short["equity_dates"] == result["equity_dates"][:n]
    assert short["equity_curve"] == pytest.approx(result["equity_curve"][:n], rel=1e-9, abs=1e-6)
    closed_before = [t for t in result["trade_history"] if t["exit_time"] < short["equity_dates"][-1]]
    assert [t["symbol"] for t in short["trade_history"]][:len(closed_before)] == \
           [t["symbol"] for t in closed_before]


def test_equity_curve_is_finite_and_positive(result):
    eq = np.array(result["equity_curve"], float)
    assert np.isfinite(eq).all() and (eq > 0).all()
    assert result["current_capital"] == pytest.approx(eq[-1], abs=0.01)


def test_trade_log_is_internally_consistent(result):
    for t in result["trade_history"]:
        assert t["reason"] in ("BOUNCE", "TIME", "STOP")
        assert t["exit_time"] >= t["entry_time"]
        assert t["charges"] >= 0
        assert math.isfinite(t["pnl"])
    assert result["wins"] + result["losses"] == result["total_trades"]
    assert sum(result["exit_reasons"].values()) == result["total_trades"]


def test_zero_costs_means_zero_charges_and_more_money(history, result):
    free = sj_swing.backtest(history, capital=CAPITAL, cost_multiplier=0.0)
    assert free["total_charges"] == 0
    assert result["total_charges"] > 0
    if [t["symbol"] for t in free["trade_history"]] == [t["symbol"] for t in result["trade_history"]]:
        assert free["current_capital"] >= result["current_capital"]


def test_slots_bound_concurrent_positions(history):
    params = sj_swing.SwingParams(slots=2)
    r = sj_swing.backtest(history, params=params, capital=CAPITAL)
    assert len(r["open_positions"]) <= 2
    events = sorted([(t["entry_time"], 1) for t in r["trade_history"]] +
                    [(t["exit_time"], -1) for t in r["trade_history"]], key=lambda e: (e[0], e[1]))
    live = peak = 0
    for _, delta in events:
        live += delta
        peak = max(peak, live)
    assert peak <= 2


def test_nan_rows_and_holiday_bars_do_not_break_the_run(history):
    dirty = {s: f.copy() for s, f in history.items()}
    stk = dirty["STK00"]
    stk.iloc[300:303] = np.nan                      # Yahoo NaN rows
    stk.iloc[310, stk.columns.get_loc("Volume")] = 0  # flat holiday bar
    for col in ("Open", "High", "Low", "Close"):
        stk.iloc[310, stk.columns.get_loc(col)] = stk.iloc[309][col]
    r = sj_swing.backtest(dirty, capital=CAPITAL)
    assert np.isfinite(r["equity_curve"]).all()


@pytest.mark.parametrize("bad", [
    {"dip_lookback": 0}, {"dip_threshold": 0.1}, {"slots": 0}, {"max_hold_days": 0},
    {"entry": "midday"}, {"stop_atr": -1},
])
def test_invalid_params_are_rejected(bad):
    with pytest.raises(ValueError):
        sj_swing.SwingParams(**bad).validate()


def test_too_little_history_is_rejected(history):
    with pytest.raises(ValueError):
        sj_swing.backtest(_truncate(history, 150), capital=CAPITAL)
