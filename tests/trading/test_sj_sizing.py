"""SJ v2 sell-off sizing: breadth is counted across the universe, positions are
larger on sell-off days, leftovers are skipped and the paper book sizes like the backtest."""

import os
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import honesty
import sj_swing

pytestmark = [pytest.mark.trading, pytest.mark.unit]

N = 300
DIP_DAY = 259


def _frame(dates, close):
    close = np.asarray(close, float)
    opens = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame({"Open": opens, "High": np.maximum(opens, close) * 1.002,
                         "Low": np.minimum(opens, close) * 0.998, "Close": close, "Volume": 1e6}, index=dates)


def _path(drift, shocks=None):
    rets = np.full(N, drift)
    rets[0] = 0.0
    for day, r in (shocks or {}).items():
        rets[day] = r
    return 100 * np.cumprod(1 + rets)


def sell_off(dippers=4, calm=2):
    """`dippers` stocks fall 9.5% into DIP_DAY together and bounce; `calm` stocks never dip."""
    dates = pd.bdate_range("2024-01-01", periods=N)
    shocks = {d: -0.025 for d in range(DIP_DAY - 3, DIP_DAY + 1)}
    shocks.update({d: 0.03 for d in range(DIP_DAY + 1, N)})
    history = {sj_swing.INDEX: _frame(dates, 100 * _path(0.0005))}
    for i in range(dippers):
        history[f"DIP{i}"] = _frame(dates, _path(0.002 + i * 1e-4, shocks))
    for i in range(calm):
        history[f"CALM{i}"] = _frame(dates, _path(0.001))
    return history


def ist(day, hour=17):
    d = pd.Timestamp(day)
    return datetime(d.year, d.month, d.day, hour, 0, tzinfo=sj_swing._IST)


def _values(result):
    return sorted(t["entry"] * t["quantity"] for t in result["trade_history"])


EQUAL = replace(sj_swing.SwingParams(), panic_breadth=0)


def test_defaults_size_up_on_sell_off_days():
    p = sj_swing.SwingParams()
    assert p.panic_breadth >= 2 and p.panic_slots < p.slots


def test_breadth_counts_every_qualifying_stock_held_or_not():
    history = sell_off(dippers=4)
    panel = sj_swing.build_panel(history, EQUAL)
    assert sj_swing.breadth(panel, DIP_DAY, EQUAL) == 4
    assert sj_swing.breadth(panel, DIP_DAY - 10, EQUAL) == 0
    held = {"DIP0", "DIP1"}
    assert len(sj_swing.candidates(panel, DIP_DAY, EQUAL, exclude=held)) == 2
    gated = replace(EQUAL, min_breadth=4)
    assert len(sj_swing.candidates(panel, DIP_DAY, gated, exclude=held)) == 2   # held stocks still count
    assert sj_swing.candidates(panel, DIP_DAY, replace(EQUAL, min_breadth=5)) == []


def test_breadth_is_zero_when_the_market_filter_is_off():
    history = sell_off(dippers=4)
    history[sj_swing.INDEX] = _frame(history[sj_swing.INDEX].index, 100 * _path(-0.0005))
    panel = sj_swing.build_panel(history, EQUAL)
    assert sj_swing.breadth(panel, DIP_DAY, EQUAL) == 0


def test_positions_are_larger_on_a_sell_off_day():
    history = sell_off(dippers=4)
    equal = sj_swing.backtest(history, EQUAL, capital=100000)
    sized = sj_swing.backtest(history, replace(EQUAL, panic_breadth=4, panic_slots=5), capital=100000)
    assert len(equal["trade_history"]) == len(sized["trade_history"]) == 4
    assert max(_values(equal)) < 100000 / 15 * 1.01
    assert min(_values(sized)) > 100000 / 5 * 0.97
    assert sized["total_pnl"] > equal["total_pnl"] * 2.5


def test_a_lone_dip_keeps_the_normal_size():
    history = sell_off(dippers=1)
    sized = sj_swing.backtest(history, replace(EQUAL, panic_breadth=4, panic_slots=5), capital=100000)
    assert len(sized["trade_history"]) == 1
    assert _values(sized)[0] < 100000 / 15 * 1.01


def test_leftover_cash_does_not_open_a_scrap_position():
    history = sell_off(dippers=4)
    result = sj_swing.backtest(history, replace(EQUAL, panic_breadth=4, panic_slots=3), capital=100000)
    values = _values(result)
    assert len(values) == 3                                   # the fourth would get under 1% of equity
    assert min(values) > sj_swing.MIN_FILL * 100000 / 3


def test_sell_off_size_is_never_smaller_than_a_normal_position():
    history = sell_off(dippers=4)
    panel = sj_swing.build_panel(history, EQUAL)
    small_book = replace(EQUAL, slots=3, panic_breadth=4, panic_slots=6)
    assert sj_swing.size_slots(panel, DIP_DAY, small_book) == 3
    assert sj_swing.size_slots(panel, DIP_DAY, replace(EQUAL, panic_breadth=4, panic_slots=6)) == 6
    assert sj_swing.size_slots(panel, DIP_DAY, replace(EQUAL, panic_breadth=5, panic_slots=6)) == 15
    assert sj_swing.size_slots(panel, DIP_DAY, EQUAL) == 15


def test_sizing_settings_are_validated():
    for bad in ({"min_breadth": 0}, {"panic_breadth": -1}, {"panic_slots": 0}, {"panic_slots": 51}):
        with pytest.raises(ValueError):
            replace(sj_swing.SwingParams(), **bad).validate()


def test_paper_book_sizes_like_the_backtest(tmp_path):
    history = sell_off(dippers=4)
    params = replace(EQUAL, panic_breadth=4, panic_slots=5)
    dates = history["DIP0"].index

    def upto(k):
        return {s: df.iloc[:k + 1] for s, df in history.items()}

    book = sj_swing.SwingBook(path=os.path.join(tmp_path, "book.json"), params=params, capital=100000)
    book.step(upto(DIP_DAY - 1), now=ist(dates[DIP_DAY - 1]))
    book.step(upto(DIP_DAY), now=ist(dates[DIP_DAY]))
    assert {o["size_slots"] for o in book.state["pending_entries"]} == {5}
    for k in range(DIP_DAY + 1, DIP_DAY + 5):
        book.step(upto(k), now=ist(dates[k]))
    mine = sorted((t["symbol"], t["quantity"]) for t in book.state["trades"])
    theirs = sorted((t["symbol"], t["quantity"]) for t in sj_swing.backtest(history, params, capital=100000)["trade_history"])
    assert mine == theirs and len(mine) == 4


def test_paper_book_honours_orders_saved_before_sizing_existed(tmp_path):
    history = sell_off(dippers=1)
    dates = history["DIP0"].index
    book = sj_swing.SwingBook(path=os.path.join(tmp_path, "book.json"), params=EQUAL, capital=100000)
    book.step({s: df.iloc[:DIP_DAY] for s, df in history.items()}, now=ist(dates[DIP_DAY - 1]))
    book.step({s: df.iloc[:DIP_DAY + 1] for s, df in history.items()}, now=ist(dates[DIP_DAY]))
    for order in book.state["pending_entries"]:
        order.pop("size_slots")                               # a book file written by the previous version
    book.step({s: df.iloc[:DIP_DAY + 2] for s, df in history.items()}, now=ist(dates[DIP_DAY + 1], 10))
    pos = book.state["positions"]["DIP0"]
    assert pos["qty"] * pos["entry_price"] < 100000 / 15 * 1.01


def test_scan_reports_the_sell_off_state():
    history = sell_off(dippers=4)
    upto = {s: df.iloc[:DIP_DAY + 1] for s, df in history.items()}
    on = sj_swing.scan(upto, replace(EQUAL, panic_breadth=4, panic_slots=5))["sell_off"]
    assert on == {"qualifying": 4, "threshold": 4, "active": True, "position_pct": 20.0, "needed": 1}
    off = sj_swing.scan(upto, replace(EQUAL, panic_breadth=5, panic_slots=5))["sell_off"]
    assert off["active"] is False and off["position_pct"] == pytest.approx(100 / 15, abs=0.05)


def test_sizing_study_counts_towards_the_honesty_trials():
    research = sj_swing.RESEARCH_SNAPSHOT
    assert research["sizing_study"]["configs"] > 0
    from marketdata import swing_history
    score = honesty.score_sj_swing(swing_history(symbols=12, n=900))
    assert score["trials"]["prior_research"] >= research["swing_plateau"]["configs"] + research["sizing_study"]["configs"]
