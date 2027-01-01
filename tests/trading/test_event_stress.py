"""Event-day stress test: events map to the right sessions and scenarios scale with the book."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

import event_stress
import sj_swing

pytestmark = [pytest.mark.trading, pytest.mark.unit]


def _history(start="2016-06-01", periods=2600):
    """NIFTY plus two stocks on business days, with a -3% shock on every budget session."""
    idx = pd.bdate_range(start, periods=periods)
    rng = np.random.default_rng(3)
    budget_sessions = {idx[idx.searchsorted(pd.Timestamp(d))] for d, *_ in event_stress.event_dates("union_budget")
                       if idx.searchsorted(pd.Timestamp(d)) < len(idx)}

    def frame(base, vol, shock):
        rets = rng.normal(0.0003, vol, len(idx))
        for i, day in enumerate(idx):
            if day in budget_sessions:
                rets[i] = shock
        close = base * np.cumprod(1 + rets)
        return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                             "Volume": 1e6}, index=idx)

    return {sj_swing.INDEX: frame(18000, 0.008, -0.03), "AAA": frame(100, 0.015, -0.05), "BBB": frame(50, 0.015, 0.02)}


def test_every_event_type_has_dated_sourced_rows():
    for kind in event_stress.EVENT_TYPES:
        rows = event_stress.event_dates(kind)
        assert rows
        for d, label, source in rows:
            date.fromisoformat(d)
            assert label and source


def test_rbi_dates_all_come_from_the_rbi_archive_or_schedule():
    rows = event_stress.event_dates("rbi_policy")
    assert {src for _, _, src in rows} == {event_stress.RBI_ARCHIVE, event_stress.RBI_SCHEDULE}
    days = [d for d, _, _ in rows]
    assert days == sorted(set(days)) and len(days) == 64
    assert "2020-03-27" in days and "2022-05-04" in days          # off-cycle MPC decisions
    assert "2020-04-17" not in days and "2021-05-05" not in days  # Governor's statements, not MPC decisions


def test_verified_only_drops_unverified_rows(monkeypatch):
    monkeypatch.setattr(event_stress, "EVENTS", event_stress.EVENTS + [
        ("2019-01-15", "rbi_policy", "QA", event_stress.UNVERIFIED)])
    every = event_stress.event_dates("rbi_policy")
    verified = event_stress.event_dates("rbi_policy", verified_only=True)
    assert len(every) == len(verified) + 1
    assert all(src != event_stress.UNVERIFIED for _, _, src in verified)


def test_scheduled_meetings_show_as_upcoming_not_history():
    soon = event_stress.upcoming(date(2026, 11, 2), days=40)
    assert {"date": "2026-12-04", "type": "rbi_policy", "title": "RBI policy (scheduled)",
            "source": event_stress.RBI_SCHEDULE} in soon
    out = event_stress.study(_history(start="2020-01-01", periods=1500), "rbi_policy")
    assert all(e["date"] <= out["events"][-1]["session"] for e in out["events"])


def test_weekend_events_map_to_the_next_session():
    idx = pd.bdate_range("2025-01-27", periods=10)
    k = event_stress._session(idx, "2025-02-01")            # a Saturday budget
    assert idx[k] == pd.Timestamp("2025-02-03")


def test_market_moves_on_event_sessions_are_measured():
    out = event_stress.study(_history(), "union_budget")
    assert out["market"]["event_day"]["n"] == len(out["events"]) >= 10
    assert out["market"]["event_day"]["worst_pct"] == pytest.approx(-3.0, abs=1e-6)
    assert out["market"]["event_day"]["down_share_pct"] == 100.0
    assert out["market"]["normal_day"]["n"] > 2000


def test_position_scenarios_scale_with_quantity_and_price():
    hist = _history()
    out = event_stress.study(hist, "union_budget", {"AAA": {"qty": 10, "entry_price": 1}, "BBB": {"qty": 4, "entry_price": 1}},
                             equity=100000)
    rows = {r["symbol"]: r for r in out["positions"]}
    last = float(hist["AAA"]["Close"].iloc[-1])
    assert rows["AAA"]["worst_pct"] == pytest.approx(-5.0, abs=1e-6)
    assert rows["AAA"]["worst_pnl"] == pytest.approx(10 * last * -0.05, abs=0.01)
    assert rows["BBB"]["worst_pct"] == pytest.approx(2.0, abs=1e-6)   # never fell: worst is still +2%
    assert out["book"]["worst_pnl"] == pytest.approx(rows["AAA"]["worst_pnl"] + rows["BBB"]["worst_pnl"], abs=0.02)
    assert out["book"]["worst_pct_of_equity"] == pytest.approx(out["book"]["worst_pnl"] / 1000, abs=1e-3)


def test_missing_symbols_are_reported_not_dropped():
    out = event_stress.study(_history(), "union_budget", {"GONE": {"qty": 1, "entry_price": 10}})
    assert out["positions"] == [{"symbol": "GONE", "qty": 1, "n": 0, "note": "No price history for this symbol"}]


def test_strategy_rows_use_the_backtest():
    from marketdata import swing_history
    hist = swing_history(symbols=10, n=2400)
    bt = sj_swing.backtest(hist)
    out = event_stress.study(hist, "rbi_policy", backtest=bt)
    s = out["strategy"]
    assert s["trades_across_event"]["n"] + s["other_trades"]["n"] == len(bt["trade_history"])
    assert s["event_day"]["n"] > 0


def test_upcoming_includes_the_next_budget_by_convention():
    soon = event_stress.upcoming(date(2027, 1, 10), days=30)
    assert any(e["type"] == "union_budget" and e["date"] == "2027-02-01" for e in soon)
    assert all(date(2027, 1, 10) <= date.fromisoformat(e["date"]) <= date(2027, 2, 9) for e in soon)


def test_unknown_event_type_is_rejected():
    with pytest.raises(ValueError):
        event_stress.event_dates("fomc")
