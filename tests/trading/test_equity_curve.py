"""The dashboard's equity curve is rebuilt from the closed trades, and unchanged polls cost nothing."""

import json
import random
from datetime import datetime, timedelta

import pytest

from paper_trader import realised_curve
from risk_manager import PortfolioState, RiskManager

pytestmark = [pytest.mark.trading, pytest.mark.unit]

START = datetime(2026, 10, 1, 9, 0)


def traded_account(seed, tmp_path, rounds=60):
    """A random run of real opens, half closes and closes, with the capital written down after each."""
    pick, rm = random.Random(seed), RiskManager(initial_capital=100_000, state_file=str(tmp_path / f"account{seed}.json"))
    now, seen = START, []
    for i in range(rounds):
        now += timedelta(minutes=pick.randint(3, 900))
        rm.bar_time = now.isoformat()
        symbol, entry, qty = f"S{i % 5}", pick.uniform(50, 500), pick.randint(1, 40)
        rm.state.positions[symbol] = {"symbol": symbol, "side": pick.choice(["LONG", "SHORT"]), "strategy": "ORB", "entry_price": entry,
                                      "quantity": qty, "initial_quantity": qty, "stop_loss": entry * 0.9, "confidence": 0.5,
                                      "entry_time": now.isoformat()}
        for step in ("_partial_book", "_close") if pick.random() < 0.5 else ("_close",):
            if symbol not in rm.state.positions:
                break
            now += timedelta(minutes=pick.randint(1, 300))
            rm.bar_time = now.isoformat()
            price = entry * pick.uniform(0.95, 1.06)
            getattr(rm, step)(symbol, price, *(("TARGET",) if step == "_close" else ()))
            seen.append((now, rm.state.capital))
    return rm, seen, now


def value_at(curve, when):
    stamp = when.strftime("%Y-%m-%d %H:%M:%S")
    return [p["capital"] for p in curve if p["timestamp"] <= stamp][-1]


@pytest.mark.parametrize("seed", range(6))
def test_it_matches_the_capital_at_every_close(tmp_path, seed):
    rm, seen, last = traded_account(seed, tmp_path)
    curve = realised_curve(rm.state, last, last + timedelta(days=1))
    assert curve[0]["capital"] == pytest.approx(100_000, abs=0.5) and curve[-1]["capital"] == round(rm.state.capital, 2)
    assert [p["timestamp"] for p in curve] == sorted({p["timestamp"] for p in curve})
    for when, capital in seen:
        assert value_at(curve, when) == pytest.approx(capital, abs=0.5)      # trades store their P&L to the paisa


def test_a_half_closed_position_counts_from_the_moment_it_was_booked(tmp_path):
    rm = RiskManager(initial_capital=100_000, state_file=None)
    rm.state.positions["AAA"] = {"symbol": "AAA", "side": "LONG", "strategy": "ORB", "entry_price": 100.0, "quantity": 100,
                                 "initial_quantity": 100, "stop_loss": 95.0, "confidence": 0.5, "entry_time": START.isoformat()}
    rm.bar_time = (START + timedelta(hours=1)).isoformat()
    rm._partial_book("AAA", 110.0)
    curve = realised_curve(rm.state, START, START + timedelta(hours=2))
    assert value_at(curve, START + timedelta(minutes=59)) == 100_000
    assert value_at(curve, START + timedelta(minutes=61)) == round(rm.state.capital, 2) > 100_400


def test_it_survives_a_restart_and_stays_small(tmp_path):
    rm, _, last = traded_account(3, tmp_path)
    again = RiskManager(initial_capital=100_000, state_file=rm.state_file)
    now = last + timedelta(days=200)
    curve = realised_curve(again.state, now, now)
    assert curve == realised_curve(rm.state, now, now) and len(curve) < 600
    assert curve[0]["timestamp"] == min(t["entry_time"] for t in rm.state.trade_history).replace("T", " ")[:19]


def test_a_trade_without_a_readable_time_still_adds_up():
    state = PortfolioState(initial_capital=1000, capital=1080,
                           trade_history=[{"pnl": 50, "exit_time": None}, {"pnl": 30, "exit_time": "2026-10-02T10:00:00+05:30"}])
    curve = realised_curve(state, datetime(2026, 10, 1), datetime(2026, 10, 3))
    assert curve[0]["capital"] == 1050 and curve[-1]["capital"] == 1080
    assert realised_curve(PortfolioState(), START, START) == [{"timestamp": "2026-10-01 09:00:00", "capital": PortfolioState().capital}]


# ── polls ──

def test_an_unchanged_answer_is_not_sent_twice(admin_client):
    first = admin_client.get("/api/strategies")
    tag = first.headers["ETag"]
    assert first.status_code == 200 and tag.startswith("W/") and first.headers["Cache-Control"] == "private, no-cache"
    again = admin_client.get("/api/strategies", headers={"If-None-Match": tag, "Accept-Encoding": "gzip"})
    assert again.status_code == 304 and again.data == b""
    changed = admin_client.get("/api/strategies", headers={"If-None-Match": 'W/"something-else"'})
    assert changed.status_code == 200 and json.loads(changed.data) == json.loads(first.data)


def test_other_answers_carry_no_tag(admin_client, client):
    assert "ETag" not in admin_client.get("/api/chart/%00").headers                       # an error
    assert "ETag" not in client.get("/api/strategies").headers                            # not signed in
    assert "ETag" not in admin_client.get("/").headers                                    # pages hold the CSRF token
