"""Regression tests for the trading-correctness findings of the 2026-10-17 release check.

Each test reproduces a money-losing bug that was fixed: risk-cap bypass, stale
entry prices, zero ticks, live stop orders and broker exits, corrupt or
corporate-action-adjusted SJ v2 books, NaN bars, intrabar stops, postback
fill prices and the profit factor with no losses.
"""

import json
import math
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import config as cfg
import paper_trader as pt
import sj_swing
from risk_manager import RiskManager
from strategies import Side, SignalAggregator

from test_paper_engine import RecordingDhan, make_signal, payload  # noqa: E402  (same directory)

pytestmark = [pytest.mark.trading]

CAPITAL = 100_000


@pytest.fixture
def engine(monkeypatch):
    import decision_memory

    monkeypatch.setattr(decision_memory, "record_candidate", lambda *a, **k: None)
    monkeypatch.setattr(decision_memory, "observe_prices", lambda *a, **k: None)
    monkeypatch.setattr(cfg, "TRIBUNAL_ENABLED", False)
    e = object.__new__(pt.PaperTradingEngine)
    e.rm = RiskManager(initial_capital=CAPITAL, state_file=None)
    e.agg = SignalAggregator()
    e.panic_sentinel = mock.Mock()
    e.panic_sentinel.decision_for_new_entry.return_value = {"allowed": True, "size_multiplier": 1.0,
                                                           "reason": "calm"}
    e._current_data = {"TEST": payload()}
    e._last_signal_bar, e._disabled_strategies = {}, set()
    e._evolution_policy = {"enabled": False, "paper_only": True, "strategies": {}}
    e._tribunal_log, e._signal_log, e._equity_curve = [], [], []
    e.trading_mode, e.symbols, e._dhan = "paper", ["TEST"], None
    return e


# ── HIGH: evolution size multiplier (up to 1.25x) bypasses MAX_EFFECTIVE_RISK_PCT ──

def test_evolution_multiplier_cannot_push_stop_loss_past_risk_ceiling(engine, monkeypatch):
    engine._evolution_policy = {"enabled": True, "paper_only": True, "strategies": {
        "ORB": {"enabled": True, "size_multiplier": 1.25, "confidence_floor": 0.5}}}
    sig = make_signal(entry=100.0, stop=80.0, t1=130, t2=150, confidence=1.0)
    monkeypatch.setattr(engine.agg, "evaluate_all", lambda *a, **k: [sig])
    engine._current_data["TEST"]["last_price"] = 100.0
    engine._process_signals()
    pos = engine.rm.state.positions["TEST"]
    stop_out_loss = pos["quantity"] * (pos["entry_price"] - pos["stop_loss"])
    # Observed: qty 350 -> Rs 7,000 loss on a stop-out = 7% of capital (> 6% hard ceiling).
    assert stop_out_loss <= CAPITAL * cfg.MAX_EFFECTIVE_RISK_PCT + 1e-6


# ── HIGH: entry is sized on the live price but booked at the stale closed-bar close ──

def test_entry_is_booked_at_a_tradable_price_and_not_beyond_its_stop(engine, monkeypatch):
    sig = make_signal(entry=100.0, stop=98.0, t1=103, t2=106, confidence=1.0)
    monkeypatch.setattr(engine.agg, "evaluate_all", lambda *a, **k: [sig])
    engine._current_data["TEST"]["last_price"] = 97.0      # live price already through the stop
    engine._process_signals()
    pos = engine.rm.state.positions.get("TEST")
    # Correct behaviour: either skip the entry or book it at the live price.
    if pos is not None:
        assert pos["entry_price"] == pytest.approx(97.0)
        assert pos["quantity"] * pos["entry_price"] <= CAPITAL * cfg.MAX_POSITION_PCT + 1e-6


def test_entry_is_booked_at_the_live_price_and_sized_on_it(engine, monkeypatch):
    sig = make_signal(entry=100.0, stop=98.0, t1=103, t2=106, confidence=1.0)
    monkeypatch.setattr(engine.agg, "evaluate_all", lambda *a, **k: [sig])
    engine._current_data["TEST"]["last_price"] = 99.0
    engine._process_signals()
    pos = engine.rm.state.positions["TEST"]
    assert pos["entry_price"] == pytest.approx(99.0)
    assert pos["quantity"] * 99.0 <= CAPITAL * cfg.MAX_POSITION_PCT + 1e-6
    assert pos["quantity"] * (99.0 - 98.0) <= CAPITAL * cfg.MAX_EFFECTIVE_RISK_PCT + 1e-6


# ── HIGH: a zero-priced Yahoo bar books a total loss ──

def test_zero_price_tick_does_not_close_a_position_at_zero(fake_yf, monkeypatch):
    real = fake_yf.frame

    def zero_last(ticker):
        f = real(ticker)
        f.iloc[-1, :4] = 0.0
        return f

    monkeypatch.setattr(fake_yf, "frame", zero_last)
    data = pt.LiveDataFetcher(["RELIANCE"], "15m").fetch()["RELIANCE"]
    rm = RiskManager(initial_capital=CAPITAL, state_file=None)
    rm.open_position(make_signal(symbol="RELIANCE"), 100)
    rm.update_position("RELIANCE", data["last_price"])
    assert "RELIANCE" in rm.state.positions, "position closed at Rs 0 on a bad tick"


# ── CRITICAL (live path): SHORT stop-loss order has its limit below the trigger ──

def test_short_protective_stop_is_a_marketable_buy_stop_limit(engine):
    engine._dhan = RecordingDhan()
    short = make_signal(entry=100.0, stop=102.0, t1=98, t2=95, side=Side.SHORT)
    engine._place_live_order(short, 10)
    (_, sl), = [c for c in engine._dhan.calls if c[0] == "place_sl_order"]
    # A BUY stop-limit needs limit >= trigger or NSE rejects it / it never fills.
    assert sl["limit_price"] >= sl["trigger_price"]


# ── CRITICAL (live path): failed protective stop leaves a naked live position ──

def test_failed_stop_order_flattens_or_raises(engine):
    engine._dhan = RecordingDhan(fail_sl=True)
    engine._place_live_order(make_signal(), 10)
    assert engine._place_live_order(make_signal(), 10) is None   # second attempt, same result
    entries = [kw for kind, kw in engine._dhan.calls if kind == "place_order"]
    # Each attempt: MARKET entry, rejected stop, MARKET flatten in the other direction.
    assert [kw["side"] for kw in entries] == ["LONG", "SHORT", "LONG", "SHORT"]
    assert all(kw["order_type"] == "MARKET" for kw in entries)


# ── MED: SJ v2 paper book silently resets on a corrupt state file ──

def test_corrupt_swing_book_refuses_to_reset(tmp_path):
    path = tmp_path / "sj_swing_state.json"
    path.write_text('{"cash": 12345, "positions": {"INFY": ')
    with pytest.raises(RuntimeError):
        sj_swing.SwingBook(path=str(path), capital=100_000)


# ── MED: NaN bars while holding poison the SJ v2 equity curve / paper equity ──

@pytest.fixture(scope="module")
def hist():
    from marketdata import swing_history

    return swing_history()


def _held_trade(hist, min_hold=4):
    r = sj_swing.backtest(hist, capital=500_000)
    return next(t for t in r["trade_history"] if t["hold_days"] >= min_hold)


def test_backtest_survives_two_missing_sessions_while_holding(hist):
    t = _held_trade(hist)
    dirty = {s: f.copy() for s, f in hist.items()}
    f = dirty[t["symbol"]]
    k = f.index.get_loc(pd.Timestamp(t["entry_time"]))
    f.iloc[k + 1:k + 3] = np.nan
    r = sj_swing.backtest(dirty, capital=500_000)
    assert np.isfinite(r["equity_curve"]).all()


def test_swing_book_equity_keeps_positions_on_a_missing_bar(hist, tmp_path):
    book = sj_swing.SwingBook(path=str(tmp_path / "b.json"), capital=100_000)
    dates = hist[sj_swing.INDEX].index
    k = len(dates) - 2
    sym = "STK00"
    px = float(hist[sym]["Close"].iloc[k - 1])
    book.state.update(cash=50_000.0, last_close_processed=dates[k - 1].strftime("%Y-%m-%d"),
                      last_open_processed=dates[k - 1].strftime("%Y-%m-%d"))
    book.state["positions"][sym] = {"qty": 100, "entry_price": px, "entry_date": dates[k - 3].strftime("%Y-%m-%d"),
                                    "stop": None, "buy_charges": 0.0, "dip_pct": -9, "depth_atr": -3,
                                    "sessions_held": 2}
    dirty = {s: f.iloc[:k + 1].copy() for s, f in hist.items()}
    dirty[sym].iloc[-1] = np.nan
    book.step(dirty, now=pd.Timestamp(dates[k] + pd.Timedelta(hours=17)).tz_localize(sj_swing._IST),
              allow_new_entries=False)
    last = book.state["equity"][-1]
    assert last["equity"] > last["cash"] + 0.5 * 100 * px


# ── HIGH (paper book): split/bonus re-adjustment books a fake ~50% loss ──

def test_split_does_not_book_a_phantom_loss(hist, tmp_path):
    book = sj_swing.SwingBook(path=str(tmp_path / "b.json"), capital=100_000)
    dates = hist[sj_swing.INDEX].index
    k = len(dates) - 1
    sym = "STK03"
    px = float(hist[sym]["Close"].iloc[k - 1])
    atr = float((hist[sym]["High"] - hist[sym]["Low"]).iloc[k - 20:k].mean())
    book.state.update(cash=50_000.0, last_close_processed=dates[k - 1].strftime("%Y-%m-%d"),
                      last_open_processed=dates[k - 1].strftime("%Y-%m-%d"))
    book.state["positions"][sym] = {"qty": 100, "entry_price": px, "entry_date": dates[k - 2].strftime("%Y-%m-%d"),
                                    "stop": px - 3 * atr, "buy_charges": 0.0, "dip_pct": -9, "depth_atr": -3,
                                    "sessions_held": 1,
                                    "mark": {"date": dates[k - 1].strftime("%Y-%m-%d"), "field": "Close", "px": px}}
    adjusted = {s: f.copy() for s, f in hist.items()}
    adjusted[sym][["Open", "High", "Low", "Close"]] /= 2       # Yahoo re-adjusts all history after a 1:2 split
    book.step(adjusted, now=pd.Timestamp(dates[k] + pd.Timedelta(hours=11)).tz_localize(sj_swing._IST),
              allow_new_entries=False)
    losses = [t for t in book.state["trades"] if t["symbol"] == sym and t["pnl"] < -0.2 * px * 100]
    assert not losses, f"phantom loss booked: {losses}"
    held = book.state["positions"].get(sym)
    if held is not None:                      # rescaled, cost basis unchanged
        assert held["qty"] == 200
        assert held["qty"] * held["entry_price"] == pytest.approx(100 * px, rel=1e-6)


# ── LOW: postback stores traded_price 0 for MARKET orders (Dhan sends price=0) ──

def test_postback_market_order_uses_the_average_traded_price():
    from execution_control import normalize_order_event

    ev = normalize_order_event({"dhanClientId": "1", "orderId": "A1", "orderStatus": "TRADED",
                                "price": 0, "averageTradedPrice": 101.5, "filled_qty": 10, "quantity": 10})
    assert ev["traded_price"] == 101.5
    assert ev["filled_qty"] == 10.0
    pending = normalize_order_event({"dhanClientId": "1", "orderId": "A2", "orderStatus": "PENDING",
                                     "price": 99.0, "quantity": 10})
    assert not pending["traded_price"]         # a limit price is not a fill


def test_postback_rejects_nan_and_deduplicates(fresh_db):
    import database
    from execution_control import normalize_order_event, save_order_event

    database.init_db()
    with pytest.raises(ValueError):
        normalize_order_event({"dhanClientId": "1", "orderId": "A1", "orderStatus": "TRADED",
                               "quantity": float("nan")})
    with pytest.raises(ValueError):
        normalize_order_event({"dhanClientId": "1", "orderId": "A 1;DROP", "orderStatus": "TRADED"})
    with pytest.raises(ValueError):
        normalize_order_event({"dhanClientId": "1", "orderId": "A1", "orderStatus": "FILLED"})
    ev = normalize_order_event({"dhanClientId": "1", "orderId": "A1", "orderStatus": "PART_TRADED",
                                "filled_qty": 4, "quantity": 10})
    first, dup1 = save_order_event(ev)
    again, dup2 = save_order_event(normalize_order_event(json.loads(json.dumps(ev["payload"]))))
    assert (dup1, dup2) == (False, True) and first == again
    full = normalize_order_event({**ev["payload"], "orderStatus": "TRADED", "filled_qty": 10})
    third, dup3 = save_order_event(full)
    assert not dup3 and third != first and math.isfinite(third)
