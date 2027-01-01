"""Live order handling (live_execution.py and its engine wiring), the live-mode
latch, the NSE holiday calendar, stale-session data, intrabar backtest stops and
other trading fixes from the 2026-10-17 release check.

Every broker here is a recording fake; nothing reaches Dhan.
"""

from unittest import mock

import pytest
from freezegun import freeze_time

import backtest
import config as cfg
import live_execution as lx
import paper_trader as pt
from risk_manager import RiskManager
from strategies import Side, SignalAggregator

from test_paper_engine import RecordingDhan, make_signal, payload  # noqa: E402  (same directory)

pytestmark = [pytest.mark.trading, pytest.mark.unit]

CAPITAL = 100_000


@pytest.fixture
def live_engine(monkeypatch):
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
    e.trading_mode, e.symbols = "live", ["TEST"]
    e._dhan = RecordingDhan()
    e._live = lx.LiveExecutor(e._dhan, fill_timeout=0, poll=0, sleep=lambda s: None)
    return e


def kinds(dhan):
    return [c[0] for c in dhan.calls]


# ── order prices ─────────────────────────────────────────

@pytest.mark.parametrize("side,stop", [("LONG", 97.93), ("SHORT", 102.02), ("LONG", 1234.56), ("SHORT", 8.01)])
def test_stop_orders_are_marketable_and_on_the_tick_grid(side, stop):
    trigger, limit = lx.stop_order_prices(side, stop)
    for price in (trigger, limit):
        assert abs(round(price / lx.TICK) * lx.TICK - price) < 1e-9
    if side == "LONG":       # SELL stop-limit: limit at or below the trigger, trigger not above the stop
        assert limit <= trigger <= stop
    else:                    # BUY stop-limit: limit at or above the trigger, trigger not below the stop
        assert limit >= trigger >= stop


# ── entries ──────────────────────────────────────────────

def test_live_entry_books_the_broker_fill_and_records_the_stop_order(live_engine, monkeypatch):
    live_engine._dhan.fill_price = 99.4
    sig = make_signal(entry=100.0, stop=98.0, t1=103, t2=106, confidence=1.0)
    monkeypatch.setattr(live_engine.agg, "evaluate_all", lambda *a, **k: [sig])
    live_engine._current_data["TEST"]["last_price"] = 99.5
    live_engine._process_signals()
    pos = live_engine.rm.state.positions["TEST"]
    assert pos["entry_price"] == pytest.approx(99.4)
    assert pos["broker"]["sl_order_id"]
    assert kinds(live_engine._dhan) == ["place_order", "place_sl_order"]
    assert live_engine._dhan.calls[0][1]["order_type"] == "MARKET"


def test_unfilled_entry_is_cancelled_and_not_booked(live_engine, monkeypatch):
    live_engine._dhan.fill = False
    monkeypatch.setattr(live_engine.agg, "evaluate_all", lambda *a, **k: [make_signal(confidence=1.0)])
    live_engine._process_signals()
    assert "TEST" not in live_engine.rm.state.positions
    assert kinds(live_engine._dhan) == ["place_order", "cancel_order"]


def test_rejected_stop_flattens_and_the_paper_book_stays_flat(live_engine, monkeypatch):
    live_engine._dhan.fail_sl = True
    alerts = []
    live_engine._live._alert = alerts.append
    monkeypatch.setattr(live_engine.agg, "evaluate_all", lambda *a, **k: [make_signal(confidence=1.0)])
    live_engine._process_signals()
    assert "TEST" not in live_engine.rm.state.positions
    sides = [kw["side"] for kind, kw in live_engine._dhan.calls if kind == "place_order"]
    assert sides == ["LONG", "SHORT"]
    assert alerts and "flattened" in alerts[0]


def test_fill_beyond_the_stop_is_flattened(live_engine):
    live_engine._dhan.fill_price = 97.0
    assert live_engine._place_live_order(make_signal(entry=100, stop=98), 10, 100.0) is None
    assert "place_sl_order" not in kinds(live_engine._dhan)
    assert [kw["side"] for kind, kw in live_engine._dhan.calls if kind == "place_order"] == ["LONG", "SHORT"]


def test_broker_error_response_is_not_treated_as_a_fill():
    dhan = mock.Mock()
    dhan.place_order.return_value = {"status": "failure", "remarks": "margin"}
    alerts = []
    ex = lx.LiveExecutor(dhan, alert=alerts.append, fill_timeout=0, poll=0, sleep=lambda s: None)
    assert ex.enter("TEST", "LONG", 10, 100.0, 98.0) is None
    assert alerts and "margin" in alerts[0]
    dhan.place_sl_order.assert_not_called()


# ── exits ────────────────────────────────────────────────

def _open_live(live_engine, monkeypatch, **sig):
    monkeypatch.setattr(live_engine.agg, "evaluate_all", lambda *a, **k: [make_signal(confidence=1.0, **sig)])
    live_engine._process_signals()
    live_engine._last_signal_bar.clear()
    monkeypatch.setattr(live_engine.agg, "evaluate_all", lambda *a, **k: [])
    return live_engine.rm.state.positions["TEST"]


def test_stop_exit_cancels_the_resting_stop_and_sends_the_close(live_engine, monkeypatch):
    pos = _open_live(live_engine, monkeypatch)
    sl_id, qty = pos["broker"]["sl_order_id"], pos["quantity"]
    live_engine._current_data["TEST"]["last_price"] = 97.5
    live_engine._process_signals()
    assert "TEST" not in live_engine.rm.state.positions
    assert ("cancel_order", sl_id) in live_engine._dhan.calls
    close = live_engine._dhan.calls[-1]
    assert close[0] == "place_order" and close[1]["side"] == "SHORT" and close[1]["qty"] == qty


def test_no_second_exit_when_the_broker_stop_already_executed(live_engine, monkeypatch):
    pos = _open_live(live_engine, monkeypatch)
    live_engine._dhan.orders[pos["broker"]["sl_order_id"]]["orderStatus"] = "TRADED"
    before = len(live_engine._dhan.calls)
    live_engine._current_data["TEST"]["last_price"] = 97.5
    live_engine._process_signals()
    assert "TEST" not in live_engine.rm.state.positions
    assert live_engine._dhan.calls[before:] == []          # no order that would open a short


def test_partial_booking_sells_half_and_re_protects_the_rest_at_breakeven(live_engine, monkeypatch):
    pos = _open_live(live_engine, monkeypatch)
    qty, entry = pos["quantity"], pos["entry_price"]
    live_engine._current_data["TEST"]["last_price"] = 103.5
    live_engine._process_signals()
    rest = live_engine.rm.state.positions["TEST"]
    new_calls = live_engine._dhan.calls[2:]
    assert [c[0] for c in new_calls] == ["cancel_order", "place_order", "place_sl_order"]
    assert new_calls[1][1]["qty"] == qty - rest["quantity"]
    assert new_calls[2][1]["qty"] == rest["quantity"]
    assert new_calls[2][1]["trigger_price"] <= entry
    assert rest["broker"]["sl_order_id"] != pos["broker"].get("entry_order_id")


def test_eod_exit_goes_to_the_broker(live_engine, monkeypatch):
    _open_live(live_engine, monkeypatch)
    results = live_engine._close_symbols({"TEST": 100.5})
    assert results and results[0]["reason"] == "EOD_EXIT"
    assert live_engine._dhan.calls[-1][1]["side"] == "SHORT"


def test_failed_close_alerts_and_re_protects(live_engine, monkeypatch):
    _open_live(live_engine, monkeypatch)
    live_engine._dhan.fail_close = True
    alerts = []
    live_engine._live._alert = alerts.append
    live_engine._close_symbols({"TEST": 100.5})
    assert any("close it at the broker" in a for a in alerts)
    assert live_engine._dhan.calls[-1][0] == "place_sl_order"   # position still protected


# ── live-mode latch ──────────────────────────────────────

def test_live_mode_needs_the_confirmation_variable(monkeypatch):
    monkeypatch.delenv("LIVE_TRADING_CONFIRM", raising=False)
    init_dhan = mock.Mock()
    monkeypatch.setattr(pt.PaperTradingEngine, "_init_dhan", init_dhan)
    monkeypatch.setattr(cfg, "PAPER_STATE_FILE", None)
    engine = pt.PaperTradingEngine(capital=CAPITAL, symbols=["TEST"], trading_mode="live")
    assert engine.trading_mode == "paper"
    init_dhan.assert_not_called()


# ── market calendar and stale data ───────────────────────

@freeze_time("2026-10-20 05:00:00")   # 10:30 IST on Dussehra
def test_nse_holiday_is_closed():
    assert not pt.is_market_open_for(pt.MarketType.NSE)
    assert pt.is_market_open_for(pt.MarketType.CRYPTO)


@freeze_time("2026-10-21 05:00:00")   # 10:30 IST, ordinary Wednesday
def test_trading_day_is_open_and_stale_bars_are_ignored():
    assert pt.is_market_open_for(pt.MarketType.NSE)
    assert pt._is_stale_session("TEST", payload(day="2026-10-20"))
    assert not pt._is_stale_session("TEST", payload(day="2026-10-21"))


# ── risk manager and backtest ────────────────────────────

@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), None])
def test_bad_ticks_never_exit_a_position(bad):
    rm = RiskManager(initial_capital=CAPITAL, state_file=None)
    rm.open_position(make_signal(), 10)
    assert rm.update_position("TEST", bad) is None
    assert rm.force_close_all({"TEST": bad}) == []
    assert "TEST" in rm.state.positions


def test_profit_factor_with_only_winners_is_unbounded():
    rm = RiskManager(initial_capital=CAPITAL, state_file=None)
    rm.open_position(make_signal(), 10)
    rm.update_position("TEST", 103.5)          # T1: half booked
    rm.update_position("TEST", 106.5)          # T2: rest closed
    assert rm.get_stats()["wins"] == 1
    assert rm.get_stats()["profit_factor"] is None
    assert RiskManager(initial_capital=CAPITAL, state_file=None).get_stats()["profit_factor"] == 0.0


def test_size_multiplier_is_applied_inside_the_risk_caps():
    rm = RiskManager(initial_capital=CAPITAL, state_file=None)
    base = rm.calculate_quantity(100.0, 1.0, 1.0, stop_loss=80.0)
    boosted = rm.calculate_quantity(100.0, 1.0, 1.0, stop_loss=80.0, size_multiplier=1.25)
    assert boosted * 20 <= CAPITAL * cfg.MAX_EFFECTIVE_RISK_PCT + 1e-6
    assert rm.calculate_quantity(100.0, 1.0, 1.0, stop_loss=80.0, size_multiplier=0.1) < base
    assert base <= boosted
    assert rm.calculate_quantity(100.0, 1.0, 1.0, stop_loss=98.0, size_multiplier=float("nan")) == 0


def test_intrabar_stop_fills_at_the_stop_or_the_gap_open():
    pos = {"side": "LONG", "stop_loss": 98.0, "trailing_active": False}
    bars = {"opens": [100.0, 97.0], "lows": [97.5, 96.0], "highs": [100.5, 97.5], "closes": [99.0, 96.5]}
    assert backtest._intrabar_stop_fill(pos, bars, 0) == 98.0       # touched intrabar, closed above
    assert backtest._intrabar_stop_fill(pos, bars, 1) == 97.0       # gapped through: fills at the open
    short = {"side": "SHORT", "stop_loss": 101.0, "trailing_active": True, "trailing_stop": 100.4}
    assert backtest._intrabar_stop_fill(short, {"opens": [100.0], "lows": [99.5], "highs": [100.6],
                                                "closes": [100.1]}, 0) == 100.4
    assert backtest._intrabar_stop_fill(None, bars, 0) is None


def test_engine_entry_is_skipped_once_price_passes_target_1():
    sig = make_signal(entry=100.0, stop=98.0, t1=103.0, t2=106.0)
    assert pt.PaperTradingEngine._entry_still_valid(sig, 101.0)
    assert not pt.PaperTradingEngine._entry_still_valid(sig, 103.5)
    assert not pt.PaperTradingEngine._entry_still_valid(sig, 97.9)
    short = make_signal(entry=100.0, stop=102.0, t1=97.0, t2=95.0, side=Side.SHORT)
    assert pt.PaperTradingEngine._entry_still_valid(short, 99.0)
    assert not pt.PaperTradingEngine._entry_still_valid(short, float("nan"))
