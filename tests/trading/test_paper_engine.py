"""Paper engine correctness: market hours, bar handling, data fetch, entry gating,
risk limits inside the engine loop, accounting identities and paper/live isolation.

Nothing here constructs a broker client: the engine is built without __init__
and every broker object is a recording fake.
"""

import math
from datetime import datetime, timezone
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from freezegun import freeze_time

import config as cfg
import paper_trader as pt
from costs import round_trip_charges
from risk_manager import RiskManager
from strategies import Side, Signal, SignalAggregator, StrategyName

pytestmark = [pytest.mark.trading, pytest.mark.unit]

CAPITAL = 100_000


# ── helpers ────────────────────────────────────────────────

def make_signal(symbol="TEST", entry=100.0, stop=98.0, t1=103.0, t2=106.0, side=Side.LONG,
                confidence=0.8, strategy=StrategyName.ORB):
    return Signal(strategy=strategy, side=side, symbol=symbol, entry_price=entry, stop_loss=stop,
                  target_1=t1, target_2=t2, confidence=confidence, reason="test")


def payload(n=80, last=100.0, complete=True, day="2026-10-14"):
    closes = np.linspace(last - 4, last, n)
    return {
        "symbol": "TEST", "market_type": pt.MarketType.NSE,
        "opens": closes.copy(), "highs": closes + 0.5, "lows": closes - 0.5,
        "closes": closes, "volumes": np.full(n, 1e6),
        "timestamps": [f"{day} {9 + (15 + 5 * i) // 60:02d}:{(15 + 5 * i) % 60:02d}" for i in range(n)],
        "candles_per_day": 75, "last_price": float(closes[-1]),
        "last_timestamp": f"{day} 15:10", "last_bar_complete": complete,
    }


class RecordingDhan:
    """Broker double: records every call; never talks to anything.

    Orders fill at once at `fill_price` (or the order's price) unless
    `fill=False`; get_order_list reports their state like Dhan does.
    """

    def __init__(self, fail_sl=False, fill=True, fill_price=None, fail_close=False):
        self.calls = []
        self.fail_sl = fail_sl
        self.fill = fill
        self.fill_price = fill_price
        self.fail_close = fail_close
        self.orders = {}
        self._next = 0

    def _new(self, status, **fields):
        self._next += 1
        oid = str(self._next)
        self.orders[oid] = {"orderId": oid, "orderStatus": status, **fields}
        return {"orderId": oid, "orderStatus": "TRANSIT"}

    def place_order(self, **kw):
        self.calls.append(("place_order", kw))
        if self.fail_close and len([c for c in self.calls if c[0] == "place_order"]) > 1:
            raise RuntimeError("simulated close rejection")
        if not self.fill:
            return self._new("PENDING", filledQty=0)
        price = self.fill_price if self.fill_price is not None else kw.get("price")
        return self._new("TRADED", filledQty=kw["qty"], averageTradedPrice=price)

    def place_sl_order(self, **kw):
        self.calls.append(("place_sl_order", kw))
        if self.fail_sl:
            raise RuntimeError("simulated SL rejection")
        return self._new("PENDING", filledQty=0)

    def cancel_order(self, order_id):
        self.calls.append(("cancel_order", order_id))
        if order_id in self.orders:
            self.orders[order_id]["orderStatus"] = "CANCELLED"
        return {}

    def get_order_list(self):
        return list(self.orders.values())


@pytest.fixture
def quiet_memory(monkeypatch):
    import decision_memory

    monkeypatch.setattr(decision_memory, "record_candidate", lambda *a, **k: None)
    monkeypatch.setattr(decision_memory, "observe_prices", lambda *a, **k: None)


@pytest.fixture
def engine(quiet_memory, monkeypatch):
    monkeypatch.setattr(cfg, "TRIBUNAL_ENABLED", False)
    e = object.__new__(pt.PaperTradingEngine)
    e.rm = RiskManager(initial_capital=CAPITAL, state_file=None)
    e.agg = SignalAggregator()
    e.panic_sentinel = mock.Mock()
    e.panic_sentinel.decision_for_new_entry.return_value = {"allowed": True, "size_multiplier": 1.0,
                                                           "reason": "calm"}
    e._current_data = {"TEST": payload()}
    e._last_signal_bar = {}
    e._disabled_strategies = set()
    e._evolution_policy = {"enabled": False, "paper_only": True, "strategies": {}}
    e._tribunal_log = []
    e._signal_log = []
    e._equity_curve = []
    e.trading_mode = "paper"
    e.symbols = ["TEST"]
    e._dhan = None
    return e


def feed(engine, monkeypatch, signals):
    monkeypatch.setattr(engine.agg, "evaluate_all", lambda *a, **k: list(signals))


# ── market hours (IST 09:15-15:30, weekdays) ───────────────

@pytest.mark.parametrize("ist,open_", [
    ("2026-10-14 09:14:59", False), ("2026-10-14 09:15:00", True), ("2026-10-14 12:00:00", True),
    ("2026-10-14 15:30:00", True), ("2026-10-14 15:31:00", False),
    ("2026-10-17 11:00:00", False),  # Saturday
    ("2026-10-18 11:00:00", False),  # Sunday
])
def test_nse_session_boundaries(ist, open_):
    utc = pd.Timestamp(ist, tz="Asia/Kolkata").tz_convert("UTC").to_pydatetime()
    with freeze_time(utc):
        assert pt.is_market_open_for(pt.MarketType.NSE) is open_
        assert pt.is_market_open() is open_
        assert pt.is_market_open_for(pt.MarketType.CRYPTO) is True


def test_minutes_to_close_counts_down_and_floors_at_zero():
    with freeze_time(pd.Timestamp("2026-10-14 15:00", tz="Asia/Kolkata").tz_convert("UTC").to_pydatetime()):
        assert pt.minutes_to_close() == 30
        assert pt.minutes_to_close_for(pt.MarketType.CRYPTO) == 0
    with freeze_time(pd.Timestamp("2026-10-14 16:00", tz="Asia/Kolkata").tz_convert("UTC").to_pydatetime()):
        assert pt.minutes_to_close() == 0


def test_us_session_judged_in_new_york_across_dst():
    # 2026-11-02 (EST, UTC-5): 14:29 UTC = 09:29 ET closed, 14:30 UTC open.
    with freeze_time("2026-11-02 14:29:00"):
        assert not pt.is_market_open_for(pt.MarketType.US)
    with freeze_time("2026-11-02 14:30:00"):
        assert pt.is_market_open_for(pt.MarketType.US)
    # 2026-10-14 (EDT, UTC-4): 13:30 UTC = 09:30 ET open.
    with freeze_time("2026-10-14 13:30:00"):
        assert pt.is_market_open_for(pt.MarketType.US)
        assert pt.minutes_to_close_for(pt.MarketType.US) == 390


@pytest.mark.parametrize("sym,mt,yf", [
    ("RELIANCE", pt.MarketType.NSE, "RELIANCE.NS"),
    ("BTC-USD", pt.MarketType.CRYPTO, "BTC-USD"),
    ("TCS.BO", pt.MarketType.BSE, "TCS.BO"), ("INFY.NS", pt.MarketType.NSE, "INFY.NS"),
])
def test_symbol_routing(sym, mt, yf):
    assert pt.market_type_for(sym) == mt
    assert pt.yf_symbol(sym) == yf


def test_candles_per_day_and_bar_completion():
    assert pt.candles_per_day_for(pt.MarketType.NSE, "15m") == 25
    assert pt.candles_per_day_for(pt.MarketType.CRYPTO, "1h") == 24
    start = datetime(2026, 10, 14, 9, 15, tzinfo=timezone.utc)
    assert not pt.is_bar_complete(start, "15m", now=start.replace(minute=29))
    assert pt.is_bar_complete(start, "15m", now=start.replace(minute=30))
    assert pt.is_bar_complete(start.replace(tzinfo=None), "15m")  # naive: treated as settled


def test_candle_index_resets_each_session_including_half_days():
    ts = ["2026-10-13 09:15", "2026-10-13 09:30", "2026-10-14 09:15", "2026-10-14 09:30", "2026-10-14 09:45"]
    assert [pt.candle_index_in_session(ts, i, 25) for i in range(5)] == [0, 1, 0, 1, 2]
    assert pt.candle_index_in_session([], 27, 25) == 2


# ── data fetch ─────────────────────────────────────────────

def test_fetch_drops_nan_bars_and_falls_back_to_cache_on_outage(fake_yf):
    f = pt.LiveDataFetcher(["RELIANCE"], "15m")
    fake_yf.mode = "nan"
    good = f.fetch()["RELIANCE"]
    assert np.isfinite(good["closes"]).all()
    assert math.isfinite(good["last_price"])
    fake_yf.mode = "error"
    again = f.fetch()
    assert again["RELIANCE"] is good           # last good payload, not a crash or a hole
    fake_yf.mode = "empty"
    assert pt.LiveDataFetcher(["TCS"], "15m").fetch() == {}
    assert f.fetch([]) == {}


# ── entry gating and risk limits inside the engine ─────────

def test_paper_entry_never_touches_the_broker(engine, monkeypatch):
    engine._dhan = RecordingDhan()
    feed(engine, monkeypatch, [make_signal()])
    engine._process_signals()
    assert "TEST" in engine.rm.state.positions
    assert engine._dhan.calls == []


def test_same_closed_bar_is_evaluated_once(engine, monkeypatch):
    calls = []
    monkeypatch.setattr(engine.agg, "evaluate_all", lambda *a, **k: calls.append(1) or [])
    engine._process_signals()
    engine._process_signals()
    assert len(calls) == 1


@pytest.mark.parametrize("blocker", ["disabled", "panic", "low_conf", "day_stopped", "max_open"])
def test_blocked_signals_open_nothing(engine, monkeypatch, blocker):
    sig = make_signal(confidence=0.4 if blocker == "low_conf" else 0.8)
    if blocker == "disabled":
        engine._disabled_strategies = {sig.strategy.value}
    if blocker == "panic":
        engine.panic_sentinel.decision_for_new_entry.return_value = {"allowed": False, "size_multiplier": 0,
                                                                   "reason": "panic"}
    if blocker == "day_stopped":
        engine.rm._today.stopped = True
    if blocker == "max_open":
        for i in range(int(cfg.MAX_OPEN_TRADES)):
            engine.rm.open_position(make_signal(symbol=f"X{i}"), 1)
    feed(engine, monkeypatch, [sig])
    engine._process_signals()
    assert "TEST" not in engine.rm.state.positions


def test_daily_loss_limit_halts_entries_but_keeps_managing_stops(engine, monkeypatch):
    rm = engine.rm
    rm.new_day("2026-10-14")
    rm.open_position(make_signal(symbol="LOSER", entry=100, stop=90, t1=120, t2=130), 700)
    rm.update_position("LOSER", 90)                  # -7% of capital realised
    assert rm.is_day_stopped()
    rm.open_position(make_signal(symbol="TEST", entry=100, stop=98), 10)
    engine._current_data["TEST"]["last_price"] = 97.5
    feed(engine, monkeypatch, [make_signal(symbol="TEST")])
    engine._process_signals()
    assert "TEST" not in rm.state.positions          # stop still enforced on a stopped day
    engine._current_data["TEST"]["last_timestamp"] = "next"
    engine._current_data["TEST"]["timestamps"][-1] = "2026-10-14 15:20"
    engine._last_signal_bar.clear()
    engine._process_signals()
    assert "TEST" not in rm.state.positions          # and no new entry
    rm.new_day("2026-10-15")
    assert not rm.is_day_stopped()


def test_engine_entry_respects_max_position_pct(engine, monkeypatch):
    feed(engine, monkeypatch, [make_signal(entry=100, stop=99.9, confidence=1.0)])  # tight stop
    engine._process_signals()
    pos = engine.rm.state.positions["TEST"]
    assert pos["quantity"] * pos["entry_price"] <= CAPITAL * cfg.MAX_POSITION_PCT + 1e-6


def test_remove_symbol_refuses_to_orphan_an_open_position(engine):
    engine.rm.open_position(make_signal(), 5)
    engine._current_data = {}
    res = engine.remove_symbol("TEST")
    assert not res["ok"] and "TEST" in engine.symbols and "TEST" in engine.rm.state.positions
    engine._current_data = {"TEST": payload(last=101)}
    assert engine.remove_symbol("test")["ok"]
    assert "TEST" not in engine.rm.state.positions and engine.rm.state.total_trades == 1
    assert engine.add_symbol("TEST")["ok"] and not engine.add_symbol("TEST")["ok"]


def test_status_reports_unrealised_pnl_from_live_price(engine):
    engine.rm.open_position(make_signal(entry=100, stop=95, t1=110, t2=120), 10)
    engine._current_data["TEST"]["last_price"] = 102.0
    engine._last_update = None
    engine._evolution_policy = {}
    engine.timeframe = "15m"
    with mock.patch.object(pt, "any_market_open", return_value=True):
        st = engine.get_status()
    (pos,) = st["positions"]
    assert pos["unrealized_pnl"] == pytest.approx(20.0)
    assert st["trading_mode"] == "paper"
    assert engine.equity == pytest.approx(CAPITAL)
    assert engine.drawdown_pct == 0.0


# ── accounting identities through the risk manager ─────────

@pytest.mark.parametrize("side", [Side.LONG, Side.SHORT])
def test_partial_book_then_close_conserves_money(side):
    rm = RiskManager(initial_capital=CAPITAL, state_file=None)
    if side == Side.LONG:
        sig = make_signal(entry=100, stop=97, t1=103, t2=110, side=side)
        path = [101, 103.5, 104, 100]   # T1 partial, then back to break-even stop
    else:
        sig = make_signal(entry=100, stop=103, t1=97, t2=90, side=side)
        path = [99, 96.5, 96, 100]
    rm.open_position(sig, 100)
    actions = [rm.update_position("TEST", px) for px in path]
    kinds = [a["action"] for a in actions if a]
    assert kinds == ["PARTIAL_BOOK", "CLOSE"]
    (trade,) = rm.state.trade_history
    t1_px = path[1]
    gross = (t1_px - 100) * 50 * (1 if side == Side.LONG else -1)   # rest exits at 100 = entry
    charges = round_trip_charges(100, t1_px, 50, side.value) + round_trip_charges(100, 100, 50, side.value)
    assert trade["pnl"] == pytest.approx(gross - charges, abs=0.01)
    assert rm.state.capital == pytest.approx(CAPITAL + gross - charges)
    assert rm.state.total_charges == pytest.approx(charges)
    assert rm.state.total_trades == 1 and rm.state.total_wins + rm.state.total_losses == 1
    assert trade["quantity"] == 100


def test_equity_equals_initial_plus_realised_over_many_trades():
    rng = np.random.default_rng(3)
    rm = RiskManager(initial_capital=CAPITAL, state_file=None)
    for i in range(40):
        side = Side.LONG if i % 2 else Side.SHORT
        e = 100.0
        sig = make_signal(symbol=f"S{i}", entry=e, side=side,
                          stop=e * (0.98 if side == Side.LONG else 1.02),
                          t1=e * (1.02 if side == Side.LONG else 0.98),
                          t2=e * (1.04 if side == Side.LONG else 0.96))
        rm.open_position(sig, int(rng.integers(1, 200)))
        for px in e * (1 + rng.normal(0, 0.01, 30)):
            if rm.update_position(sig.symbol, float(px)) and sig.symbol not in rm.state.positions:
                break
        rm.force_close_all({sig.symbol: e})
    assert not rm.state.positions
    realised = sum(t["pnl"] for t in rm.state.trade_history)
    assert rm.state.capital == pytest.approx(CAPITAL + realised, abs=0.01 * len(rm.state.trade_history))
    st = rm.get_stats()
    assert st["wins"] + st["losses"] == st["total_trades"] == 40
    assert st["max_drawdown_pct"] >= st["current_drawdown_pct"] >= 0


def test_nan_live_price_never_triggers_or_poisons_an_exit():
    rm = RiskManager(initial_capital=CAPITAL, state_file=None)
    rm.open_position(make_signal(), 10)
    assert rm.update_position("TEST", float("nan")) is None
    assert "TEST" in rm.state.positions and math.isfinite(rm.state.capital)
