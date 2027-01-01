"""The notification bell: what fires, once, in the right currency, and is still there after a restart."""

import json
import threading

import pytest

import alerts
import config as cfg
from risk_manager import RiskManager
from strategies import Side, Signal, StrategyName

pytestmark = [pytest.mark.trading, pytest.mark.unit]


class FakeTelegram:
    def __init__(self):
        self.sent = []

    def is_configured(self):
        return True

    def send(self, message, parse_mode="HTML"):
        self.sent.append(message)


@pytest.fixture
def bell(fresh_db):
    return alerts.AlertManager(telegram=FakeTelegram())


@pytest.fixture
def watcher(bell, tmp_path):
    return alerts.PriceAlertWatcher(bell, filepath=str(tmp_path / "price_alerts.json"))


def signal(symbol="RELIANCE", side=Side.LONG, entry=100.0, stop=98.0):
    return Signal(symbol=symbol, side=side, strategy=list(StrategyName)[0], entry_price=entry, stop_loss=stop,
                  target_1=entry * 1.02, target_2=entry * 1.05, confidence=0.8, reason="test")


# ── the bell ──

def test_alerts_survive_a_restart_and_are_shared_between_workers(bell):
    bell.notify("system", "Hello", "first")
    bell.notify("risk", "Careful", "second")
    other_worker = alerts.AlertManager()
    assert [a["title"] for a in other_worker.get_alerts()] == ["Careful", "Hello"]
    assert other_worker.get_unread_count() == 2
    other_worker.mark_read(other_worker.get_alerts()[0]["id"])
    assert [a["title"] for a in bell.get_alerts(unread_only=True)] == ["Hello"]
    bell.mark_all_read()
    assert other_worker.get_unread_count() == 0


def test_only_the_newest_alerts_are_kept(bell, monkeypatch):
    monkeypatch.setattr(alerts, "KEEP_ALERTS", 5)
    for i in range(12):
        bell.notify("system", f"n{i}", "x")
    assert [a["title"] for a in bell.get_alerts()] == ["n11", "n10", "n9", "n8", "n7"]


def test_the_list_limit_is_bounded(bell):
    for i in range(3):
        bell.notify("system", f"n{i}", "x")
    assert len(bell.get_alerts(limit=-5)) == 1 and len(bell.get_alerts(limit=10**9)) == 3


def test_telegram_text_is_escaped(bell):
    bell.notify("system", "M&M <b>", "price < 100 & falling")
    assert bell.telegram.sent == ["<b>M&amp;M &lt;b&gt;</b>\nprice &lt; 100 &amp; falling"]


def test_a_broken_database_never_reaches_the_caller(bell, monkeypatch):
    import database

    def broken():
        raise OSError("disk full")
    monkeypatch.setattr(database, "get_connection", broken)
    assert bell.notify("risk", "Still sent", "to telegram")["title"] == "Still sent"
    assert len(bell.telegram.sent) == 1


@pytest.mark.parametrize("symbol,price,shown", [("RELIANCE", 1250.5, "₹1,250.50"), ("ETH-USD", 1554.0, "$1,554.00"),
                                                ("ADA-USD", 0.26123, "$0.26123"), ("AAPL", 210.0, "$210.00"),
                                                ("^NSEI", 25280.0, "25,280.00")])
def test_prices_carry_their_own_currency(symbol, price, shown):
    assert alerts.money(symbol, price) == shown


# ── what the engines report ──

def test_every_trade_step_reaches_the_bell(bell):
    rm = RiskManager(initial_capital=100_000, state_file=None)
    rm.on_event = bell.trade_event
    rm.new_day("2026-12-24")
    rm.open_position(signal(), 100)
    rm.update_position("RELIANCE", 102.5)          # target 1: half is booked
    rm.update_position("RELIANCE", 99.0)           # the rest stops out at break-even
    titles = [a["title"] for a in reversed(bell.get_alerts())]
    assert titles[0] == "LONG RELIANCE opened"
    assert titles[1] == "RELIANCE: part booked at target 1"
    assert titles[2].startswith("RELIANCE closed, P&L ")
    assert [a["type"] for a in reversed(bell.get_alerts())] == ["trade_open", "trade_close", "trade_close"]


def test_the_daily_loss_limit_is_reported_once(bell):
    rm = RiskManager(initial_capital=100_000, state_file=None)
    rm.on_event = bell.trade_event
    rm.new_day("2026-12-24")
    size = int(100_000 * cfg.MAX_DAILY_LOSS_PCT * 1.5 / 10)
    for symbol in ("SBIN", "INFY"):
        rm.open_position(signal(symbol), size)
        rm.update_position(symbol, 90.0)
    risk = [a for a in bell.get_alerts() if a["type"] == "risk"]
    assert len(risk) == 1 and risk[0]["title"] == "Daily loss limit reached"
    newest_first = [a["title"] for a in bell.get_alerts()]
    assert newest_first.index("Daily loss limit reached") < [i for i, t in enumerate(newest_first) if "SBIN closed" in t][0]


def test_a_failing_bell_never_stops_a_trade():
    rm = RiskManager(initial_capital=100_000, state_file=None)

    def broken(event, details):
        raise RuntimeError("no bell")
    rm.on_event = broken
    rm.open_position(signal(), 10)
    assert rm.update_position("RELIANCE", 97.0)["action"] == "CLOSE"


# ── price alerts ──

def always_open(symbol):
    return True


def quotes_at(**prices):
    calls = []

    def quotes(symbols):
        calls.append(list(symbols))
        return [{"symbol": s, "price": prices[s.replace("-", "_")]} if s.replace("-", "_") in prices else
                {"symbol": s, "error": "No data"} for s in symbols]
    quotes.calls = calls
    return quotes


def test_a_price_alert_fires_once_when_the_price_gets_there(bell, watcher):
    watcher.add_alert("RELIANCE", 1250, "above")
    watcher.add_alert("RELIANCE", 1100, "below")
    assert watcher.check(quotes_at(RELIANCE=1240.0), always_open) == []
    fired = watcher.check(quotes_at(RELIANCE=1252.4), always_open)
    assert [(a["target_price"], a["condition"]) for a in fired] == [(1250.0, "above")]
    assert watcher.check(quotes_at(RELIANCE=1260.0), always_open) == []
    alert, = bell.get_alerts()
    assert alert["type"] == "price_alert" and alert["title"] == "RELIANCE is above ₹1,250.00"
    assert "₹1,252.40" in alert["message"]
    assert [a["target_price"] for a in watcher.get_active_alerts()] == [1100.0]


def test_touching_the_target_exactly_counts(bell, watcher):
    watcher.add_alert("SBIN", 800, "below")
    watcher.add_alert("SBIN", 800, "above")
    assert len(watcher.check(quotes_at(SBIN=800.0), always_open)) == 2


def test_a_symbol_without_a_price_waits(watcher):
    watcher.add_alert("SBIN", 800, "above")
    watcher.add_alert("INFY", 1500, "above")
    assert [a["symbol"] for a in watcher.check(quotes_at(INFY=1501.0), always_open)] == ["INFY"]
    assert [a["symbol"] for a in watcher.get_active_alerts()] == ["SBIN"]


def test_closed_markets_are_not_polled_except_for_late_prints(watcher, monkeypatch):
    clock = [1_000_000.0]
    monkeypatch.setattr(alerts.time, "time", lambda: clock[0])
    watcher.add_alert("SBIN", 800, "above")
    quotes = quotes_at(SBIN=700.0)
    watcher.check(quotes, lambda s: False)
    assert quotes.calls == []                      # never seen open: nothing to look at
    watcher.check(quotes, always_open)
    clock[0] += 10 * 60
    watcher.check(quotes, lambda s: False)         # Yahoo runs late: the last minutes are still arriving
    assert len(quotes.calls) == 2
    clock[0] += 60 * 60
    watcher.check(quotes, lambda s: False)
    assert len(quotes.calls) == 2


def test_the_same_alert_is_not_stored_twice_and_can_be_removed(watcher):
    watcher.add_alert("sbin", 800, "above")
    watcher.add_alert("SBIN", 800.0, "ABOVE")
    assert len(watcher.get_active_alerts()) == 1
    watcher.remove_alert("SBIN", 800)
    assert watcher.get_active_alerts() == []


def test_two_workers_adding_at_once_lose_nothing(bell, watcher, tmp_path):
    other = alerts.PriceAlertWatcher(bell, filepath=watcher.filepath)
    threads = [threading.Thread(target=(watcher if i % 2 else other).add_alert, args=(f"S{i}", 100 + i)) for i in range(24)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert {a["symbol"] for a in watcher.get_active_alerts()} == {f"S{i}" for i in range(24)}


def test_an_alert_file_from_before_still_works(bell, watcher):
    with open(watcher.filepath, "w") as f:
        json.dump([{"symbol": "ETH-USD", "target_price": 1600.0, "condition": "above", "created": "2026-11-01T10:00:00"}], f)
    assert len(watcher.check(quotes_at(ETH_USD=1601.0), always_open)) == 1
    assert "$1,601.00" in bell.get_alerts()[0]["message"]


def test_an_unreadable_file_is_not_a_crash(watcher):
    with open(watcher.filepath, "w") as f:
        f.write("{not json")
    assert watcher.get_active_alerts() == []
    assert watcher.check(quotes_at(), always_open) == []


def test_one_process_watches_and_another_takes_over(bell, tmp_path, monkeypatch):
    import fcntl
    monkeypatch.setattr(alerts, "CHECK_EVERY_SEC", 0.02)
    path = str(tmp_path / "price_alerts.json")
    watcher = alerts.PriceAlertWatcher(bell, filepath=path)
    watcher.add_alert("SBIN", 800, "above")
    checked = threading.Event()

    def quotes(symbols):
        checked.set()
        return []
    with open(path + ".watching", "a") as held:                     # another worker is on duty
        fcntl.flock(held, fcntl.LOCK_EX)
        watcher.start(quotes, always_open)
        assert not checked.wait(0.15)
    assert checked.wait(2), "nobody took over after the watching process went away"
    watcher.remove_alert("SBIN", 800)                               # leaves the thread with nothing to do


# ── routes ──

@pytest.mark.parametrize("symbol,market", [("RELIANCE", "NSE"), ("TATAMOTORS.BO", "BSE"), ("AAPL", "US"),
                                           ("NFLX", "US"), ("BTC-USD", "CRYPTO"), ("^NSEBANK", "NSE"), ("^GSPC", "US")])
def test_each_symbol_is_watched_in_its_own_market_hours(app, monkeypatch, symbol, market):
    import dashboard
    import paper_trader
    asked = []
    monkeypatch.setattr(paper_trader, "is_market_open_for", lambda mt: asked.append(mt.value) or True)
    assert dashboard._prices_move_now(symbol) is True
    assert asked == [market]


def test_the_engine_reports_to_the_bell(app, monkeypatch):
    import types

    import dashboard
    engine = types.SimpleNamespace(rm=RiskManager(initial_capital=1000, state_file=None))
    monkeypatch.setattr(dashboard, "engine", None)
    dashboard.init_engine(engine)
    assert engine.rm.on_event == dashboard.alert_mgr.trade_event
