"""The evening brief announces what the paper book will really do, once, and in time for the next open."""

import json
from dataclasses import replace
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from test_sj_engine import rough_history

import economic_calendar
import evening_brief
import scheduler
import sj_swing

pytestmark = [pytest.mark.trading, pytest.mark.unit]

IST = sj_swing._IST
RULES = replace(sj_swing.SwingParams(), trend_sma=50, market_sma=50, dip_threshold=-0.05, slots=5, panic_breadth=3,
                panic_slots=3, max_hold_days=4)


def at(day, hour=18, minute=0):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=IST)


def upto(history, day):
    return {s: f[f.index <= day] for s, f in history.items() if len(f[f.index <= day])}


def new_book(tmp_path, name="book.json", params=RULES, **state):
    book = sj_swing.SwingBook(path=str(tmp_path / name), params=params, capital=100_000)
    if "last_close_processed" in state:
        state.setdefault("last_open_processed", state["last_close_processed"])
    book.state.update(state)
    return book


def bars(closes, opens=None, start="2026-06-01"):
    """One stock's daily bars; None is a day without one."""
    days = pd.bdate_range(start=start, periods=len(closes))
    close = np.array([np.nan if c is None else c for c in closes], dtype=float)
    opened = close.copy() if opens is None else np.array([np.nan if o is None else o for o in opens], dtype=float)
    frame = pd.DataFrame({"Open": opened, "High": np.fmax(close, opened) * 1.001, "Low": np.fmin(close, opened) * 0.999,
                          "Close": close, "Volume": 1e6}, index=days)
    return frame.dropna()


# ── what is announced is what is done ──

@pytest.mark.parametrize("seed", range(4))
def test_the_announced_orders_are_the_ones_filled(tmp_path, seed):
    """With the next open at the last close, every announced share count must come out of the fill."""
    history = rough_history(seed, stocks=14)
    index = history[sj_swing.INDEX].index
    for symbol, frame in history.items():
        frame = frame[~frame.index.duplicated(keep="last")].dropna()
        frame = frame[frame.index.isin(index)].copy()
        frame["Open"] = frame["Close"].shift(1).fillna(frame["Open"])
        frame["Low"] = frame[["Low", "Open"]].min(axis=1)
        history[symbol] = frame
    book, compared, short_of_cash, held_back = new_book(tmp_path), 0, 0, 0
    days = index[80:]
    announced = None
    for day in days:
        events = book.step(upto(history, day), now=at(day))
        if announced:
            traded = {s for s, f in history.items() if day in f.index}
            if {o["symbol"] for o in announced["buys"] + announced["sells"]} <= traded:
                bought = [(e.symbol, int(e.split()[1])) for e in events if e.kind == "buy"]
                sold = [e.symbol for e in events if e.kind == "sell" and "STOP" not in e]
                assert bought == [(o["symbol"], o["qty"]) for o in announced["buys"]], day
                assert sold == [o["symbol"] for o in announced["sells"]], day
                compared += len(bought) + len(sold)
                short_of_cash += bool(announced["no_cash"])
        decided = book.state["last_close_processed"] == day.strftime("%Y-%m-%d")       # else it waits for a missing bar
        announced = book.orders(upto(history, day)) if decided else None
        held_back += not decided
    assert compared > 30 and held_back > 0, "too few orders to prove anything"
    assert seed != 0 or short_of_cash > 0


# ── an order waits for its price ──

@pytest.fixture
def quiet_index():
    return bars([100 + i * 0.1 for i in range(80)])


def holding(tmp_path, day, exits, entries=()):
    day = day.strftime("%Y-%m-%d")
    return new_book(tmp_path, last_close_processed=day, last_open_processed=day, cash=500.0, pending_exits=exits,
                    pending_entries=[{"symbol": s, "signal_date": day, "size_slots": 5, "dip_pct": -6.0, "depth_atr": -2.0} for s in entries],
                    positions={"AAA": {"qty": 100, "entry_price": 50.0, "entry_date": "2026-06-01", "stop": None, "buy_charges": 5.0,
                                       "sessions_held": 2, "dip_pct": -6.0, "depth_atr": -2.0}})


def test_a_sale_waits_for_the_first_open_after_a_gap(tmp_path, quiet_index):
    """It used to be forgotten, and the stock kept until a new signal some days later."""
    closes = [50.0] * 80
    history = {sj_swing.INDEX: quiet_index, "AAA": bars([None if i == 71 else c for i, c in enumerate(closes)], opens=[49.0 if i == 72 else 50.0 for i in range(80)])}
    days = quiet_index.index
    book = holding(tmp_path, days[70], {"AAA": "BOUNCE"})
    assert book.step(upto(history, days[71]), now=at(days[71])) == [] and book.state["pending_exits"] == {"AAA": "BOUNCE"}
    sale, = book.step(upto(history, days[72]), now=at(days[72], 11))
    assert sale.kind == "sell" and sale.symbol == "AAA" and book.state["trades"][0]["exit"] == 49.0
    assert book.state["pending_exits"] == {} and book.state["positions"] == {}


def test_a_late_bar_fills_the_same_day(tmp_path, quiet_index):
    """At 09:20 only the index has a bar; the sale and the purchase it pays for follow when theirs arrive."""
    days = quiet_index.index
    history = {sj_swing.INDEX: quiet_index, "AAA": bars([50.0] * 80), "BBB": bars([20.0] * 80), "CCC": bars([10.0] * 80)}
    book = holding(tmp_path, days[70], {"AAA": "BOUNCE"}, entries=("BBB", "CCC"))
    early = {s: f if s == sj_swing.INDEX else f.iloc[:-1] for s, f in upto(history, days[71]).items()}
    assert book.step(early, now=at(days[71], 9, 20)) == []
    half = {s: f.iloc[:-1] if s in ("AAA", "CCC") else f for s, f in upto(history, days[71]).items()}
    assert book.step(half, now=at(days[71], 9, 25)) == []                  # BBB has a price, but no cash until AAA is sold
    done = book.step(upto(history, days[71]), now=at(days[71], 9, 30))
    assert [(e.kind, e.symbol) for e in done] == [("sell", "AAA"), ("buy", "BBB"), ("buy", "CCC")]
    assert book.step(upto(history, days[71]), now=at(days[71], 9, 35)) == [] and len(book.state["trades"]) == 1


def test_a_purchase_without_a_price_lapses_at_the_close(tmp_path, quiet_index):
    days = quiet_index.index
    history = {sj_swing.INDEX: quiet_index, "AAA": bars([50.0] * 80), "BBB": bars([None if i == 71 else 20.0 for i in range(80)])}
    book = holding(tmp_path, days[70], {}, entries=("BBB",))
    book.state["cash"] = 50_000.0
    book.step(upto(history, days[71]), now=at(days[71], 11))
    assert [o["symbol"] for o in book.state["pending_entries"]] == ["BBB"]
    book.step(upto(history, days[72]), now=at(days[72]))
    assert "BBB" not in book.state["positions"] and book.state["pending_entries"] == []


def test_a_stop_does_not_free_cash_for_a_missed_purchase(tmp_path, quiet_index):
    """An order the cash did not cover at the open is over; it must not be filled hours later at that open."""
    days = quiet_index.index
    fall = bars([50.0] * 71 + [40.0] * 9, opens=[50.0] * 72 + [40.0] * 8)
    history = {sj_swing.INDEX: quiet_index, "AAA": fall, "BBB": bars([20.0] * 80)}
    book = holding(tmp_path, days[70], {}, entries=("BBB",))
    book.state["positions"]["AAA"]["stop"] = 45.0
    assert [e.kind for e in book.step(upto(history, days[71]), now=at(days[71], 11))] == ["sell"]
    assert book.step(upto(history, days[71]), now=at(days[71], 11, 5)) == [] and book.state["positions"] == {}


def test_events_still_read_like_the_old_log_lines(tmp_path):
    event = sj_swing.BookEvent("BUY 5 AAA @ 10.00 (dip -6%)", "buy", "AAA", "5 at ₹10.00")
    assert event == "BUY 5 AAA @ 10.00 (dip -6%)" and event.startswith("BUY") and json.dumps([event])
    assert sj_swing.BookEvent("Signals for next open: AAA").kind == "note"


# ── when it is sent ──

@pytest.mark.parametrize("now,due", [
    (datetime(2026, 12, 24, 15, 59), False),          # the close is not settled: Wednesday is still the last session
    (datetime(2026, 12, 24, 16, 0), True),
    (datetime(2026, 12, 25, 12, 0), True),            # Christmas, a holiday
    (datetime(2026, 12, 27, 23, 0), True),
    (datetime(2026, 12, 28, 9, 14), True),
    (datetime(2026, 12, 28, 9, 15), False),           # Monday's open: too late to be told about it
    (datetime(2026, 12, 29, 8, 0), False),
])
def test_it_is_due_from_the_close_to_the_next_open(tmp_path, now, due):
    book = new_book(tmp_path, last_close_processed="2026-12-24")
    assert evening_brief.is_due(book, now.replace(tzinfo=IST)) is due


def test_it_is_not_due_before_the_book_has_decided(tmp_path):
    evening = datetime(2026, 12, 24, 18, 0, tzinfo=IST)
    assert not evening_brief.is_due(new_book(tmp_path, last_close_processed="2026-12-23"), evening)
    assert not evening_brief.is_due(new_book(tmp_path, "b.json", last_close_processed=None), evening)


# ── what it says ──

def flat_market(end="2026-12-24", trend=0.0004, stocks=("AAA", "M&M"), n=260):
    days = pd.bdate_range(end=end, periods=n)
    out = {}
    for symbol in (sj_swing.INDEX, *stocks):
        close = 100 * np.cumprod(np.full(n, 1 + trend))
        out[symbol] = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1e6}, index=days)
    return out


def brief_of(book, history, now=datetime(2026, 12, 24, 18, 0, tzinfo=IST), **kw):
    brief = evening_brief.build(book, history, now, **kw)
    return brief, evening_brief.as_message(brief)


def test_a_quiet_day(tmp_path):
    book = new_book(tmp_path, params=sj_swing.SwingParams(), last_close_processed="2026-12-24")
    brief, text = brief_of(book, flat_market())
    assert brief["title"] == "SJ paper book, Mon 28 Dec: nothing to buy or sell"
    assert "No new buys: no stock met all of SJ's rules" in text
    assert "NSE Closed: Christmas" in text and "NSE Monthly Expiry" in text
    assert "NSE Weekly Expiry" not in text                              # only what matters makes the list


def test_orders_and_positions(tmp_path):
    history = flat_market(trend=0.0)
    book = new_book(tmp_path, params=sj_swing.SwingParams(), cash=80_000.0, last_close_processed="2026-12-24",
                    positions={"AAA": {"qty": 100, "entry_price": 90.0, "entry_date": "2026-12-21", "stop": 80.0,
                                       "buy_charges": 10.0, "sessions_held": 3},
                               "M&M": {"qty": 100, "entry_price": 110.0, "entry_date": "2026-12-22", "stop": None,
                                       "buy_charges": 10.0, "sessions_held": 2}},
                    pending_exits={"AAA": "BOUNCE"},
                    pending_entries=[{"symbol": "AAA", "signal_date": "2026-12-24", "size_slots": 15, "dip_pct": -7.25, "depth_atr": -3}])
    brief, text = brief_of(book, history)
    assert brief["title"] == "SJ paper book, Mon 28 Dec: buy 1 and sell 1"
    assert "Buy 66 AAA, about ₹6,600: it fell 7.2% in" in text
    assert "Sell 100 AAA: it bounced above its short average (+₹1,000 so far)" in text
    assert "Holding 1, −₹1,000 in all: M&M −₹1,000" in text             # the one being sold is not listed as held


def test_results_that_can_gap_a_position_are_named(tmp_path):
    holding = {s: {"qty": 5, "entry_price": 90.0, "entry_date": "2026-12-22", "stop": None, "buy_charges": 0.0,
                   "sessions_held": 2} for s in ("AAA", "M&M", "OUT")}
    book = new_book(tmp_path, params=sj_swing.SwingParams(), last_close_processed="2026-12-24", positions=holding,
                    pending_entries=[{"symbol": "NEW", "signal_date": "2026-12-24", "size_slots": 15, "dip_pct": -7.25, "depth_atr": -3}],
                    pending_exits={"OUT": "BOUNCE"})
    history = flat_market(stocks=("AAA", "M&M", "OUT", "NEW", "OTHER"))
    results = {"M&M": "2027-01-03", "AAA": "2027-01-04", "NEW": "2026-12-29", "OUT": "2026-12-28", "OTHER": "2026-12-28"}
    brief, text = brief_of(book, history, results=results)
    assert brief["results"] == [{"symbol": "NEW", "date": "2026-12-29"}, {"symbol": "M&M", "date": "2027-01-03"}]
    assert "Results soon, when a price can jump past any stop: NEW Tue 29 Dec, M&M Sun 3 Jan" in text
    assert "Results soon" not in brief_of(book, history, results={"OUT": "2026-12-28"})[1]


def test_results_are_looked_up_for_the_books_own_stocks(tmp_path, monkeypatch):
    book = new_book(tmp_path, positions={"M&M": {}}, pending_entries=[{"symbol": "TCS"}])
    asked = []

    def dates(tickers, wait):
        asked.append((tickers, wait))
        return {"M&M.NS": "2027-01-03"}
    monkeypatch.setattr(economic_calendar, "earnings_dates", dates)
    assert evening_brief.results_ahead(book, wait=False) == {"M&M": "2027-01-03"}
    assert asked == [(["M&M.NS", "TCS.NS"], False)]
    monkeypatch.setattr(economic_calendar, "earnings_dates", lambda *a: 1 / 0)
    assert evening_brief.results_ahead(book) == {}                  # the brief still goes out


def test_why_there_are_no_buys(tmp_path):
    book = new_book(tmp_path, params=sj_swing.SwingParams(), last_close_processed="2026-12-24")
    assert "NIFTY is below its long average" in brief_of(book, flat_market(trend=-0.0004))[1]
    assert "new entries are paused" in brief_of(book, flat_market(), entries_allowed=False)[1]


def test_problems_are_said_out_loud(tmp_path):
    history = flat_market(stocks=("AAA", "BBB", "CCC"))
    history["CCC"] = history["CCC"].iloc[:-1]
    book = new_book(tmp_path, params=sj_swing.SwingParams(), last_close_processed="2026-12-24", last_open_processed="2026-12-24")
    assert "Yahoo has no closing price for 1 stock, so" in brief_of(book, history)[1]
    stale = brief_of(book, {s: f.iloc[:-2] for s, f in history.items()})[1]
    assert "Prices stop at the close of Tue 22 Dec; Yahoo has sent nothing newer" in stale
    late = flat_market(end="2028-12-22")
    text = brief_of(new_book(tmp_path, "b.json", params=sj_swing.SwingParams(), last_close_processed="2028-12-22",
                             last_open_processed="2028-12-22"), late, datetime(2028, 12, 22, 18, 0, tzinfo=IST))[1]
    assert "The NSE holidays of 2028 are not in market_calendar.py yet" in text


def test_while_the_market_is_open_it_tells_what_was_done(tmp_path):
    """After the open the orders are history; the dashboard must not say there was nothing to do."""
    book = new_book(tmp_path, params=sj_swing.SwingParams(), last_close_processed="2026-12-23", last_open_processed="2026-12-24",
                    positions={"AAA": {"qty": 10, "entry_price": 101.5, "entry_date": "2026-12-24", "stop": None,
                                       "buy_charges": 1.0, "sessions_held": 0}},
                    trades=[{"symbol": "OLD", "quantity": 1, "exit": 5.0, "exit_time": "2026-12-23", "reason": "TIME", "pnl": 1.0},
                            {"symbol": "M&M", "quantity": 4, "exit": 1520.0, "exit_time": "2026-12-24", "reason": "STOP", "pnl": -310.5}])
    now = datetime(2026, 12, 24, 11, 0, tzinfo=IST)
    live = flat_market()
    live["AAA"].iloc[-1, live["AAA"].columns.get_loc("Close")] = 104.0      # the price right now
    brief, text = brief_of(book, live, now)
    assert "Holding 1, +₹25.00 in all" in text and brief["market"]["as_of"] == "2026-12-23"
    assert brief["title"] == "SJ paper book, Thu 24 Dec: bought 1 and sold 1"
    assert "Bought 10 AAA at ₹101.50" in text and "Sold 4 M&M at ₹1,520: the stop was hit (−₹310.50)" in text
    assert "The next orders are decided after today's close" in text and "OLD" not in text and "No new buys" not in text
    evening = brief_of(book, flat_market(end="2026-12-23"))[1]              # 18:00, and Yahoo still has no close
    assert "The close of Thu 24 Dec is not in yet, so the next orders are not decided" in evening


def test_a_book_that_never_ran_or_stopped_running(tmp_path):
    brief, text = brief_of(new_book(tmp_path, params=sj_swing.SwingParams()), flat_market())
    assert brief["title"] == "SJ paper book: not started yet" and "once the console is running" in text and "No new buys" not in text
    stopped = new_book(tmp_path, "b.json", params=sj_swing.SwingParams(), last_close_processed="2026-12-18",
                       last_open_processed="2026-12-18", pending_exits={"AAA": "BOUNCE"})
    brief, text = brief_of(stopped, flat_market())
    assert brief["title"] == "SJ paper book: has not run since Fri 18 Dec" and "Sell" not in text


@pytest.mark.parametrize("value,shown", [(0, "₹0.00"), (999.5, "₹999.50"), (1000, "₹1,000"), (123456, "₹1,23,456"),
                                         (-208, "−₹208.00"), (12345678, "₹1,23,45,678"), (99999.6, "₹1,00,000")])
def test_rupees_are_grouped_the_indian_way(value, shown):
    assert evening_brief.rupees(value) == shown


def test_the_week_ahead_never_asks_the_network(monkeypatch):
    monkeypatch.setattr(economic_calendar, "earnings_dates", lambda symbols, wait=True: pytest.fail("asked Yahoo"))
    ahead = evening_brief.events_ahead(date(2026, 12, 29))
    assert [e["date"] for e in ahead] == sorted(e["date"] for e in ahead)
    assert all("2026-12-29" <= e["date"] < "2027-01-05" for e in ahead)
    assert ahead[0]["date"] == "2026-12-29"                              # that day's own events count
    assert any(e["category"] == "holiday" and "New Year" in e["title"] for e in ahead)       # reaches into January


# ── the scheduler ──

@pytest.fixture
def tick(tmp_path, monkeypatch):
    """Run the paper-book job on a given market and collect what it sends."""
    import types
    book, sent, state = new_book(tmp_path), [], {}
    monkeypatch.setattr(sj_swing, "get_book", lambda: book)
    monkeypatch.setattr(scheduler, "_STATE_FILE", str(tmp_path / "scheduler_state.json"))
    engine = types.SimpleNamespace(trading_mode="paper", _disabled_strategies=set())

    def run(history, now):
        monkeypatch.setattr(sj_swing, "load_history", lambda **kw: history)
        monkeypatch.setattr(sj_swing, "now_ist", lambda: now)
        return scheduler._sj_swing_tick(engine, lambda *alert: sent.append(alert), state)
    run.book, run.sent, run.state = book, sent, state
    return run


def test_the_brief_goes_out_once_per_session(tick):
    history = flat_market()
    evening = datetime(2026, 12, 24, 18, 0, tzinfo=IST)
    for minutes in (0, 5, 10):
        tick(history, evening.replace(minute=minutes))
    assert [kind for kind, _, _ in tick.sent] == ["brief"]
    assert json.load(open(scheduler._STATE_FILE))["last_brief"] == "2026-12-24"        # a restart does not repeat it
    monday = flat_market(end="2026-12-28")
    tick({s: f for s, f in monday.items()}, datetime(2026, 12, 28, 11, 0, tzinfo=IST))
    assert len(tick.sent) == 1                                                          # nothing while the market is open
    tick(monday, datetime(2026, 12, 28, 16, 5, tzinfo=IST))
    assert [title.split(":")[0] for _, title, _ in tick.sent] == ["SJ paper book, Mon 28 Dec", "SJ paper book, Tue 29 Dec"]


def test_the_brief_can_be_switched_off(tick, monkeypatch):
    import config as cfg
    monkeypatch.setattr(cfg, "SJ_SWING_EVENING_BRIEF", False)
    tick(flat_market(), datetime(2026, 12, 24, 18, 0, tzinfo=IST))
    assert tick.sent == []


def test_paper_trades_ring_the_bell(tick):
    history = rough_history(1)
    kinds = set()
    for day in history[sj_swing.INDEX].index[80:200]:
        if tick(upto(history, day), at(day)) is None:
            pytest.fail("the job failed")
    for kind, title, message in tick.sent:
        kinds.add(kind)
        if kind == "trade_open":
            assert title.startswith("SJ bought S") and "₹" in message and "% fall" in message
        elif kind == "trade_close":
            assert title.startswith("SJ sold S") and "P&L " in message
    assert {"brief", "trade_open", "trade_close"} <= kinds


def test_a_long_absence_is_summed_up_in_one_alert():
    sent = []
    events = [sj_swing.BookEvent(f"BUY 1 S{i} @ 1", "buy", f"S{i}", "x") for i in range(9)]
    scheduler._report_fills([*events, sj_swing.BookEvent("Signals for next open: S1")], lambda *a: sent.append(a))
    assert len(sent) == 1 and sent[0][1] == "SJ paper book caught up with 9 trades" and "bought S8" in sent[0][2]


# ── the page's copy ──

def test_the_brief_endpoint(admin_client, monkeypatch, tmp_path):
    import config as cfg
    book = new_book(tmp_path, last_close_processed="2026-12-24")
    monkeypatch.setattr(sj_swing, "get_book", lambda: book)
    monkeypatch.setattr(sj_swing, "load_history", lambda *a, **k: flat_market())
    monkeypatch.setattr(sj_swing, "now_ist", lambda: datetime(2026, 12, 25, 18, 0, tzinfo=IST))   # a holiday: the plan is for Monday
    data = admin_client.get("/api/sj/brief").get_json()
    assert data["title"].startswith("SJ paper book, Mon 28 Dec") and data["lines"][0]["kind"] == "note"
    assert admin_client.get("/api/sj/book").get_json()["orders"] == {"buys": [], "sells": [], "no_cash": []}

    def down(*args, **kwargs):
        raise ConnectionError("Yahoo is down")
    monkeypatch.setattr(sj_swing, "load_history", down)
    assert admin_client.get("/api/sj/brief").status_code == 503
    monkeypatch.setattr(cfg, "SJ_SWING_PAPER_ENABLED", False)
    assert admin_client.get("/api/sj/brief").status_code == 404


def test_the_brief_needs_a_login(client):
    assert client.get("/api/sj/brief").status_code == 401
