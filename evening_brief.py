"""The evening brief: what SJ decided at the close and what the next days bring.

One short message per session, built from what the app already holds: the paper
book's orders and positions, the market filter and the events calendar. The
scheduler sends it to the bell (and Telegram) once the book has processed the
close, and the dashboard shows the same lines at any time of day.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

import config as cfg
import economic_calendar
import market_calendar
import sj_swing
from logger import get_logger

log = get_logger("brief")

DAYS_AHEAD = 7
RESULTS_DAYS = 10               # about as long as SJ keeps a stock
OPEN_MIN, SETTLED_HOUR = 9 * 60 + 15, 16


def rupees(value: float) -> str:
    """₹1,23,456 the way it is written in India, with paise only below ₹1,000."""
    whole, _, paise = f"{abs(value):.{2 if abs(value) < 1000 else 0}f}".partition(".")
    head, tail = whole[:-3], whole[-3:]
    while head:
        head, tail = head[:-2], f"{head[-2:]},{tail}"
    return f"{'−' if value < 0 else ''}₹{tail}{'.' + paise if paise else ''}"


def _gain(value: float) -> str:
    return ("+" if value >= 0 else "") + rupees(value)


def _signed(pct: float) -> str:
    return f"{'+' if pct > 0 else '−' if pct < 0 else ''}{abs(pct):.1f}%"


def _day(iso) -> str:
    day = pd.Timestamp(iso)
    return f"{day:%a} {day.day} {day:%b}"


def next_session(after) -> pd.Timestamp:
    """The first NSE trading day after a date."""
    day = pd.Timestamp(after) + pd.Timedelta(days=1)
    while not market_calendar.is_trading_day("NSE", day.date(), cfg.NSE_EXTRA_HOLIDAYS):
        day += pd.Timedelta(days=1)
    return day


def is_due(book, now) -> bool:
    """True from the moment the book has processed the latest close until the next open."""
    session = book.state["last_close_processed"]
    if not session or pd.Timestamp(session) != sj_swing._last_session(now):
        return False
    today, minute = pd.Timestamp(now.strftime("%Y-%m-%d")), now.hour * 60 + now.minute
    opens = next_session(session)
    return today < opens or (today == opens and minute < OPEN_MIN)


def events_ahead(start, days: int = DAYS_AHEAD) -> list:
    """Exchange holidays, high-importance events and the user's own from `start` on, soonest first."""
    end = start + timedelta(days=days)
    months = {(start.year, start.month), (end.year, end.month)}
    events = [e for year, month in sorted(months) for e in economic_calendar.get_calendar(year, month)]
    return [e for e in events if start.isoformat() <= e["date"] < end.isoformat()
            and (e.get("importance") == "high" or e.get("category") in ("custom", "holiday"))]


def results_ahead(book, wait: bool = True) -> dict:
    """{symbol: date} of the next results of every stock the book holds or is about to buy."""
    symbols = [*book.state["positions"], *(order["symbol"] for order in book.state["pending_entries"])]
    try:
        dates = economic_calendar.earnings_dates([sj_swing.yahoo_ticker(s) for s in symbols], wait)
    except Exception:
        log.warning("Results dates are unavailable for the brief", exc_info=True)
        return {}
    return {s: dates[sj_swing.yahoo_ticker(s)] for s in symbols if sj_swing.yahoo_ticker(s) in dates}


def build(book, history: dict, now=None, entries_allowed: bool = True, results: dict = None) -> dict:
    """The brief as data, plus the title and lines every channel shows.

    phase is "plan" (orders wait for the next open), "open" (today's orders are
    filled, the close is still to come), "late" (the book has not run since an
    earlier session) or "new" (it has never run).
    """
    now = now or sj_swing.now_ist()
    snap = book.snapshot(history)                       # positions at the latest price, decisions on completed closes
    history = sj_swing.completed_only(history, now)
    scan = sj_swing.scan(history, book.params)
    session, opened = snap["last_close_processed"], snap["last_open_processed"]
    due = sj_swing._last_session(now).strftime("%Y-%m-%d")
    phase = "new" if not session else "open" if opened > session else "late" if session < due else "plan"
    orders = book.orders(history) if phase == "plan" else {"buys": [], "sells": [], "no_cash": []}
    leaving = {order["symbol"] for order in orders["sells"]}
    index = history[sj_swing.INDEX]["Close"]
    brief = {
        "phase": phase, "session": session, "due": due,
        "day": opened if phase == "open" else next_session(session or due).strftime("%Y-%m-%d"),
        "orders": orders, "summary": snap["summary"], "entries_allowed": entries_allowed,
        "filled": {"buys": [{"symbol": sym, "qty": pos["qty"], "price": pos["entry_price"]}
                            for sym, pos in snap["positions"].items() if pos["entry_date"] == opened],
                   "sells": [{"symbol": t["symbol"], "qty": t["quantity"], "price": t["exit"], "reason": t["reason"], "pnl": t["pnl"]}
                             for t in snap["trades"] if t["exit_time"] == opened]} if phase == "open" else None,
        "positions": [{"symbol": sym, "pnl": pos["unrealized_pnl"], "last_price": pos["last_price"],
                       "sessions_held": pos.get("sessions_held", 0), "stop": pos.get("stop")}
                      for sym, pos in snap["positions"].items() if sym not in leaving],
        "market": {**scan["market"], "as_of": scan["as_of"],
                   "change_pct": round(float(index.iloc[-1] / index.iloc[-2] - 1) * 100, 2) if len(index) > 1 else None},
        "sell_off": scan["sell_off"], "missing": scan["missing"],
        "events": events_ahead(now.date() + timedelta(days=now.hour >= SETTLED_HOUR)),
    }
    kept = {p["symbol"] for p in brief["positions"]} | {order["symbol"] for order in orders["buys"]}
    last = (now.date() + timedelta(days=RESULTS_DAYS)).isoformat()
    brief["results"] = [{"symbol": sym, "date": day} for sym, day in sorted((results or {}).items(), key=lambda item: item[1])
                        if sym in kept and now.date().isoformat() <= day <= last]
    brief["title"], brief["lines"] = _title(brief), _lines(brief, book.params, now)
    return brief


def _count(verbs, trades) -> str:
    return " and ".join(f"{verb} {len(side)}" for verb, side in zip(verbs, (trades["buys"], trades["sells"])) if side)


def _title(brief: dict) -> str:
    phase, day = brief["phase"], _day(brief["day"])
    if phase == "new":
        return "SJ paper book: not started yet"
    if phase == "late":
        return f"SJ paper book: has not run since {_day(brief['session'])}"
    if phase == "open":
        return f"SJ paper book, {day}: {_count(('bought', 'sold'), brief['filled']) or 'no trades'}"
    return f"SJ paper book, {day}: {_count(('buy', 'sell'), brief['orders']) or 'nothing to buy or sell'}"


def _lines(brief: dict, params, now) -> list:
    lines = []

    def add(kind, text):
        lines.append({"kind": kind, "text": text})
    phase, orders, filled = brief["phase"], brief["orders"], brief["filled"]
    if phase == "new":
        add("note", "It starts from the latest close once the console is running, with no backfilled trades")
    elif phase == "late":
        add("note", "It catches up on the days in between as soon as the console is running")
    elif phase == "open":
        for trade in filled["buys"]:
            add("buy", f"Bought {trade['qty']} {trade['symbol']} at {rupees(trade['price'])}")
        for trade in filled["sells"]:
            add("sell", f"Sold {trade['qty']} {trade['symbol']} at {rupees(trade['price'])}: {_reason(trade)} ({_gain(trade['pnl'])})")
        add("note", "The next orders are decided after today's close" if brief["day"] > brief["due"]
            else f"The close of {_day(brief['day'])} is not in yet, so the next orders are not decided")
    for order in orders["buys"]:
        add("buy", f"Buy {order['qty']} {order['symbol']}, about {rupees(order['amount'])}: "
                   f"it fell {abs(order['dip_pct']):.1f}% in {params.dip_lookback} days")
    for order in orders["sells"]:
        add("sell", f"Sell {order['qty']} {order['symbol']}: {_reason(order)} ({_gain(order['pnl'])} so far)")
    if orders["no_cash"]:
        add("note", f"No cash left for {', '.join(orders['no_cash'])}")
    elif phase == "plan" and not orders["buys"]:
        add("note", "No new buys: " + _why_no_buys(brief))
    if brief["positions"]:
        total = sum(p["pnl"] for p in brief["positions"])
        held = ", ".join(f"{p['symbol']} {_gain(p['pnl'])}" for p in sorted(brief["positions"], key=lambda p: -p["pnl"])[:8])
        add("held", f"Holding {len(brief['positions'])}, {_gain(total)} in all: {held}")
    if brief["results"]:
        add("warning", "Results soon, when a price can jump past any stop: "
                       + ", ".join(f"{r['symbol']} {_day(r['date'])}" for r in brief["results"]))
    lines += [{"kind": "market", "text": text} for text in _market(brief, params)]
    if brief["events"]:
        add("events", "Coming up: " + " · ".join(f"{_day(e['date'])} {e['title']}{' (date estimated)' if e.get('approximate') else ''}"
                                                 for e in brief["events"][:6]))
    for warning in _warnings(brief, now):
        add("warning", warning)
    return lines


def _reason(trade: dict) -> str:
    return sj_swing.EXIT_REASONS.get(trade["reason"], trade["reason"])


def _market(brief: dict, params) -> list:
    market, sell_off = brief["market"], brief["sell_off"]
    trend = f", {abs(market['close'] / market['sma'] - 1) * 100:.1f}% {'above' if market['regime_ok'] else 'below'} its " \
            f"{params.market_sma}-day average" if market["sma"] else ""
    change = f" ({_signed(market['change_pct'])})" if market["change_pct"] is not None else ""
    out = [f"NIFTY closed at {market['close']:,.0f}{change}{trend}. {market['breadth_above_trend_pct']:.0f}% of SJ's stocks are above theirs"]
    if sell_off["active"] and brief["phase"] == "plan":
        out.append(f"Sell-off day: {sell_off['qualifying']} stocks qualify at once, so each buy gets "
                   f"{sell_off['position_pct']:.0f}% of equity")
    return out


def _why_no_buys(brief: dict) -> str:
    sell_off = brief["sell_off"]
    if not brief["market"]["regime_ok"]:
        return "NIFTY is below its long average, where buying dips loses money"
    if not brief["entries_allowed"]:
        return "new entries are paused"
    if sell_off["qualifying"] and sell_off["qualifying"] < sell_off["needed"]:
        return f"{sell_off['qualifying']} of the {sell_off['needed']} stocks it needs qualify"
    if sell_off["qualifying"]:
        return "every slot is taken"
    return "no stock met all of SJ's rules"


def _warnings(brief: dict, now) -> list:
    out = []
    if brief["market"]["as_of"] < brief["due"]:
        out.append(f"Prices stop at the close of {_day(brief['market']['as_of'])}; Yahoo has sent nothing newer")
    if brief["missing"]:
        out.append(f"Yahoo has no closing price for {brief['missing']} stock{'s' if brief['missing'] != 1 else ''}, "
                   "so SJ could not consider them")
    year = market_calendar.holidays_due(now.date())
    if year:
        out.append(f"The NSE holidays of {year} are not in market_calendar.py yet")
    return out


def as_message(brief: dict) -> str:
    return "\n".join(line["text"] for line in brief["lines"])
