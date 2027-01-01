"""
Jakhade Trading Console — Economic Calendar
Provides important market events, earnings, and economic data dates.
Uses static + dynamic data sources.
"""
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import config as cfg
import json_store
import market_calendar
from logger import get_logger
from market_data import resolve_ticker
from paths import data_path

log = get_logger("calendar")

# ── File paths ──
_CUSTOM_EVENTS_FILE = data_path("custom_events.json")
_EARNINGS_CACHE_FILE = data_path(".earnings_cache.json")
_EARNINGS_CACHE_TTL = 86400  # 24 hours
_EARNINGS_RETRY = 900        # a lookup that failed is tried again after 15 minutes
_earnings_lock = threading.Lock()


# ═══════════════════════════════════════════════════════════
# 1. SCHEDULED EVENTS
# ═══════════════════════════════════════════════════════════

# Meeting months, for years whose schedule is not published yet.
_RBI_MONTHS = {2, 4, 6, 8, 10, 12}
_FOMC_MONTHS = {1, 3, 4, 6, 7, 9, 10, 12}
_GDP_QUARTERS = {2: "Q3 (Oct-Dec)", 5: "Q4 (Jan-Mar)", 8: "Q1 (Apr-Jun)", 11: "Q2 (Jul-Sep)"}


def _weekday(day: date) -> date:
    """The nearest weekday: a Saturday falls back to Friday, a Sunday forward to Monday."""
    return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))


def _rbi_dates(year, month):
    """Decision days from the RBI's archive and schedule, or None once they run out."""
    from event_stress import event_dates
    known = [d for d, _, _ in event_dates("rbi_policy")]
    prefix = f"{year}-{month:02d}"
    return [d for d in known if d.startswith(prefix)] if known[0][:7] <= prefix <= known[-1][:7] else None


def get_recurring_events(year, month):
    """Scheduled market events of one month.

    Dates come from the institution's own schedule where it is published (see
    market_calendar.py). Past the end of a schedule they follow a rule of
    thumb and carry `approximate: True`, which the page marks with "≈".
    """
    events = []

    def add(kind, day, title, category, importance, description, approximate=False):
        day = day if isinstance(day, str) else day.isoformat()
        event = {"id": f"{kind}-{day}", "date": day, "title": title, "category": category,
                 "importance": importance, "description": description}
        if approximate:
            event["approximate"] = True
        events.append(event)

    def add_scheduled(kind, published, guess, title, category, importance, description):
        """The published dates, or the rule-of-thumb one when nothing is published for this month."""
        for day in published if published is not None else ([guess] if guess else []):
            add(kind, day, title, category, importance, description, approximate=published is None)

    nth = market_calendar._nth
    friday = nth(year, month, 4, 1)

    add_scheduled("rbi", _rbi_dates(year, month), friday if month in _RBI_MONTHS else None,
                  "RBI Monetary Policy Decision", "central_bank", "high",
                  "Reserve Bank of India bi-monthly monetary policy announcement.")
    add_scheduled("fomc", market_calendar.fomc_decision(year, month),
                  nth(year, month, 2, 3) if month in _FOMC_MONTHS else None,
                  "US Fed FOMC Rate Decision", "central_bank", "high",
                  "Second day of the Federal Reserve's meeting: rate decision and statement, 14:00 New York time.")
    add_scheduled("nfp", market_calendar.us_release("jobs", year, month), friday, "US Non-Farm Payrolls",
                  "economic_data", "high", "US employment report, the month's key labour-market number.")
    cpi_guess = nth(year, month, 1, 2)
    add_scheduled("cpi", market_calendar.us_release("cpi", year, month), cpi_guess, "US CPI Data Release",
                  "economic_data", "high", "US consumer inflation, the number the Fed watches most.")
    add_scheduled("ppi", market_calendar.us_release("ppi", year, month), cpi_guess + timedelta(days=1),
                  "US PPI Data Release", "economic_data", "medium", "US wholesale inflation.")
    add("retail", _weekday(date(year, month, 15)), "US Retail Sales", "economic_data", "medium",
        "Monthly US consumer spending.", approximate=True)
    add("india-cpi", _weekday(date(year, month, 12)), "India CPI Inflation", "economic_data", "high",
        "Retail inflation from the statistics ministry, usually on the 12th.", approximate=True)
    if month in _GDP_QUARTERS:
        add("india-gdp", _weekday(date(year, month, 28)), f"India GDP — {_GDP_QUARTERS[month]}", "economic_data", "high",
            "Quarterly GDP estimate, usually at the end of the month.", approximate=True)
    if month == 2:
        add("budget", date(year, 2, 1), f"Union Budget {year}-{(year + 1) % 100:02d}", "economic_data", "high",
            "Presented on 1 February by convention since 2017; the date can move.", approximate=True)

    contracts = {"NSE": "NIFTY", "BSE": "Sensex"}
    for day, exchange, cycle in market_calendar.expiries(year, month, cfg.NSE_EXTRA_HOLIDAYS):
        monthly = cycle == "monthly"
        add(f"{exchange.lower()}-expiry", day, f"{exchange} {'Monthly' if monthly else 'Weekly'} Expiry", "expiry",
            "high" if monthly else "medium",
            f"{contracts[exchange]} {'monthly' if monthly else 'weekly'} options"
            f"{' and all stock and index futures' if monthly else ''}. Moves a day earlier on holidays.")
    opex = nth(year, month, 4, 3)
    while not market_calendar.is_trading_day("US", opex):
        opex -= timedelta(days=1)
    add("us-expiry", opex, "US Monthly Options Expiry", "expiry", "medium", "US equity options and futures expiration (OpEx).")

    prefix = f"{year}-{month:02d}"
    for day in sorted(d for d in cfg.NSE_HOLIDAYS if d.startswith(prefix)):
        name = market_calendar.NSE_HOLIDAYS.get(day, "Exchange holiday")
        add("nse-holiday", day, f"NSE Closed: {name}", "holiday", "high",
            "Muhurat trading for about an hour in the evening." if day in market_calendar.MUHURAT_TRADING
            else "No equity or derivatives trading in India.")
    for day, name in market_calendar.nyse_holidays(year).items():
        if day.startswith(prefix):
            add("us-holiday", day, f"US Markets Closed: {name}", "holiday", "medium", "No trading on NYSE or Nasdaq.")

    return events


# ═══════════════════════════════════════════════════════════
# 2. EARNINGS CALENDAR (yfinance)
# ═══════════════════════════════════════════════════════════

def _load_earnings_cache():
    """{Yahoo ticker: {date, ts, failed?}} as last looked up."""
    try:
        with open(_EARNINGS_CACHE_FILE, "r") as f:
            cache = json.load(f)
        return cache if isinstance(cache, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_earnings_cache(cache):
    tmp = f"{_EARNINGS_CACHE_FILE}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(cache, f, indent=2)
        os.replace(tmp, _EARNINGS_CACHE_FILE)
    except OSError:
        log.warning("Could not save the earnings dates", exc_info=True)


def _next_earnings(ticker):
    """The next results date Yahoo lists for a ticker, or None."""
    import yfinance as yf
    calendar = yf.Ticker(ticker).calendar
    if not calendar:                                # its client turns an HTTP error into an empty answer
        raise LookupError("Yahoo sent no calendar")
    dates = calendar.get("Earnings Date")
    return str(dates[0])[:10] if dates else None


def _is_due(entry, now):
    if not entry:
        return True
    return now - entry.get("ts", 0) >= (_EARNINGS_RETRY if entry.get("failed") else _EARNINGS_CACHE_TTL)


def _look_up_earnings(tickers):
    """Ask Yahoo for the tickers that are due, several at a time, and return the updated cache."""
    with _earnings_lock:                            # one caller asks; the others find its answers
        cache, now = _load_earnings_cache(), time.time()
        due = [t for t in tickers if _is_due(cache.get(t), now)]

        def ask(ticker):
            try:
                return {"date": _next_earnings(ticker), "ts": now}
            except Exception as e:
                log.info("No earnings date for %s: %s", ticker, e)
                # Keep the date we had, and ask again soon: an outage is not "no results due".
                return {"date": (cache.get(ticker) or {}).get("date"), "ts": now, "failed": True}
        if due:
            with ThreadPoolExecutor(max_workers=8) as pool:
                cache.update(zip(due, pool.map(ask, due)))
            _save_earnings_cache(cache)
        return cache


def earnings_dates(symbols, wait=True):
    """{symbol: "YYYY-MM-DD"} of the next results of console symbols, cached for a day.

    With wait=False the answer comes from the cache at once and anything
    missing is looked up in the background, for the next call.
    """
    tickers = {}
    for symbol in symbols:
        ticker, market = resolve_ticker(symbol)
        if market in ("NSE", "BSE", "US"):          # coins, currencies and indices publish no results
            tickers[symbol] = ticker
    cache, now = _load_earnings_cache(), time.time()
    due = sorted({t for t in tickers.values() if _is_due(cache.get(t), now)})
    if due and wait:
        cache = _look_up_earnings(due)
    elif due and not _earnings_lock.locked():
        threading.Thread(target=_look_up_earnings, args=(due,), daemon=True, name="earnings-dates").start()
    return {symbol: cache[t]["date"] for symbol, t in tickers.items() if (cache.get(t) or {}).get("date")}


def get_earnings_calendar(symbols, wait=True):
    """The next results of the given symbols as calendar events."""
    return [{"id": f"earnings-{symbol}", "date": day, "title": f"{symbol} Earnings", "category": "earnings",
             "importance": "medium", "description": f"Results of {symbol} on the date Yahoo lists. Companies can move it."}
            for symbol, day in earnings_dates(symbols or [], wait).items()]


# ═══════════════════════════════════════════════════════════
# 3. CUSTOM EVENTS
# ═══════════════════════════════════════════════════════════

def add_custom_event(title, date, category="custom", description=""):
    """Add a user-created event."""
    if not title or not date:
        return None
    event = {
        "id": f"custom-{uuid.uuid4().hex[:8]}",
        "date": date,
        "title": title,
        "category": category,
        "importance": "low",
        "description": description
    }
    with json_store.edit(_CUSTOM_EVENTS_FILE, []) as events:
        events.append(event)
    return event


def remove_custom_event(event_id):
    """Remove a custom event by ID."""
    if not event_id:
        return False
    with json_store.edit(_CUSTOM_EVENTS_FILE, []) as events:
        before = len(events)
        events[:] = [e for e in events if e.get("id") != event_id]
        return len(events) < before


def get_custom_events():
    """The user's own events. A damaged file hides them but never the rest of the calendar."""
    try:
        return json_store.read(_CUSTOM_EVENTS_FILE, [])
    except json_store.Unreadable as e:
        log.error("%s", e)
        return []


# ═══════════════════════════════════════════════════════════
# 4. COMBINED CALENDAR
# ═══════════════════════════════════════════════════════════

def get_calendar(year, month, symbols=None):
    """All events of a month, sorted by date. Never waits for the network: results
    dates that are not known yet are looked up in the background."""
    events = []

    # Static recurring events
    events.extend(get_recurring_events(year, month))

    # Earnings (filter to requested month)
    if symbols:
        earnings = get_earnings_calendar(symbols, wait=False)
        for ev in earnings:
            try:
                ev_date = datetime.strptime(ev["date"], "%Y-%m-%d")
                if ev_date.year == year and ev_date.month == month:
                    events.append(ev)
            except (ValueError, KeyError):
                pass

    # Custom events (filter to requested month)
    for ev in get_custom_events():
        try:
            ev_date = datetime.strptime(ev["date"], "%Y-%m-%d")
            if ev_date.year == year and ev_date.month == month:
                events.append(ev)
        except (ValueError, KeyError):
            pass

    # Sort by date
    events.sort(key=lambda e: e.get("date", ""))
    return events
