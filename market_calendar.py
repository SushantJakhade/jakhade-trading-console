"""Trading days, expiries and scheduled announcements, each with its source.

NSE publishes its holidays once a year, in a circular in December: add the new
year to NSE_HOLIDAYS then (`holidays_due` says when that is overdue). NYSE
holidays follow published rules, so they are computed. Fed and US statistics
dates are the agencies' own schedules; outside the years listed here callers
get None and may fall back to a rule of thumb, marked as approximate.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

# Weekday closures of the equity segment. 2026 matches the days NIFTY 50 did not
# trade; 2027 is NSE circular CMTR/78111 of 22 December 2026.
NSE_HOLIDAYS = {
    "2026-01-15": "Maharashtra municipal elections", "2026-01-26": "Republic Day", "2026-03-03": "Holi",
    "2026-03-26": "Ram Navami", "2026-03-31": "Mahavir Jayanti", "2026-04-03": "Good Friday",
    "2026-04-14": "Ambedkar Jayanti", "2026-05-01": "Maharashtra Day", "2026-05-28": "Bakri Id",
    "2026-06-26": "Muharram", "2026-09-14": "Ganesh Chaturthi", "2026-10-02": "Gandhi Jayanti",
    "2026-10-20": "Dussehra", "2026-11-10": "Diwali Balipratipada", "2026-11-24": "Guru Nanak Jayanti",
    "2026-12-25": "Christmas",
    "2027-01-26": "Republic Day", "2027-03-10": "Id-ul-Fitr", "2027-03-22": "Holi", "2027-03-26": "Good Friday",
    "2027-04-14": "Ambedkar Jayanti", "2027-04-15": "Ram Navami", "2027-04-19": "Mahavir Jayanti",
    "2027-05-17": "Bakri Id", "2027-06-16": "Muharram", "2027-10-29": "Diwali Laxmi Pujan",
}
# One evening hour of trading on a day that is otherwise a holiday.
MUHURAT_TRADING = {"2027-10-29"}

# Second day of each meeting, when the decision comes out.
# federalreserve.gov/monetarypolicy/fomccalendars.htm, read 24 December 2026; 2027 is tentative
# and was revised on 12 November 2026.
FOMC_DECISIONS = (
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15", "2027-11-17",
)
# bls.gov/schedule/news_release, read 24 December 2026.
US_RELEASES = {
    "cpi": ("2026-11-10", "2026-12-10", "2027-01-13", "2027-02-11", "2027-03-10", "2027-04-13", "2027-05-12",
            "2027-06-10", "2027-07-14", "2027-08-11", "2027-09-14", "2027-10-14", "2027-11-10", "2027-12-10"),
    "jobs": ("2026-11-06", "2026-12-04", "2027-01-08", "2027-02-05", "2027-03-05", "2027-04-02", "2027-05-07",
             "2027-06-04", "2027-07-02", "2027-08-06", "2027-09-03", "2027-10-08", "2027-11-05", "2027-12-03"),
    "ppi": ("2026-11-13", "2026-12-15", "2027-01-14", "2027-02-12", "2027-03-12", "2027-04-14", "2027-05-13",
            "2027-06-11", "2027-07-15", "2027-08-10", "2027-09-10", "2027-10-15", "2027-11-12", "2027-12-15"),
}

_TUESDAY, _THURSDAY = 1, 3
# From this day NSE index and stock contracts expire on Tuesdays (Thursdays before),
# and BSE's Sensex contracts on Thursdays.
_EXPIRY_SWAP = date(2025, 9, 1)


# ─────────────────────────────────────────────────────────
# Trading days
# ─────────────────────────────────────────────────────────

def _nth(year: int, month: int, weekday: int, n: int) -> date:
    """The nth `weekday` of a month; n = -1 is the last one."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (Meeus/Jones/Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return date(year, month, day + 1)


@lru_cache(maxsize=32)
def nyse_holidays(year: int) -> dict:
    """{ISO date: name} of the full-day closures the NYSE's rules give for a year."""
    def observed(day: date) -> date:
        return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))

    days = {_nth(year, 1, 0, 3): "Martin Luther King Jr. Day", _nth(year, 2, 0, 3): "Presidents' Day",
            _easter(year) - timedelta(days=2): "Good Friday", _nth(year, 5, 0, -1): "Memorial Day",
            observed(date(year, 7, 4)): "Independence Day", _nth(year, 9, 0, 1): "Labor Day",
            _nth(year, 11, 3, 4): "Thanksgiving", observed(date(year, 12, 25)): "Christmas"}
    if year >= 2022:
        days[observed(date(year, 6, 19))] = "Juneteenth"
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:                 # a Saturday New Year is not made up on the Friday before
        days[observed(new_year)] = "New Year's Day"
    return {d.isoformat(): name for d, name in sorted(days.items())}


def nyse_early_close(day: date) -> bool:
    """True on the 1 p.m. closes: before Independence Day and Christmas, and after Thanksgiving."""
    if holiday("US", day) or day.weekday() >= 5:
        return False
    return (day.month, day.day) in ((7, 3), (12, 24)) or day == _nth(day.year, 11, _THURSDAY, 4) + timedelta(days=1)


def holiday(market: str, day: date, extra=()) -> str | None:
    """Name of the exchange holiday on `day`, or None. `market` is "NSE" or "US"."""
    iso = day.isoformat()
    if market == "US":
        return nyse_holidays(day.year).get(iso)
    return NSE_HOLIDAYS.get(iso) or ("Exchange holiday" if iso in extra else None)


def is_trading_day(market: str, day: date, extra=()) -> bool:
    return day.weekday() < 5 and holiday(market, day, extra) is None


def upcoming_closures(today: date, days: int = 400, extra=()) -> dict:
    """What the status bar needs to tell a holiday from a trading day, by market."""
    start, end = today - timedelta(days=1), today + timedelta(days=days)
    span = (start.isoformat(), end.isoformat())
    nse = {**NSE_HOLIDAYS, **{d: "Exchange holiday" for d in extra if d not in NSE_HOLIDAYS}}
    us = {d: n for year in range(start.year, end.year + 1) for d, n in nyse_holidays(year).items()}
    window = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    return {"NSE": {d: n for d, n in sorted(nse.items()) if span[0] <= d <= span[1]},
            "US": {d: n for d, n in us.items() if span[0] <= d <= span[1]},
            "US_EARLY": [d.isoformat() for d in window if nyse_early_close(d)]}


def holidays_due(today: date) -> int | None:
    """The year whose NSE holidays are needed soon but not listed yet, or None."""
    for year in (today.year, (today + timedelta(days=21)).year):
        if not any(d.startswith(f"{year}-") for d in NSE_HOLIDAYS):
            return year
    return None


# ─────────────────────────────────────────────────────────
# Expiries
# ─────────────────────────────────────────────────────────

def _expiry_on(day: date, extra=()) -> date:
    """`day`, or the last trading day before it when the exchange is closed."""
    while not is_trading_day("NSE", day, extra):
        day -= timedelta(days=1)
    return day


def expiries(year: int, month: int, extra=()) -> list:
    """[(date, exchange, "weekly" or "monthly")] for index contracts nominally expiring in a month."""
    out, day = [], date(year, month, 1)
    while day.month == month:
        after_swap = day >= _EXPIRY_SWAP
        if day.weekday() == (_TUESDAY if after_swap else _THURSDAY):
            monthly = (day + timedelta(days=7)).month != month
            out.append((_expiry_on(day, extra), "NSE", "monthly" if monthly else "weekly"))
        elif after_swap and day.weekday() == _THURSDAY:
            monthly = (day + timedelta(days=7)).month != month
            out.append((_expiry_on(day, extra), "BSE", "monthly" if monthly else "weekly"))
        day += timedelta(days=1)
    return out


# ─────────────────────────────────────────────────────────
# Announcements
# ─────────────────────────────────────────────────────────

def _in_month(dates, year: int, month: int) -> list | None:
    """Dates of one month, or None when the list says nothing about that month."""
    prefix = f"{year}-{month:02d}"
    found = [d for d in dates if d.startswith(prefix)]
    return found if found or dates[0][:7] <= prefix <= dates[-1][:7] else None


def fomc_decision(year: int, month: int) -> list | None:
    """Rate-decision days in a month ([] when none is scheduled), or None when not published."""
    years = {d[:4] for d in FOMC_DECISIONS}
    return [d for d in FOMC_DECISIONS if d.startswith(f"{year}-{month:02d}")] if str(year) in years else None


def us_release(kind: str, year: int, month: int) -> list | None:
    """Release days of "cpi", "jobs" or "ppi" in a month, or None when not published."""
    return _in_month(US_RELEASES[kind], year, month)
