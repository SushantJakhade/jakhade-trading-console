"""Exchange holidays, expiries and announcement dates: the days the engine must know about."""

from datetime import date, datetime, timedelta

import pytest

import config as cfg
import economic_calendar
import market_calendar as mc

pytestmark = [pytest.mark.trading, pytest.mark.unit]


def test_nse_holidays_are_weekdays_and_cover_this_year_and_next():
    for day in mc.NSE_HOLIDAYS:
        assert date.fromisoformat(day).weekday() < 5, day
    assert sum(d.startswith("2026") for d in mc.NSE_HOLIDAYS) == 16
    assert sum(d.startswith("2027") for d in mc.NSE_HOLIDAYS) == 10
    assert cfg.NSE_HOLIDAYS >= set(mc.NSE_HOLIDAYS)


@pytest.mark.parametrize("day,name", [
    ("2024-03-29", "Good Friday"), ("2024-06-19", "Juneteenth"), ("2026-07-03", "Independence Day"),
    ("2023-01-02", "New Year's Day"), ("2026-11-26", "Thanksgiving"), ("2027-12-24", "Christmas"),
    ("2021-12-24", "Christmas"), ("2025-09-01", "Labor Day"), ("2026-05-25", "Memorial Day"),
])
def test_nyse_rules(day, name):
    assert mc.holiday("US", date.fromisoformat(day)) == name


def test_nyse_exceptions():
    assert mc.holiday("US", date(2021, 6, 18)) is None        # Juneteenth began in 2022
    assert mc.holiday("US", date(2021, 12, 31)) is None       # a Saturday New Year is not made up
    assert mc.is_trading_day("US", date(2027, 1, 4)) and not mc.is_trading_day("US", date(2027, 1, 2))
    assert mc.nyse_early_close(date(2026, 11, 27)) and mc.nyse_early_close(date(2026, 12, 24))
    assert not mc.nyse_early_close(date(2027, 12, 24)) and not mc.nyse_early_close(date(2026, 7, 3))   # holidays


@pytest.mark.parametrize("month,expected", [
    ((2026, 11), date(2026, 11, 23)),       # Tuesday 24th is Guru Nanak Jayanti
    ((2027, 1), date(2027, 1, 25)),         # Tuesday 26th is Republic Day
    ((2026, 12), date(2026, 12, 29)),
    ((2025, 8), date(2025, 8, 28)),         # the last month of Thursday expiries
    ((2025, 9), date(2025, 9, 30)),
])
def test_nse_monthly_expiry(month, expected):
    assert [d for d, ex, kind in mc.expiries(*month) if ex == "NSE" and kind == "monthly"] == [expected]


def test_nse_weekly_expiry_is_tuesday_since_september_2025():
    for month in range(1, 13):
        for day, exchange, _ in mc.expiries(2026, month):
            assert mc.is_trading_day("NSE", day)
            nominal = 1 if exchange == "NSE" else 3
            assert day.weekday() == nominal or mc.holiday("NSE", day + timedelta(days=(nominal - day.weekday()) % 7))
    assert all(d.weekday() == 3 for d, _, _ in mc.expiries(2025, 7))


def test_the_missing_year_is_noticed_in_december():
    assert mc.holidays_due(date(2026, 12, 24)) is None
    assert mc.holidays_due(date(2027, 11, 1)) is None
    assert mc.holidays_due(date(2027, 12, 20)) == 2028
    assert mc.holidays_due(date(2028, 5, 1)) == 2028


def _events(year, month):
    return economic_calendar.get_recurring_events(year, month)


def test_calendar_uses_published_dates_and_marks_guesses():
    december = {e["title"]: e for e in _events(2026, 12)}
    assert december["US Fed FOMC Rate Decision"]["date"] == "2026-12-09"
    assert december["RBI Monetary Policy Decision"]["date"] == "2026-12-04"
    assert december["US CPI Data Release"]["date"] == "2026-12-10"
    assert not any(december[t].get("approximate") for t in ("US Fed FOMC Rate Decision", "RBI Monetary Policy Decision"))
    assert december["US Retail Sales"]["approximate"] and december["NSE Closed: Christmas"]["category"] == "holiday"
    october = [e["title"] for e in _events(2027, 10)]
    assert "US Fed FOMC Rate Decision" not in october          # a strategy meeting, no rate decision
    later = {e["title"]: e for e in _events(2028, 3)}
    assert later["US Fed FOMC Rate Decision"]["approximate"] and later["US CPI Data Release"]["approximate"]


@pytest.mark.parametrize("year", [2025, 2026, 2027, 2028])
def test_every_event_has_a_valid_date_in_its_month_and_a_unique_id(year):
    for month in range(1, 13):
        events = _events(year, month)
        assert len({e["id"] for e in events}) == len(events)
        for e in events:
            day = datetime.strptime(e["date"], "%Y-%m-%d").date()
            assert (day.year, day.month) == (year, month) or e["category"] == "expiry" or e.get("approximate"), e
            if e["category"] != "holiday" and not e["id"].startswith("budget"):    # Parliament sits on weekends too
                assert day.weekday() < 5, e


@pytest.mark.parametrize("now,open_", [
    ((2026, 12, 24, 12, 0), True), ((2026, 12, 24, 13, 30), False),     # early close at 13:00
    ((2026, 12, 25, 12, 0), False), ((2026, 12, 28, 15, 30), True)])
def test_the_engine_respects_us_holidays_and_early_closes(monkeypatch, now, open_):
    import paper_trader as pt

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(*now, tzinfo=pt._ET).astimezone(tz)
    monkeypatch.setattr(pt, "datetime", Clock)
    assert pt.is_market_open_for(pt.MarketType.US) is open_
    if now[2:4] == (24, 12):
        assert pt.minutes_to_close_for(pt.MarketType.US) == 60
