"""Company results dates: asked with the right ticker, remembered for a day, never waited for by a page."""

import threading
import time
from datetime import date, datetime

import pytest

import economic_calendar

pytestmark = [pytest.mark.trading, pytest.mark.unit]


@pytest.fixture
def yahoo(tmp_path, monkeypatch):
    """A fake Yahoo: set `.answers[ticker]` to a date, None (no results listed) or an exception."""
    import yfinance as yf

    class Yahoo:
        answers, asked, gate = {}, [], threading.Event()

    class Ticker:
        def __init__(self, ticker):
            self.ticker = ticker

        @property
        def calendar(self):
            Yahoo.asked.append(self.ticker)
            assert Yahoo.gate.wait(10)
            answer = Yahoo.answers.get(self.ticker, {})
            if isinstance(answer, Exception):
                raise answer
            if answer == {}:
                return {}                                  # what the real client returns on an HTTP error
            return {"Dividend Date": date(2026, 6, 1), "Earnings Date": [date.fromisoformat(answer)] if answer else []}

    Yahoo.answers, Yahoo.asked = {}, []
    Yahoo.gate.set()
    monkeypatch.setattr(yf, "Ticker", Ticker)
    monkeypatch.setattr(economic_calendar, "_EARNINGS_CACHE_FILE", str(tmp_path / "earnings.json"))
    return Yahoo


def test_stocks_are_asked_by_their_exchange_ticker_and_coins_not_at_all(yahoo):
    yahoo.answers = {"RELIANCE.NS": "2027-01-15", "AAPL": "2027-01-29", "TCS.NS": None}
    dates = economic_calendar.earnings_dates(["RELIANCE", "AAPL", "TCS", "BTC-USD", "GC=F", "^NSEI"])
    assert dates == {"RELIANCE": "2027-01-15", "AAPL": "2027-01-29"}
    assert sorted(yahoo.asked) == ["AAPL", "RELIANCE.NS", "TCS.NS"]


def test_an_answer_lasts_a_day_and_a_failure_fifteen_minutes(yahoo, monkeypatch):
    now = [1_000_000.0]
    monkeypatch.setattr(economic_calendar.time, "time", lambda: now[0])
    yahoo.answers = {"SBIN.NS": "2027-02-03", "ITC.NS": None, "INFY.NS": ConnectionError("down")}

    def ask(later):
        now[0] += later
        yahoo.asked.clear()
        dates = economic_calendar.earnings_dates(["SBIN", "ITC", "INFY"])
        return dates, sorted(yahoo.asked)
    assert ask(0) == ({"SBIN": "2027-02-03"}, ["INFY.NS", "ITC.NS", "SBIN.NS"])
    assert ask(600) == ({"SBIN": "2027-02-03"}, [])
    yahoo.answers["INFY.NS"] = "2027-01-13"
    assert ask(600) == ({"SBIN": "2027-02-03", "INFY": "2027-01-13"}, ["INFY.NS"])
    # A day later Yahoo is unreachable: the dates it gave stay, and it is asked again soon.
    yahoo.answers = {"SBIN.NS": ConnectionError("down"), "INFY.NS": {}, "ITC.NS": {}}
    assert ask(90_000) == ({"SBIN": "2027-02-03", "INFY": "2027-01-13"}, ["INFY.NS", "ITC.NS", "SBIN.NS"])
    assert ask(600)[1] == []
    yahoo.answers = {"SBIN.NS": "2027-02-05", "INFY.NS": "2027-01-13", "ITC.NS": "2027-01-30"}
    assert ask(600)[0] == {"SBIN": "2027-02-05", "INFY": "2027-01-13", "ITC": "2027-01-30"}


def test_a_damaged_cache_is_only_a_cache(yahoo, tmp_path):
    yahoo.answers = {"SBIN.NS": "2027-02-03"}
    (tmp_path / "earnings.json").write_text('{"SBIN.NS": {"da')
    assert economic_calendar.earnings_dates(["SBIN"]) == {"SBIN": "2027-02-03"}


def test_simultaneous_callers_ask_yahoo_once(yahoo):
    yahoo.answers = {"SBIN.NS": "2027-02-03", "ITC.NS": "2027-01-30"}
    yahoo.gate.clear()
    found = []
    threads = [threading.Thread(target=lambda: found.append(economic_calendar.earnings_dates(["SBIN", "ITC"]))) for _ in range(6)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    yahoo.gate.set()
    for t in threads:
        t.join(10)
    assert found == [{"SBIN": "2027-02-03", "ITC": "2027-01-30"}] * 6
    assert sorted(yahoo.asked) == ["ITC.NS", "SBIN.NS"]


def test_the_calendar_answers_while_yahoo_hangs(yahoo, admin_client, monkeypatch):
    import types

    import dashboard
    monkeypatch.setattr(dashboard, "engine", types.SimpleNamespace(symbols=["RELIANCE", "BTC-USD"]))
    yahoo.answers = {"RELIANCE.NS": "2027-01-15"}
    yahoo.gate.clear()
    try:
        started = time.time()
        events = admin_client.get("/api/calendar?year=2027&month=1").get_json()
        assert time.time() - started < 2
        assert events and not any(e["category"] == "earnings" for e in events)
    finally:
        yahoo.gate.set()
    [event] = admin_client.get("/api/calendar/earnings").get_json()
    assert (event["id"], event["date"], event["title"]) == ("earnings-RELIANCE", "2027-01-15", "RELIANCE Earnings")
    january = admin_client.get("/api/calendar?year=2027&month=1").get_json()
    assert event in january and event not in admin_client.get("/api/calendar?year=2027&month=2").get_json()
    assert yahoo.asked == ["RELIANCE.NS"]


def test_the_stress_test_names_positions_with_results_due(yahoo, monkeypatch):
    import dashboard

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 1, 10, 12, 0, tzinfo=tz)
    monkeypatch.setattr(dashboard, "datetime", Clock)
    yahoo.answers = {"M&M.NS": "2027-02-09", "SBIN.NS": "2027-02-10", "ITC.NS": "2027-01-09", "TCS.NS": "2027-01-10"}
    assert dashboard._earnings_within(["M&M", "SBIN", "ITC", "TCS"], days=30) == {"M&M": "2027-02-09", "TCS": "2027-01-10"}
    assert dashboard._earnings_within([], days=30) == {}
