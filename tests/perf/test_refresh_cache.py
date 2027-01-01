"""Market-data caching: stale data is served while one thread refreshes, outages
keep the last good copy, and SJ's price history stays continuous and honest about
which bars are final."""

import threading
import time
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import market_data
import sj_swing

pytestmark = [pytest.mark.perf, pytest.mark.unit]


@pytest.fixture(autouse=True)
def clean_cache(monkeypatch):
    monkeypatch.setattr(market_data, "_cache", {})
    monkeypatch.setattr(market_data, "_refreshing", {})


def _age(key, seconds):
    data, _ = market_data._cache[key]
    market_data._cache[key] = (data, time.time() - seconds)


def _wait_for(condition, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_fresh_entry_is_served_without_fetching():
    calls = []
    fetch = lambda: calls.append(1) or ["row"]   # noqa: E731
    assert market_data._serve_stale_while_refreshing("k", 60, fetch) == ["row"]
    assert market_data._serve_stale_while_refreshing("k", 60, fetch) == ["row"]
    assert len(calls) == 1


def test_stale_entry_is_served_at_once_and_refreshed_behind():
    market_data._set_cache("k", ["old"])
    _age("k", 120)
    release = threading.Event()

    def slow_fetch():
        release.wait(5)
        return ["new"]

    started = time.time()
    assert market_data._serve_stale_while_refreshing("k", 60, slow_fetch) == ["old"]
    assert time.time() - started < 1
    release.set()
    assert _wait_for(lambda: market_data._cache["k"][0] == ["new"])
    assert _wait_for(lambda: "k" not in market_data._refreshing)


def test_only_one_refresh_runs_at_a_time():
    market_data._set_cache("k", ["old"])
    _age("k", 120)
    release, calls = threading.Event(), []

    def slow_fetch():
        calls.append(1)
        release.wait(5)
        return ["new"]

    for _ in range(5):
        assert market_data._serve_stale_while_refreshing("k", 60, slow_fetch) == ["old"]
    release.set()
    assert _wait_for(lambda: market_data._cache["k"][0] == ["new"])
    assert len(calls) == 1


def test_cold_callers_share_one_fetch():
    release, calls, results = threading.Event(), [], []

    def slow_fetch():
        calls.append(1)
        release.wait(5)
        return ["rows"]

    threads = [threading.Thread(target=lambda: results.append(
        market_data._serve_stale_while_refreshing("k", 60, slow_fetch))) for _ in range(4)]
    for t in threads:
        t.start()
    assert _wait_for(lambda: len(calls) == 1)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(5)
    assert results == [["rows"]] * 4 and len(calls) == 1


def test_an_empty_refresh_keeps_the_last_good_data():
    market_data._set_cache("k", ["good"])
    _age("k", 120)
    assert market_data._serve_stale_while_refreshing("k", 60, lambda: []) == ["good"]
    assert _wait_for(lambda: "k" not in market_data._refreshing)
    assert market_data._cache["k"][0] == ["good"]


def test_an_outage_with_nothing_cached_is_not_retried_every_request():
    calls = []
    fetch = lambda: calls.append(1) or []   # noqa: E731
    assert market_data._serve_stale_while_refreshing("k", 60, fetch) == []
    assert market_data._serve_stale_while_refreshing("k", 60, fetch) == []
    assert len(calls) == 1


def test_very_old_data_is_refetched_before_it_is_shown():
    market_data._set_cache("k", ["yesterday"])
    _age("k", 3600)
    assert market_data._serve_stale_while_refreshing("k", 60, lambda: ["today"]) == ["today"]


def test_a_failing_fetch_does_not_leave_the_key_locked():
    def boom():
        raise RuntimeError("feed down")

    with pytest.raises(RuntimeError):
        market_data._serve_stale_while_refreshing("k", 60, boom)
    assert "k" not in market_data._refreshing
    assert market_data._serve_stale_while_refreshing("k", 60, lambda: ["ok"]) == ["ok"]


def test_cache_size_is_bounded(monkeypatch):
    monkeypatch.setattr(market_data, "_CACHE_MAX_ENTRIES", 50)
    for i in range(80):
        market_data._set_cache(f"quote_{i}", i)
    assert len(market_data._cache) == 50
    assert "quote_79" in market_data._cache and "quote_0" not in market_data._cache


def test_movers_cache_is_per_symbol_list(monkeypatch):
    rows = {"AAA": 1.0, "BBB": 2.0}

    def fake_many(fn, items, workers=8):
        return [{"symbol": s, "price": 1, "change_pct": rows[s], "volume": 0, "market": "NSE"} for s in items]

    monkeypatch.setattr(market_data, "_fetch_many", fake_many)
    monkeypatch.setattr(market_data, "HAS_YFINANCE", True)
    assert [r["symbol"] for r in market_data.get_top_movers(["AAA"])["all"]] == ["AAA"]
    assert [r["symbol"] for r in market_data.get_top_movers(["BBB"])["all"]] == ["BBB"]


def test_fetch_many_keeps_order():
    assert market_data._fetch_many(lambda x: x * 2, range(20)) == [x * 2 for x in range(20)]
    assert market_data._fetch_many(lambda x: x, []) == []


# ── SJ price history: top-ups, rescaling and half-finished bars ──────────

PRICES = ["Open", "High", "Low", "Close"]
IST = sj_swing._IST


@pytest.fixture
def store(tmp_path, monkeypatch):
    """An empty history store: its own cache folder, nothing in memory, no real clock or Yahoo."""
    class Store:
        clock = datetime(2026, 11, 18, 18, 0, tzinfo=IST)      # a Wednesday evening, after the settle
        calls = []
        answer = {}

        def at(self, *when):
            self.clock = datetime(*when, tzinfo=IST)

        def wait(self):
            assert _wait_for(lambda: not sj_swing._recent_refresh["running"])
            sj_swing._recent_refresh["attempt_at"] = 0.0

    st = Store()
    st.calls, st.answer = [], {}

    def download(symbols, period):
        st.calls.append(period)
        reply = st.answer.get(period, st.answer.get("any"))
        if isinstance(reply, Exception):
            raise reply
        reply = reply() if callable(reply) else reply
        return {s: f.copy() for s, f in reply.items()}

    monkeypatch.setattr(sj_swing, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(sj_swing, "_hist_mem", {"data": None, "fetched_at": 0.0, "recent_at": 0.0})
    monkeypatch.setattr(sj_swing, "_recent_refresh", {"running": False, "attempt_at": 0.0})
    monkeypatch.setattr(sj_swing, "_download", download)
    monkeypatch.setattr(sj_swing, "now_ist", lambda: st.clock)
    monkeypatch.setattr(sj_swing, "time", SimpleNamespace(time=lambda: st.clock.timestamp()))
    return st


def bars(end, n=30, level=100.0, step=0.0):
    idx = pd.bdate_range(end=end, periods=n)
    close = level + step * np.arange(n)
    frame = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1e5}, index=idx)
    return {sj_swing.INDEX: frame.copy(), "AAA": frame.copy()}


def last(history, sym="AAA"):
    return float(history[sym]["Close"].iloc[-1])


def test_first_load_downloads_once_and_then_serves_memory_and_disk(store):
    store.answer = {"10y": bars("2026-11-18")}
    first = sj_swing.load_history(["AAA"])
    assert store.calls == ["10y"] and first.saved_at == store.clock.timestamp()
    assert sj_swing.load_history(["AAA"])["AAA"] is first["AAA"]
    sj_swing._hist_mem.update(data=None, fetched_at=0.0, recent_at=0.0, stamp=0.0)       # a new process
    again = sj_swing.load_history(["AAA"])
    assert store.calls == ["10y"]
    pd.testing.assert_frame_equal(again["AAA"], first["AAA"], check_freq=False, check_names=False)


def test_the_ten_year_download_is_weekly_and_never_blocks(store):
    store.answer = {"10y": bars("2026-11-18"), "5d": lambda: bars(store.clock.date(), n=5)}
    sj_swing.load_history(["AAA"])
    for day in (19, 20, 23):                                   # each evening tops up five days
        store.at(2026, 11, day, 18, 0)
        sj_swing.load_history(["AAA"])
    assert store.calls == ["10y"] + ["5d"] * 3
    store.at(2026, 11, 24, 17, 0)                              # Guru Nanak Jayanti: no session, nothing to fetch
    sj_swing.load_history(["AAA"])
    assert store.calls == ["10y"] + ["5d"] * 3
    store.at(2026, 11, 25, 19, 0)                              # a week later the full refresh runs behind the page
    release = threading.Event()
    store.answer["10y"] = lambda: release.wait(5) and bars("2026-11-25", level=101)
    served = sj_swing.load_history(["AAA"])                    # tops up, and returns before the big download does
    assert last(served) == 100.0
    release.set()
    store.wait()
    assert store.calls[-2:] == ["5d", "10y"]
    assert last(sj_swing.load_history(["AAA"])) == 101.0


def test_pages_do_not_wait_for_a_top_up(store):
    store.answer = {"10y": bars("2026-11-18")}
    sj_swing.load_history(["AAA"])
    store.at(2026, 11, 19, 11, 0)
    release = threading.Event()
    fresh = bars("2026-11-19", n=5)
    fresh["AAA"].iloc[-1, :4] = 90.0
    store.answer["5d"] = lambda: release.wait(5) and fresh
    started = time.time()
    first = sj_swing.load_history(["AAA"], recent_max_age_sec=900, background_recent=True)
    again = sj_swing.load_history(["AAA"], recent_max_age_sec=900, background_recent=True)
    assert time.time() - started < 1 and last(first) == last(again) == 100.0
    release.set()
    store.wait()
    assert store.calls == ["10y", "5d"]                        # one download for both requests
    assert last(sj_swing.load_history(["AAA"], recent_max_age_sec=900, background_recent=True)) == 90.0


def test_the_paper_book_waits_for_fresh_bars_and_refuses_old_ones(store):
    store.answer = {"10y": bars("2026-11-18"), "5d": bars("2026-11-19", n=5, level=95)}
    sj_swing.load_history(["AAA"])
    store.at(2026, 11, 19, 12, 0)
    store.answer["5d"]["AAA"].iloc[:-1, :4] = [100.0, 101.0, 99.0, 100.0]
    assert last(sj_swing.load_history(["AAA"], recent_max_age_sec=900)) == 95.0
    store.at(2026, 11, 19, 13, 0)
    store.answer["5d"] = RuntimeError("yahoo down")
    with pytest.raises(RuntimeError):
        sj_swing.load_history(["AAA"], recent_max_age_sec=900)
    assert last(sj_swing.load_history(["AAA"], recent_max_age_sec=900, background_recent=True)) == 95.0   # pages carry on


def test_pages_wait_when_the_prices_are_a_week_old_but_survive_an_outage(store):
    store.answer = {"10y": lambda: bars(store.clock.date()), "1mo": bars("2026-12-04", n=20)}
    sj_swing.load_history(["AAA"])
    store.at(2026, 12, 4, 18, 0)
    served = sj_swing.load_history(["AAA"], background_recent=True)
    assert store.calls[:2] == ["10y", "1mo"] and served["AAA"].index[-1] == pd.Timestamp("2026-12-04")
    assert served["AAA"].index.to_series().diff().dt.days.max() <= 3          # no hole at the join
    store.wait()
    store.at(2026, 12, 18, 18, 0)
    store.answer = {"any": RuntimeError("yahoo down")}
    old = sj_swing.load_history(["AAA"], background_recent=True)
    assert old["AAA"].index[-1] == pd.Timestamp("2026-12-04")
    store.wait()


def test_a_failed_background_refresh_waits_a_minute(store):
    store.answer = {"10y": bars("2026-11-18")}
    sj_swing.load_history(["AAA"])
    store.at(2026, 11, 19, 11, 0)
    store.answer["5d"] = RuntimeError("yahoo down")
    for _ in range(3):
        sj_swing.load_history(["AAA"], recent_max_age_sec=900, background_recent=True)
        assert _wait_for(lambda: not sj_swing._recent_refresh["running"])
    assert store.calls == ["10y", "5d"]


def test_a_bar_saved_mid_session_never_passes_for_the_close(store):
    """Asleep from 14:00 until the next morning: yesterday's 14:00 price is not yesterday's close."""
    store.at(2026, 11, 18, 14, 0)
    half = bars("2026-11-18")
    half["AAA"].iloc[-1, :4] = 70.0
    store.answer = {"10y": half}
    sj_swing.load_history(["AAA"])
    store.at(2026, 11, 19, 8, 0)                               # 18 hours later, before the market opens
    store.answer["5d"] = RuntimeError("yahoo down")
    page = sj_swing.load_history(["AAA"], background_recent=True)
    assert sj_swing.completed_only(page)["AAA"].index[-1] == pd.Timestamp("2026-11-17")
    assert store.wait() is None and store.calls[-1] == "5d"    # a top-up was due although the file is young
    with pytest.raises(RuntimeError):
        sj_swing.load_history(["AAA"])
    store.answer["5d"] = bars("2026-11-18", n=5)
    fixed = sj_swing.completed_only(sj_swing.load_history(["AAA"]))
    assert fixed["AAA"].index[-1] == pd.Timestamp("2026-11-18") and last(fixed) == 100.0


def many(end, n=30, stocks=10, **kw):
    """The index and several stocks, all with the same bars."""
    frame = bars(end, n, **kw)["AAA"]
    return {sj_swing.INDEX: frame.copy(), **{f"S{i}": frame.copy() for i in range(stocks)}}


NAMES = [f"S{i}" for i in range(10)]


def without_last(history, symbols):
    return {s: f.iloc[:-1] if s in symbols else f for s, f in history.items()}


def test_a_settled_bar_yahoo_leaves_out_later_is_kept(store):
    """25 Dec 2026: Yahoo returned the 24 Dec session without prices for 30 of 119 stocks it had sent before."""
    whole = many("2026-11-18", step=1.0)
    store.answer = {"10y": whole, "5d": without_last(many("2026-11-18", n=5, level=125.0, step=1.0), NAMES[:3])}
    sj_swing.load_history(NAMES)
    store.at(2026, 11, 19, 12, 0)
    joined = sj_swing.load_history(NAMES, recent_max_age_sec=900)
    assert store.calls == ["10y", "5d"]
    for symbol in NAMES:
        pd.testing.assert_frame_equal(joined[symbol], whole[symbol], check_freq=False)
    assert sj_swing.missing_closes(joined) == []
    store.answer["10y"] = without_last(many("2026-11-18", step=1.0), NAMES[:3])        # the full download has the same hole
    again = sj_swing.load_history(NAMES, force=True)
    for symbol in NAMES:
        pd.testing.assert_frame_equal(again[symbol], whole[symbol], check_freq=False)


def test_a_kept_bar_moves_to_the_new_price_scale():
    base = bars("2026-11-18", n=40, step=0.5)["AAA"]
    recent = base.iloc[-5:].copy()
    recent[PRICES] *= 0.5                                      # a 1:2 split since then
    joined, checked = sj_swing._splice(base, recent.drop(recent.index[-2:]), pd.Timestamp("2026-11-18"))
    assert checked and joined.index.is_monotonic_increasing
    np.testing.assert_allclose(joined["Close"], base["Close"] * 0.5)


def test_half_finished_and_holiday_bars_are_not_kept():
    base = bars("2026-11-18", n=20)["AAA"]
    recent = base.iloc[-6:-1]                                  # Yahoo leaves out the 18th
    joined, _ = sj_swing._splice(base, recent, pd.Timestamp("2026-11-17"))         # saved at 14:00 on the 18th
    assert joined.index[-1] == pd.Timestamp("2026-11-17")
    ghost = bars("2026-11-25", n=20)["AAA"]                    # a flat bar on 24 Nov 2026, an exchange holiday
    assert pd.Timestamp("2026-11-24") in ghost.index
    joined, _ = sj_swing._splice(ghost, ghost.iloc[-5:].drop(pd.Timestamp("2026-11-24")), pd.Timestamp("2026-11-25"))
    assert pd.Timestamp("2026-11-24") not in joined.index


def test_missing_bars_are_fetched_again_after_a_quarter_of_an_hour(store):
    store.at(2026, 11, 18, 16, 5)
    store.answer = {"10y": without_last(many("2026-11-18"), NAMES[:4]), "5d": many("2026-11-18", n=5)}
    first = sj_swing.load_history(NAMES)
    assert sj_swing.missing_closes(first) == NAMES[:4]
    store.at(2026, 11, 18, 16, 15)
    sj_swing.load_history(NAMES)
    assert store.calls == ["10y"]                              # not at every request
    store.at(2026, 11, 18, 16, 21)
    assert sj_swing.missing_closes(sj_swing.load_history(NAMES)) == []
    store.at(2026, 11, 18, 23, 0)
    sj_swing.load_history(NAMES)
    assert store.calls == ["10y", "5d"]                        # complete now, so nothing more until tomorrow


def test_one_suspended_or_delisted_stock_is_not_a_gap(store):
    held = many("2026-11-18")
    held["S0"] = held["S0"].iloc[:-15]                         # last traded three weeks ago
    assert sj_swing.missing_closes(held, store.clock) == []
    held["S1"] = held["S1"].iloc[:-1]
    assert sj_swing.missing_closes(held, store.clock) == ["S1"]
    wide = many("2026-11-18", stocks=40)
    wide["S1"] = wide["S1"].iloc[:-1]
    assert sj_swing._has_gaps(held, store.clock) and not sj_swing._has_gaps(wide, store.clock)


def test_the_book_waits_for_missing_closes_until_the_next_open_is_near(tmp_path):
    evening, morning = datetime(2026, 11, 20, 18, 0, tzinfo=IST), datetime(2026, 11, 23, 8, 31, tzinfo=IST)
    whole = many("2026-11-20", n=260)
    partial = sj_swing.History(without_last(whole, NAMES[:4]), evening.timestamp())

    def book(name):
        b = sj_swing.SwingBook(path=str(tmp_path / name))
        b.step(sj_swing.History({s: f[f.index <= "2026-11-19"] for s, f in whole.items()}),
               now=datetime(2026, 11, 19, 18, 0, tzinfo=IST))
        assert b.state["last_close_processed"] == "2026-11-19"
        return b

    waits = book("waits.json")
    for now in (evening, datetime(2026, 11, 22, 12, 0, tzinfo=IST), datetime(2026, 11, 23, 8, 29, tzinfo=IST)):
        waits.step(partial, now=now)                           # Friday evening, Sunday, Monday before 08:30
        assert waits.state["last_close_processed"] == "2026-11-19"
    waits.step(sj_swing.History(whole, evening.timestamp()), now=evening)
    assert waits.state["last_close_processed"] == "2026-11-20"         # the bars arrived
    gives_up = book("gives_up.json")
    gives_up.step(partial, now=morning)
    assert gives_up.state["last_close_processed"] == "2026-11-20"      # they never did, and the open is near


def test_the_book_judges_a_bar_by_when_it_was_downloaded(tmp_path):
    history = sj_swing.History(bars("2026-11-18", n=260), datetime(2026, 11, 18, 14, 0, tzinfo=IST).timestamp())
    book = sj_swing.SwingBook(path=str(tmp_path / "book.json"))
    book.step(history, now=datetime(2026, 11, 19, 8, 0, tzinfo=IST))
    assert book.state["last_close_processed"] == "2026-11-17"


def test_weekends_need_no_top_up(store):
    store.at(2026, 11, 20, 18, 0)                              # Friday, after the settle
    store.answer = {"10y": bars("2026-11-20")}
    sj_swing.load_history(["AAA"])
    store.at(2026, 11, 21, 17, 0)
    sj_swing.load_history(["AAA"])
    assert store.calls == ["10y"]


@pytest.mark.parametrize("factor", [0.5, 0.985, 0.9993, 2.0])
def test_history_is_rescaled_when_yahoo_readjusts_it(factor):
    """Ex-dividend or split: every price before it is multiplied. The join must not look like a crash."""
    base = bars("2026-11-18", n=40, step=0.5)["AAA"]
    truth = bars("2026-11-20", n=42, step=0.5)["AAA"]
    truth.loc[truth.index < "2026-11-20", PRICES] *= factor
    joined, checked = sj_swing._splice(base, truth.iloc[-5:], pd.Timestamp("2026-11-18"))
    assert checked and list(joined.index) == list(truth.index)
    np.testing.assert_allclose(joined[PRICES].to_numpy(), truth[PRICES].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(joined["Close"].pct_change(5), truth["Close"].pct_change(5), rtol=1e-9)
    assert (base["Close"].iloc[0]) == 100.0                    # the frame other threads hold is untouched


def test_ordinary_differences_do_not_rescale_history():
    base = bars("2026-11-18", n=40)["AAA"]
    recent = bars("2026-11-19", n=5)["AAA"]
    recent.iloc[0, recent.columns.get_loc("Close")] = 103.0    # one revised close is not a corporate action
    joined, checked = sj_swing._splice(base, recent, pd.Timestamp("2026-11-18"))
    assert checked and joined["Close"].iloc[0] == 100.0
    forming = base.copy()
    forming.iloc[-1, :4] = [70.0, 71.0, 69.0, 70.0]            # saved mid-session: its last bar proves nothing
    joined, _ = sj_swing._splice(forming, bars("2026-11-19", n=2)["AAA"], pd.Timestamp("2026-11-17"))
    assert joined["Close"].iloc[0] == 100.0 and joined["Close"].iloc[-2] == 100.0


def test_a_join_that_cannot_be_checked_asks_for_the_full_download(store):
    store.answer = {"10y": bars("2026-11-18"), "5d": bars("2026-11-19", n=1)}
    sj_swing.load_history(["AAA"])
    store.at(2026, 11, 19, 18, 0)
    assert last(sj_swing.load_history(["AAA"])) == 100.0
    assert sj_swing._hist_mem["fetched_at"] == 0.0
    sj_swing._hist_mem["stamp"] = 0.0
    assert sj_swing._read_history_file(sj_swing._history_path(10))[1] == 0.0      # other workers learn it too
    store.answer["10y"] = bars("2026-11-19", level=50)
    sj_swing.load_history(["AAA"])
    store.wait()
    assert last(sj_swing.load_history(["AAA"])) == 50.0


def test_workers_share_a_refresh_through_the_cache_file(store, monkeypatch):
    store.answer = {"10y": bars("2026-11-18"), "5d": bars("2026-11-19", n=5)}
    sj_swing.load_history(["AAA"])
    mine = dict(sj_swing._hist_mem)
    store.at(2026, 11, 19, 18, 0)
    monkeypatch.setattr(sj_swing, "_hist_mem", {"data": None, "fetched_at": 0.0, "recent_at": 0.0})   # worker two
    sj_swing.load_history(["AAA"])
    assert store.calls == ["10y", "5d"]
    monkeypatch.setattr(sj_swing, "_hist_mem", {**mine, "stamp": mine["stamp"] - 10})                 # worker one
    assert sj_swing.load_history(["AAA"])["AAA"].index[-1] == pd.Timestamp("2026-11-19")
    assert store.calls == ["10y", "5d"]


def test_unusable_cache_files_are_ignored_and_the_old_format_is_removed(store, tmp_path):
    (tmp_path / "daily_10y.npz").write_bytes(b"not a cache file")
    (tmp_path / "daily_10y.csv.gz").write_bytes(b"old")
    store.answer = {"10y": bars("2026-11-18")}
    assert last(sj_swing.load_history(["AAA"])) == 100.0
    assert sorted(f.name for f in tmp_path.iterdir()) == ["daily_10y.npz"]
    # A pickled object inside a tampered file must not be loaded.
    with np.load(tmp_path / "daily_10y.npz") as good:
        parts = {name: good[name] for name in good.files}
    parts["symbols"] = np.array([{"x": 1}, "AAA"], dtype=object)
    np.savez(tmp_path / "daily_10y.npz", **parts)
    with pytest.raises(ValueError, match="allow_pickle"):
        sj_swing._read_history_cache(str(tmp_path / "daily_10y.npz"))


def test_a_delisted_ticker_does_not_trigger_a_download_per_request(store):
    store.answer = {"any": bars("2026-11-18")}
    for _ in range(4):
        history = sj_swing.load_history(["AAA", "RENAMED"])
        assert set(history) == {sj_swing.INDEX, "AAA"}
    sj_swing._hist_mem.update(data=None, fetched_at=0.0, recent_at=0.0, stamp=0.0, asked=())     # a new process
    assert set(sj_swing.load_history(["AAA", "RENAMED"])) == {sj_swing.INDEX, "AAA"}
    assert store.calls == ["10y"]


def test_a_partly_failed_download_loses_no_stock(store):
    whole = bars("2026-11-18")
    whole["BBB"] = whole["AAA"].copy()
    store.answer = {"10y": whole}
    sj_swing.load_history(["AAA", "BBB"])
    store.answer["10y"] = {s: f for s, f in bars("2026-11-18", level=120).items()}                # BBB timed out
    history = sj_swing.load_history(["AAA", "BBB"], force=True)
    assert last(history) == 120.0 and last(history, "BBB") == 100.0
    store.answer["10y"] = {sj_swing.INDEX: whole[sj_swing.INDEX]}                                  # nearly all did
    with pytest.raises(RuntimeError):
        sj_swing.load_history(["AAA", "BBB"], force=True)
    assert last(sj_swing.load_history(["AAA", "BBB"])) == 120.0


@pytest.mark.parametrize("days_old,period", [(0, "5d"), (4, "5d"), (12, "1mo"), (40, "3mo"), (200, "1y")])
def test_a_top_up_reaches_back_to_the_last_cached_bar(days_old, period):
    end = sj_swing.now_ist().date() - pd.Timedelta(days=days_old)
    frame = pd.DataFrame({"Close": 1.0}, index=pd.date_range(end=end, periods=5))
    assert sj_swing._recent_period({sj_swing.INDEX: frame}) == period
