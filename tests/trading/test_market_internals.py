"""Market internals: every number on the page, checked against a slow recount from the raw prices."""

import numpy as np
import pytest
from test_sj_engine import rough_history

import config as cfg
import market_internals as mi
import sj_swing

pytestmark = [pytest.mark.trading, pytest.mark.unit]


@pytest.fixture(scope="module")
def history():
    return rough_history(5, stocks=14, n=520)


@pytest.fixture(scope="module")
def result(history):
    return mi.report(history, "all")


def test_breadth_matches_a_recount_from_the_raw_prices(history, result):
    mkt = sj_swing.market(history)
    dates = result["series"]["dates"]
    offset = mkt.n - len(dates)
    checked = 0
    for i in range(0, len(dates), 23):
        k = i + offset
        above, known, highs, lows = 0, 0, 0, 0
        for j in range(mkt.m):
            price = mkt.C[k, j]
            if not np.isfinite(price):
                continue
            average = mkt.sma(200)[k, j]
            if np.isfinite(average):
                known += 1
                above += price > average
            window = mkt.C[max(0, k - 251):k + 1, j]
            window = window[np.isfinite(window)]
            if len(window) >= 200:
                highs += price >= window.max()
                lows += price <= window.min()
        series = result["series"]
        assert series["highs"][i] == highs and series["lows"][i] == lows
        if known >= mi.MIN_COVERAGE * mkt.m:
            assert series["above200"][i] == pytest.approx(above / known * 100, abs=0.06)
            checked += 1
    assert checked > 5


def test_todays_advancers_and_returns_come_from_the_last_traded_price(history, result):
    mkt = sj_swing.market(history)
    k = mkt.n - 1
    up = down = 0
    for row in result["stocks"]:
        own = mkt.C[:, mkt.symbols.index(row["symbol"])]
        seen = own[np.isfinite(own)]
        assert row["price"] == pytest.approx(seen[-1], abs=0.01)
        if np.isfinite(own[k]):
            before = own[:k][np.isfinite(own[:k])][-1]
            up += own[k] > before
            down += own[k] < before
            assert row["d1"] == pytest.approx((own[k] / before - 1) * 100, abs=0.01)
        else:
            assert np.isnan(row["d1"])                         # "no price", not "unchanged"
        assert row["vs200"] == pytest.approx((seen[-1] / seen[-200:].mean() - 1) * 100, abs=0.01)
        week_ago = own[:k - 4][np.isfinite(own[:k - 4])][-1]
        assert row["w1"] == pytest.approx((seen[-1] / week_ago - 1) * 100, abs=0.01)
        high = np.nanmax(own[-252:])
        assert row["off_high"] == pytest.approx((seen[-1] / high - 1) * 100, abs=0.01) and row["off_high"] <= 0
    assert (result["today"]["up"], result["today"]["down"]) == (up, down)


def test_stocks_without_a_price_for_the_day_are_counted(history, result):
    today = max(frame.index[-1] for frame in history.values())
    cut = {s: f[f.index < today] if s in ("S00", "S01", "S02") else f for s, f in history.items()}
    already = sum(today not in f.index or not np.isfinite(f["Close"].get(today)) for s, f in history.items()
                  if s not in ("S00", "S01", "S02"))
    report = mi.report(cut, "6m")
    assert report["missing"] == 3 + already == sj_swing.scan(cut)["missing"]
    assert report["today"]["up"] + report["today"]["down"] <= report["universe"] - report["missing"]


def test_the_sell_off_count_is_the_scanners(history, result):
    scan = sj_swing.scan(history)
    assert result["sell_off"]["qualifying"] == scan["sell_off"]["qualifying"]
    assert sum(row["qualifies"] for row in result["stocks"]) == result["sell_off"]["qualifying"]


def test_a_day_is_judged_only_on_what_was_known_then(history):
    """Cutting the future off must not change any earlier day."""
    mkt = sj_swing.market(history)
    cut = 430
    earlier = {s: f[f.index <= mkt.dates[cut]] for s, f in history.items()}
    whole, partial = mi.daily(mkt), mi.daily(sj_swing.market(earlier))
    for name, values in partial.items():
        np.testing.assert_allclose(values, whole[name][:cut + 1], rtol=1e-9, err_msg=name)


def test_too_few_long_averages_show_nothing_rather_than_a_wild_share(history):
    mkt = sj_swing.market(history)
    series = mi.daily(mkt)
    known = (np.isfinite(mkt.C) & np.isfinite(mkt.sma(200))).sum(axis=1)
    thin = known < mi.MIN_COVERAGE * mkt.m
    assert thin[:199].all() and np.isnan(series["above200"][thin]).all()
    assert np.isfinite(series["above200"][~thin]).all()


@pytest.mark.parametrize("span,days", [("6m", 126), ("1y", 252)])
def test_ranges_cut_the_same_series(history, result, span, days):
    short = mi.report(history, span)
    assert len(short["series"]["dates"]) == days
    for name, values in short["series"].items():
        assert values == result["series"][name][-days:], name
    assert short["stocks"] == result["stocks"] and short["today"] == result["today"]


def test_an_unknown_range_is_refused(history):
    with pytest.raises(ValueError, match="6m, 1y, 3y, all"):
        mi.report(history, "5y")


def test_sectors_average_their_stocks_against_nifty():
    rows = [{"symbol": s, "sector": sector, "vs200": v, "qualifies": False, "d1": 0.0, "w1": 0.0, "m1": m1, "m6": m6}
            for s, sector, v, m1, m6 in (("A", "Up", 5.0, 4.0, 20.0), ("B", "Up", -1.0, 6.0, 10.0),
                                         ("C", "Fading", 2.0, -3.0, 9.0), ("D", "Turning", -2.0, 5.0, -4.0),
                                         ("E", "Down", -9.0, -8.0, -9.0), ("F", "New", np.nan, 1.0, np.nan))]
    out = {s["sector"]: s for s in mi.sectors(rows, {"d1": 0.0, "w1": 0.0, "m1": 2.0, "m6": 5.0})}
    assert [out[name]["state"] for name in ("Up", "Fading", "Turning", "Down", "New")] == [
        "Leading", "Weakening", "Improving", "Lagging", None]
    assert out["Up"]["vs_nifty_m1"] == pytest.approx(3.0) and out["Up"]["vs_nifty_m6"] == pytest.approx(10.0)
    assert out["Up"]["above200"] == 50.0 and out["New"]["above200"] is None


def test_every_stock_has_exactly_one_sector():
    listed = [symbol for symbols in cfg.SECTORS.values() for symbol in symbols]
    assert len(listed) == len(set(listed)), "a stock is in two sectors"
    assert set(listed) == set(cfg.SJ_SWING_UNIVERSE)


# ── the page and its data ──

@pytest.fixture
def served(admin_client, monkeypatch, history):
    monkeypatch.setattr(sj_swing, "load_history", lambda *a, **k: history)
    return admin_client


def test_the_page_and_its_data_need_a_login(client):
    assert client.get("/internals").status_code == 302
    assert client.get("/api/internals").status_code == 401


def test_the_data_is_valid_json_with_gaps_as_null(served):
    reply = served.get("/api/internals?range=all")
    assert reply.status_code == 200 and "NaN" not in reply.get_data(as_text=True)
    data = reply.get_json()
    assert data["universe"] == 14 and data["range"] == "all"
    assert {len(values) for values in data["series"].values()} == {len(data["series"]["dates"])}
    assert data["days_old"] > 0                                # the synthetic prices end long ago, and the page is told


def test_a_bad_range_and_an_outage_are_explained(served, monkeypatch):
    bad = served.get("/api/internals?range=5y")
    assert bad.status_code == 400 and "6m" in bad.get_json()["error"]

    def down(*args, **kwargs):
        raise ConnectionError("Yahoo is down")
    monkeypatch.setattr(sj_swing, "load_history", down)
    assert served.get("/api/internals").status_code == 503


def test_a_market_too_young_for_long_averages_still_reports(history):
    young = {symbol: frame[frame.index <= "2021-06-15"] for symbol, frame in history.items()}
    report = mi.report({symbol: frame for symbol, frame in young.items() if len(frame)}, "1y")
    assert report["since"] is None and report["today"]["above200"]["now"] is None
    assert report["today"]["nifty_vs200"] is None and len(report["stocks"]) > 6
    assert np.isnan([s["vs_nifty_m6"] for s in report["sectors"]]).all()
