"""Bad request bodies get a 400, never a crash; calendar events cannot carry markup;
responses are compressed and static files are versioned."""

import gzip
import re

import pytest
from pagecode import page_code, page_data

pytestmark = [pytest.mark.api, pytest.mark.integration]

WRITE_ROUTES = ["/api/backtest/run", "/api/sj/backtest", "/api/risk/position-size", "/api/journal/note",
                "/api/calendar/event", "/api/strategy/toggle", "/api/watchlist/add", "/api/alerts/price"]


@pytest.mark.parametrize("path", WRITE_ROUTES)
@pytest.mark.parametrize("body", ["[1, 2]", '"text"', "42", "true"])
def test_a_json_body_that_is_not_an_object_is_a_400(admin_client, path, body):
    res = admin_client.post(path, data=body, content_type="application/json")
    assert res.status_code == 400, (path, body, res.get_data(as_text=True)[:200])
    assert res.get_json()["error"] == "JSON body must be an object"


@pytest.mark.parametrize("body", [{}, {"entry_price": "abc"}, {"capital": None}, {"capital": [1]},
                                  {"capital": 1e308, "risk_pct": 1e308}, {"entry_price": "NaN"}])
def test_position_size_never_crashes(admin_client, body):
    res = admin_client.post("/api/risk/position-size", json=body)
    assert res.status_code in (200, 400), res.get_data(as_text=True)[:200]
    assert admin_client.post("/api/risk/position-size", data="null", content_type="application/json").status_code == 200


def test_position_size_still_computes(admin_client):
    res = admin_client.post("/api/risk/position-size",
                            json={"capital": 100000, "risk_pct": 2, "entry_price": 100, "stop_loss_price": 95})
    assert res.status_code == 200 and res.get_json()["quantity"] == 400


@pytest.fixture
def calendar_file(tmp_path, monkeypatch):
    import economic_calendar
    monkeypatch.setattr(economic_calendar, "_CUSTOM_EVENTS_FILE", str(tmp_path / "events.json"))
    return economic_calendar


@pytest.mark.parametrize("body", [
    {"title": "x", "date": "not-a-date"},
    {"title": "x", "date": '2026-11-20"><img src=x onerror=alert(1)>'},
    {"title": "x", "date": "2026-13-40"},
    {"title": "x", "date": 20261120},
    {"title": "x", "date": "2026-11-20", "category": '"><script>alert(1)</script>'},
    {"title": "x", "date": "2026-11-20", "category": "other"},
    {"title": "x", "date": "2026-11-20", "category": ["custom"]},
    {"title": 5, "date": "2026-11-20"},
])
def test_calendar_rejects_events_that_could_carry_markup(admin_client, calendar_file, body):
    res = admin_client.post("/api/calendar/event", json=body)
    assert res.status_code == 400, res.get_data(as_text=True)[:200]
    assert calendar_file.get_custom_events() == []


def test_calendar_stores_a_valid_event_escaped(admin_client, calendar_file):
    res = admin_client.post("/api/calendar/event", json={
        "title": "<b>Results</b>", "date": "2026-11-20", "category": "earnings", "description": "<i>Q2</i>"})
    assert res.status_code == 200
    event = res.get_json()
    assert event["date"] == "2026-11-20" and event["category"] == "earnings"
    assert "<" not in event["title"] and "<" not in event["description"]
    assert admin_client.delete("/api/calendar/event", json={"id": ["x"]}).status_code == 404
    assert admin_client.delete("/api/calendar/event", json={"id": event["id"]}).status_code == 200


def test_calendar_page_escapes_every_event_field(admin_client):
    page = page_code(admin_client, "/calendar")
    assert "${esc(dayLabel(ev.date))}" in page and "${ev.date}" not in page
    assert "catClass(ev.category)" in page and 'cal-event-tag ${ev.category}' not in page


def test_only_known_strategies_can_be_toggled(admin_client):
    assert admin_client.post("/api/strategy/toggle", json={"strategy": "NOPE", "enabled": False}).status_code == 400
    assert admin_client.post("/api/strategy/toggle", json={"strategy": 7}).status_code == 400
    assert "NOPE" not in [s["id"] for s in admin_client.get("/api/strategies").get_json() if not s["enabled"]]
    off = admin_client.post("/api/strategy/toggle", json={"strategy": "scalp", "enabled": False})
    assert off.status_code == 200 and "SCALP" in off.get_json()["disabled"]
    assert admin_client.post("/api/strategy/toggle", json={"strategy": "SCALP", "enabled": True}).status_code == 200
    import dashboard
    assert set(dashboard._STRATEGY_IDS) == {s["id"] for s in admin_client.get("/api/strategies").get_json()}


def test_sj_backtest_start_after_the_data_is_a_400(admin_client, monkeypatch, make_swing_history):
    import sj_swing
    hist = make_swing_history(symbols=8, n=700)
    monkeypatch.setattr(sj_swing, "load_history", lambda *a, **k: dict(hist))
    res = admin_client.post("/api/sj/backtest", json={"start": "2099-01-01"})
    assert res.status_code == 400 and "history" in res.get_json()["error"].lower()


def test_pages_are_gzipped_for_clients_that_accept_it(admin_client):
    plain = admin_client.get("/settings")
    packed = admin_client.get("/settings", headers={"Accept-Encoding": "gzip, deflate"})
    assert plain.headers.get("Content-Encoding") is None
    assert packed.headers["Content-Encoding"] == "gzip" and "Accept-Encoding" in packed.headers["Vary"]
    assert gzip.decompress(packed.get_data()) == plain.get_data()
    assert len(packed.get_data()) < len(plain.get_data()) / 2


def test_small_and_error_responses_are_left_alone(admin_client):
    headers = {"Accept-Encoding": "gzip"}
    assert admin_client.get("/api/health", headers=headers).headers.get("Content-Encoding") is None
    missing = admin_client.get("/api/passports/nope", headers=headers)
    assert missing.status_code == 404 and missing.headers.get("Content-Encoding") is None
    assert admin_client.head("/settings", headers=headers).headers.get("Content-Encoding") is None


def test_static_files_are_versioned_and_cacheable(admin_client):
    page = admin_client.get("/").get_data(as_text=True)
    urls = re.findall(r'/static/[\w.]+\?v=\d+', page)
    assert {u.split("?")[0] for u in urls} >= {"/static/ticker.js", "/static/ta.js", "/static/workspace.js"}
    res = admin_client.get(urls[0])
    assert res.status_code == 200 and "max-age=604800" in res.headers["Cache-Control"]


@pytest.mark.parametrize("path,needs", [("/", True), ("/sj", True), ("/chart", True), ("/analytics", True),
                                        ("/backtest", True), ("/multiframe", True), ("/research", True), ("/risk", True), ("/internals", True),
                                        ("/settings", False), ("/journal", False), ("/scanner", False),
                                        ("/calendar", False), ("/strategies", False), ("/agents", False)])
def test_chart_library_loads_only_where_charts_are_drawn(admin_client, path, needs):
    page = page_code(admin_client, path)
    assert ("lightweight-charts" in page) is needs
    uses = page.count("newChart(") > 1 or "workspace.js" in page           # the layout itself defines newChart
    assert uses is needs, "a page that draws charts must load the library, and only such pages"
    assert page.count("LightweightCharts.createChart(") == 1, "charts are made by newChart, so they all look alike"


def test_fonts_do_not_block_the_first_paint(admin_client):
    page = admin_client.get("/settings").get_data(as_text=True)
    assert re.search(r'fonts\.googleapis\.com[^>]+rel="stylesheet" media="print" onload="this\.media=\'all\'"', page)


TRADES = [{"symbol": "AAA", "pnl": 120.0, "entry": 100, "exit": 102}, {"symbol": "BBB", "pnl": -80.0, "entry": 50, "exit": 49},
          {"symbol": "AAA", "pnl": 60.0, "entry": 101, "exit": 102}] * 10


@pytest.mark.parametrize("path", ["/api/sj/risk-analysis", "/api/sj/monte-carlo"])
@pytest.mark.parametrize("body", [
    {"trades": 5}, {"trades": "x"}, {"trades": {"a": 1}}, {"trades": [1, 2]}, {"trades": [{"pnl": "big"}]},
    {"trades": [{"pnl": None}]}, {"trades": TRADES, "capital": None}, {"trades": TRADES, "capital": "5000"},
    {"trades": TRADES, "capital": -1}, {"trades": TRADES, "capital": 1e308}, {"trades": TRADES, "capital": [1]},
])
def test_sj_risk_routes_reject_malformed_trades(admin_client, path, body):
    res = admin_client.post(path, json=body)
    assert res.status_code == 400, (path, body, res.get_data(as_text=True)[:200])


@pytest.mark.parametrize("sims", [None, "x", [], 1.5, True])
def test_sj_monte_carlo_rejects_bad_simulation_counts(admin_client, sims):
    assert admin_client.post("/api/sj/monte-carlo", json={"trades": TRADES, "simulations": sims}).status_code == 400


def test_sj_risk_routes_still_answer(admin_client):
    risk = admin_client.post("/api/sj/risk-analysis", json={"trades": TRADES, "capital": 100000, "equity": ["x"]})
    assert risk.status_code == 200 and risk.get_json()["var_analysis"]["method"] == "historical"
    mc = admin_client.post("/api/sj/monte-carlo", json={"trades": TRADES, "capital": 100000, "simulations": -5})
    assert mc.status_code == 200 and "walk_forward" in mc.get_json()


@pytest.mark.parametrize("message", [None, 5, [], {"a": 1}, True, ""])
def test_sj_chat_ignores_messages_that_are_not_text(admin_client, message):
    res = admin_client.post("/api/sj/chat", json={"message": message})
    assert res.status_code == 200 and res.get_json()["response"] == "Please type a message!"


def test_dollar_quoted_symbols_are_not_shown_in_rupees(admin_client):
    usd = set(page_data(admin_client, "/scanner")["usd"])
    page = page_code(admin_client, "/scanner")
    assert {"AAPL", "BTC-USD"} <= usd and "RELIANCE" not in usd
    assert "${currencySymbol(s.symbol)}${fmtPrice(s.price)}" in page and "₹${fmtPrice(s.price)}" not in page


def test_backtest_trade_log_escapes_trade_fields(admin_client):
    page = page_code(admin_client, "/backtest")
    assert "${escHtml(t.symbol)}" in page and "${t.symbol}" not in page
    assert ".trade-row {" in page_code(admin_client, "/settings")   # shared style, not dashboard-only
