"""Browser flows against a running server (gunicorn or Docker).

    JTC_E2E_URL=http://127.0.0.1:5050 JTC_E2E_USER=admin JTC_E2E_PASSWORD=... \
        pytest tests/e2e -m e2e

Never point this at a server holding real money: it signs in and clicks around.
"""

import os
import re

import pytest

BASE = os.environ.get("JTC_E2E_URL", "").rstrip("/")
USER = os.environ.get("JTC_E2E_USER", "admin")
PASSWORD = os.environ.get("JTC_E2E_PASSWORD", "")

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not BASE or not PASSWORD, reason="set JTC_E2E_URL and JTC_E2E_PASSWORD"),
]

PAGES = ["/", "/chart", "/research", "/backtest", "/strategies", "/journal", "/analytics",
         "/scanner", "/heatmap", "/risk", "/calendar", "/settings", "/sj", "/stress-lab",
         "/evolution", "/optimizer", "/multiframe", "/agents", "/internals"]
# Errors from third-party feeds being unreachable in CI are not page bugs.
BENIGN = re.compile(r"Failed to load resource|net::ERR_|favicon", re.I)


@pytest.fixture(scope="session")
def auth_state(browser, tmp_path_factory):
    """Sign in once: /login allows 10 attempts a minute per IP."""
    ctx = browser.new_context()
    page = ctx.new_page()
    page.goto(f"{BASE}/login")
    page.fill("input[name=username]", USER)
    page.fill("input[name=password]", PASSWORD)
    page.click("button[type=submit], input[type=submit]")
    page.wait_for_url(f"{BASE}/")
    path = str(tmp_path_factory.mktemp("e2e") / "state.json")
    ctx.storage_state(path=path)
    ctx.close()
    return path


@pytest.fixture
def signed_in(browser, auth_state):
    ctx = browser.new_context(storage_state=auth_state)
    page = ctx.new_page()
    yield page
    ctx.close()


def test_login_rejects_bad_password(page):
    page.goto(f"{BASE}/login")
    page.fill("input[name=username]", USER)
    page.fill("input[name=password]", "definitely-wrong")
    page.click("button[type=submit], input[type=submit]")
    assert "/login" in page.url
    assert page.locator("text=Invalid").count() > 0


def test_protected_page_redirects_to_login(page):
    page.goto(f"{BASE}/risk")
    assert "/login" in page.url


@pytest.mark.parametrize("path", PAGES)
def test_page_loads_without_js_errors(signed_in, path):
    page = signed_in
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: m.type == "error" and not BENIGN.search(m.text) and errors.append(m.text))
    resp = page.goto(f"{BASE}{path}", wait_until="networkidle")
    assert resp is not None and resp.status < 500, f"{path} -> {resp and resp.status}"
    page.wait_for_timeout(500)
    assert not errors, f"{path}: {errors}"


TRADE = {"idx": 0, "symbol": "SBIN", "side": "LONG", "strategy": "ORB", "entry": 800.0, "exit": 810.0, "pnl": 100.0,
         "reason": "TARGET", "exit_time": "2026-12-24T11:00:00"}


def test_a_note_that_was_not_saved_stays_on_the_page(signed_in):
    page, answers = signed_in, [(503, {"error": "The saved file is damaged"}), (200, None)]
    page.route("**/api/journal", lambda route: route.fulfill(json=[TRADE]))

    def save(route):
        status, body = answers.pop(0)
        sent = route.request.post_data_json
        route.fulfill(status=status, json=body or {"ok": True, "note": {k: sent[k] for k in ("notes", "lessons", "tags", "rating")}})

    page.route("**/api/journal/note", save)
    page.goto(f"{BASE}/journal")
    page.click(".journal-entry .journal-row")
    page.fill("#notes-0", "Bought too early")
    page.click("[data-save]")
    page.get_by_text("Not saved: The saved file is damaged").wait_for()
    assert page.input_value("#notes-0") == "Bought too early"
    page.click("[data-save]")
    page.get_by_text("Note saved").wait_for()
    assert page.locator("#notes-0").count() == 0 and page.locator(".journal-entry .tag-blue").count() == 1


def test_heatmap_groups_stocks_and_follows_the_period(signed_in):
    page = signed_in
    row = {"price": 100.0, "as_of": "2026-12-24", "change_pct": 1.0}
    page.route("**/api/heatmap?*", lambda route: route.fulfill(json=[
        {**row, "symbol": "SBIN", "ticker": "SBIN", "name": "State Bank", "sector": "Banks", "d1": 1.0, "w1": -4.0, "m1": 2.0},
        {**row, "symbol": "INFY", "ticker": "INFY", "name": "Infosys", "sector": "IT", "d1": -2.0, "w1": 3.0, "m1": None}]))
    page.goto(f"{BASE}/heatmap")
    page.locator(".hm-tile").first.wait_for()
    first = page.locator(".hm-tile b").first
    assert first.inner_text() == "SBIN" and page.locator(".hm-block").count() == 2
    page.click("#hmPeriod button[data-value=w1]")
    assert first.inner_text() == "INFY"
    page.click("#hmPeriod button[data-value=m1]")
    assert page.locator(".hm-tile").count() == 1 and "1 without a price" in page.inner_text("#hmSummary")


def test_an_unchanged_poll_is_answered_without_a_body(signed_in):
    page = signed_in
    page.goto(f"{BASE}/settings")
    sizes = page.evaluate("""async () => {
        for (let i = 0; i < 2; i++) await (await fetch('/api/strategies')).json();
        return performance.getEntriesByType('resource').filter(e => e.name.endsWith('/api/strategies')).map(e => [e.transferSize, e.encodedBodySize]);
    }""")
    first, second = sizes[-2:]
    assert second[0] < first[0] / 2 and second[1] == first[1], sizes      # headers only: the browser reused its copy


def test_logout_ends_the_session(signed_in):
    page = signed_in
    page.goto(f"{BASE}/logout")
    page.goto(f"{BASE}/")
    assert "/login" in page.url
