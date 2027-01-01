"""API contract: the documented route inventory matches the app, every page renders,
and every read endpoint answers without a server error while market data is fake."""

import os
import re

import pytest

pytestmark = [pytest.mark.api, pytest.mark.integration]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOC = os.path.join(ROOT, "docs", "API_REFERENCE.md")
ROW = re.compile(r"^\|\s*([A-Z, ]+?)\s*\|\s*`([^`]+)`\s*\|")
IGNORED_METHODS = {"HEAD", "OPTIONS"}


def _documented():
    routes = {}
    for line in open(DOC, encoding="utf-8"):
        m = ROW.match(line)
        if m:
            routes[m.group(2)] = {x.strip() for x in m.group(1).split(",")}
    return routes


def _actual(app):
    routes = {}
    for rule in app.url_map.iter_rules():
        if rule.endpoint == "static":
            continue
        routes.setdefault(rule.rule, set()).update(rule.methods - IGNORED_METHODS)
    return routes


def _url(rule):
    return re.sub(r"<(?:[^:>]+:)?([^>]+)>", lambda m: "RELIANCE" if "symbol" in m.group(1) else "qa-probe", rule)


def test_every_route_is_documented(app):
    missing = sorted(set(_actual(app)) - set(_documented()))
    assert not missing, f"routes missing from docs/API_REFERENCE.md: {missing}"


def test_every_documented_route_exists_with_its_methods(app):
    actual = _actual(app)
    problems = []
    for rule, methods in _documented().items():
        if rule not in actual:
            problems.append(f"{rule}: documented but not registered")
        elif not methods <= actual[rule]:
            problems.append(f"{rule}: documents {sorted(methods - actual[rule])} not served")
    assert not problems, "\n".join(problems)


def _get_rules(app, api):
    out = []
    for rule in app.url_map.iter_rules():
        if "GET" not in rule.methods or rule.endpoint in ("static", "logout"):
            continue
        if rule.rule.startswith("/api/") == api:
            out.append(rule.rule)
    return sorted(set(out))


def test_every_page_renders_for_an_admin(app, admin_client, fake_yf):
    broken = []
    for rule in _get_rules(app, api=False):
        resp = admin_client.get(_url(rule))
        body = resp.get_data(as_text=True)
        if resp.status_code >= 500 or "Traceback" in body or "jinja2.exceptions" in body:
            broken.append(f"{rule} -> {resp.status_code}")
        elif resp.status_code == 200 and resp.mimetype == "text/html":
            assert "</html>" in body.lower(), f"{rule} rendered a truncated page"
    assert not broken, "\n".join(broken)


def test_every_api_read_answers_json_without_server_errors(app, admin_client, fake_yf):
    broken = []
    for rule in _get_rules(app, api=True):
        resp = admin_client.get(_url(rule))
        if resp.status_code >= 500 and resp.status_code != 503:
            broken.append(f"{rule} -> {resp.status_code}")
        elif rule not in ("/api/metrics/prom",) and resp.status_code < 300 and resp.mimetype != "application/json" \
                and not rule.startswith("/api/export"):
            broken.append(f"{rule} -> {resp.mimetype} (expected JSON)")
    assert not broken, "\n".join(broken)


def test_unknown_api_path_returns_json_404(admin_client):
    resp = admin_client.get("/api/does-not-exist")
    assert resp.status_code == 404 and resp.get_json() == {"error": "Not found"}


def test_health_contract(client):
    body = client.get("/api/health").get_json()
    assert body["status"] == "healthy"
    assert body["mode"] == "paper"
    assert {"engine", "timestamp"} <= set(body)


def test_json_never_contains_nan(app):
    with app.test_request_context():
        from flask import jsonify

        text = jsonify({"a": float("nan"), "b": [float("inf")]}).get_data(as_text=True)
    assert "NaN" not in text and "Infinity" not in text


def test_every_request_gets_a_request_id(client):
    assert client.get("/api/health").headers.get("X-Request-ID")
    assert client.get("/api/health", headers={"X-Request-ID": "abc"}).headers["X-Request-ID"] == "abc"
