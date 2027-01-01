"""Security gate: every route requires auth, admin routes require admin, state changes
require CSRF, credentials are encrypted at rest, and secrets stay out of the repo."""

import os
import re
import shutil
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.security, pytest.mark.integration]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Endpoints reachable without a session, and why.
PUBLIC_ENDPOINTS = {
    "login": "sign-in form",
    "logout": "clears the session",
    "favicon": "static icon",
    "page_asset": "CSS and JavaScript lifted out of templates; holds no request data (tests/api/test_page_assets.py)",
    "static": "static assets",
    "api_health": "load-balancer probe",
    "execution.dhan_postback": "authenticated by URL secret instead",
}
STATE_CHANGING = ("POST", "PUT", "PATCH", "DELETE")


def _url(rule):
    return re.sub(r"<(?:[^:>]+:)?([^>]+)>", lambda m: "RELIANCE" if "symbol" in m.group(1) else "qa-probe", rule.rule)


def _rules(app):
    return [r for r in app.url_map.iter_rules() if r.endpoint not in PUBLIC_ENDPOINTS]


def _denied(resp):
    if resp.status_code in (401, 403):
        return True
    return resp.status_code in (301, 302) and "/login" in resp.headers.get("Location", "")


def test_every_non_public_get_route_requires_a_session(app, client):
    leaks = []
    for rule in _rules(app):
        if "GET" in rule.methods:
            resp = client.get(_url(rule))
            if not _denied(resp):
                leaks.append(f"GET {rule.rule} -> {resp.status_code}")
    assert not leaks, "routes served without a session:\n" + "\n".join(leaks)


def test_every_state_changing_route_rejects_anonymous_requests(app, client):
    leaks = []
    for rule in app.url_map.iter_rules():
        if rule.endpoint == "execution.dhan_postback":
            continue
        for method in sorted(set(rule.methods) & set(STATE_CHANGING)):
            if rule.endpoint == "login":
                continue
            resp = client.open(_url(rule), method=method, json={})
            if not _denied(resp):
                leaks.append(f"{method} {rule.rule} -> {resp.status_code}")
    assert not leaks, "\n".join(leaks)


def test_state_changes_without_csrf_token_are_rejected(app, admin_client):
    admin_client.environ_base.pop("HTTP_X_CSRF_TOKEN", None)
    missing = []
    for rule in app.url_map.iter_rules():
        if rule.endpoint in ("login", "execution.dhan_postback"):
            continue
        for method in sorted(set(rule.methods) & set(STATE_CHANGING)):
            resp = admin_client.open(_url(rule), method=method, json={})
            if resp.status_code != 403:
                missing.append(f"{method} {rule.rule} -> {resp.status_code}")
    assert not missing, "state-changing routes without CSRF protection:\n" + "\n".join(missing)


def test_admin_api_endpoints_reject_normal_users(app, user_client):
    import dashboard

    allowed = []
    for rule in app.url_map.iter_rules():
        if rule.endpoint not in dashboard._ADMIN_API_ENDPOINTS:
            continue
        for method in sorted(rule.methods - {"HEAD", "OPTIONS"}):
            resp = user_client.open(_url(rule), method=method, json={})
            if resp.status_code != 403:
                allowed.append(f"{method} {rule.rule} -> {resp.status_code}")
    assert not allowed, "\n".join(allowed)


@pytest.mark.parametrize("path", ["/broker", "/control-room", "/api/broker/dhan"])
def test_broker_and_control_room_are_admin_only(user_client, path):
    assert _denied(user_client.get(path))


def test_metrics_scrape_needs_the_bearer_token(client):
    assert client.get("/api/metrics/prom").status_code == 401
    bad = client.get("/api/metrics/prom", headers={"Authorization": "Bearer wrong"})
    assert bad.status_code == 401
    ok = client.get("/api/metrics/prom", headers={"Authorization": f"Bearer {os.environ['METRICS_TOKEN']}"})
    assert ok.status_code == 200 and b"jtc_uptime_seconds" in ok.data


# ── Login, lockout, sessions ───────────────────────────

def test_bad_password_is_rejected_and_good_one_signs_in(app, credentials):
    ADMIN = credentials["admin"]
    c = app.test_client()
    assert c.post("/login", data={"username": ADMIN[0], "password": "nope"}).status_code == 401
    ok = c.post("/login", data={"username": ADMIN[0], "password": ADMIN[1]})
    assert ok.status_code == 302 and ok.headers["Location"].endswith("/")
    assert c.get("/api/metrics").status_code == 200


def test_account_locks_after_repeated_failures(app, credentials):
    import dashboard
    import security

    USER = credentials["user"]
    c = app.test_client()
    for _ in range(security.LOCKOUT_THRESHOLD):
        dashboard.limiter._buckets.clear()
        c.post("/login", data={"username": USER[0], "password": "wrong-password"})
    dashboard.limiter._buckets.clear()
    locked = c.post("/login", data={"username": USER[0], "password": USER[1]})
    assert locked.status_code == 429


def test_login_is_rate_limited(app):
    c = app.test_client()
    codes = [c.post("/login", data={"username": f"nobody{i}", "password": "x"}).status_code for i in range(15)]
    assert 429 in codes


def test_password_change_invalidates_old_sessions(sign_in):
    import auth

    if auth.get_user("qa_rotate") is None:
        auth.create_user("qa_rotate", "Rotate-Passw0rd!", role="user")
    old = sign_in("qa_rotate")
    assert old.get("/api/metrics").status_code == 200
    auth.update_user_password("qa_rotate", "Rotate-Passw0rd-2!")
    assert old.get("/api/metrics").status_code in (401, 302)


def test_session_cookie_flags(app):
    assert app.config["SESSION_COOKIE_HTTPONLY"] is True
    assert app.config["SESSION_COOKIE_SAMESITE"] in ("Lax", "Strict")


def test_security_headers_are_set(client):
    h = client.get("/api/health").headers
    assert h["X-Content-Type-Options"] == "nosniff"
    assert h["X-Frame-Options"] in ("SAMEORIGIN", "DENY")
    assert "Referrer-Policy" in h


def test_production_refuses_to_start_without_a_secret(tmp_path):
    env = {**os.environ, "FLASK_ENV": "production", "FLASK_SECRET_KEY": "", "JTC_DATA_DIR": str(tmp_path)}
    proc = subprocess.run([sys.executable, "-c", "import dashboard"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert "FLASK_SECRET_KEY" in proc.stderr


# ── Broker credentials and postbacks ───────────────────

def test_broker_token_is_encrypted_at_rest(admin_client, monkeypatch):
    import broker_connection
    import database

    token = "TOKEN-" + "x" * 40
    monkeypatch.setattr(broker_connection, "check_credentials", lambda c: {"tokenValidity": "ok"})
    resp = admin_client.post("/api/broker/dhan", json={"client_id": "1234567890", "access_token": token})
    assert resp.status_code == 200, resp.get_json()
    record = database.get_setting(broker_connection.SETTING)
    assert token not in str(record)
    assert broker_connection.stored_credentials(record)["access_token"] == token
    assert token not in admin_client.get("/api/broker/dhan").get_data(as_text=True)
    admin_client.delete("/api/broker/dhan")


@pytest.mark.parametrize("payload", [
    None, {}, {"client_id": "abc", "access_token": "x" * 20},
    {"client_id": "1234567890", "access_token": "short"},
    {"client_id": "1234567890", "access_token": "has spaces " * 3},
])
def test_invalid_broker_credentials_are_rejected_before_any_network_call(admin_client, payload):
    resp = admin_client.post("/api/broker/dhan", json=payload)
    assert resp.status_code == 400


@pytest.mark.parametrize("token", ["wrong", "", "pytest-postback-secret-012345678"])
def test_postback_with_wrong_token_is_indistinguishable_from_missing(client, token):
    resp = client.post(f"/api/webhooks/dhan/{token or 'x'}", json={"orderId": "1"})
    assert resp.status_code == 404


def test_postback_secret_is_compared_in_constant_time():
    src = open(os.path.join(ROOT, "execution_control.py")).read()
    assert "compare_digest" in src


# ── Input handling ─────────────────────────────────────

@pytest.mark.parametrize("probe", ["' OR 1=1--", "\"; DROP TABLE trades;--", "<script>alert(1)</script>",
                                   "../../etc/passwd", "%00", "A" * 5000])
def test_hostile_query_strings_never_cause_server_errors(admin_client, probe):
    for path in ("/api/symbols/search", "/api/symbol/validate"):
        resp = admin_client.get(path, query_string={"q": probe, "symbol": probe})
        assert resp.status_code < 500, f"{path} -> {resp.status_code}"
        assert b"<script>alert(1)</script>" not in resp.data or resp.mimetype == "application/json"


def test_templates_autoescape(app):
    from flask import render_template

    with app.test_request_context():
        rendered = render_template("error.html", error_code=400, error_message="<b>x</b>")
    assert "<b>x</b>" not in rendered and "&lt;b&gt;" in rendered


# ── Repository and image hygiene ───────────────────────

SECRET_FILES = re.compile(r"(^|/)(\.env|users\.json|.*\.db|paper_state.*\.json|.*\.log|backups/.*)$")


@pytest.mark.skipif(not shutil.which("git") or not os.path.isdir(os.path.join(ROOT, ".git")),
                    reason="needs a git checkout")
def test_no_runtime_state_or_secrets_tracked_in_git():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    tracked = [f for f in files if SECRET_FILES.search(f) and not f.endswith(".env.example")]
    assert not tracked, tracked


@pytest.mark.parametrize("pattern", [".env", "*.db", "users.json", "paper_state*.json"])
def test_dockerignore_excludes_secrets_and_state(pattern):
    lines = open(os.path.join(ROOT, ".dockerignore")).read().split()
    assert pattern in lines


def test_dockerfile_runs_as_non_root():
    src = open(os.path.join(ROOT, "Dockerfile")).read()
    users = re.findall(r"^USER\s+(\S+)", src, re.M)
    assert users and users[-1] not in ("root", "0")
