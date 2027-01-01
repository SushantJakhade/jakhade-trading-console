"""Regression tests for the security findings of the sj-v2-platform-fixes release review.

Each test reproduces a finding that was fixed (journal XSS, fail-open admin
bootstrap, lockout bypass, alert validation, compose exposure, CSP, postback
secret in nginx logs) or guards behaviour that was already correct.
"""

import os
import re
import subprocess
import sys

import pytest

import json_store

pytestmark = [pytest.mark.security, pytest.mark.integration]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _read(*parts):
    with open(os.path.join(ROOT, *parts)) as f:
        return f.read()


# ── Fixed findings ─────────────────────────────────────

def test_journal_tags_from_a_normal_user_are_not_stored_as_markup(user_client, monkeypatch, tmp_path):
    import dashboard

    monkeypatch.setattr(dashboard, "_journal_file", str(tmp_path / "trade_journal.json"))
    monkeypatch.setattr(dashboard, "_account_trades", lambda: ([{"symbol": "SBIN"}, {"symbol": "ITC"}], 1000))
    payload = "<img src=x onerror=alert(document.cookie)>"
    resp = user_client.post("/api/journal/note", json={"trade_idx": 0, "notes": "n", "tags": [payload]})
    assert resp.status_code == 200
    stored = json_store.read(dashboard._journal_file, [])[0]["tags"]
    assert all("<" not in str(t) and "'" not in str(t) for t in stored), stored


def test_journal_template_escapes_tags_before_innerhtml():
    src = _read("templates", "journal.html")
    assert "${tag}" not in src and "'${tag}'" not in src


def test_lockout_cannot_be_bypassed_by_changing_username_case(app, credentials):
    import dashboard
    import security

    name, password = credentials["user"]
    c = app.test_client()
    for _ in range(security.LOCKOUT_THRESHOLD):
        dashboard.limiter._buckets.clear()
        c.post("/login", data={"username": name, "password": "wrong-password"})
    dashboard.limiter._buckets.clear()
    resp = c.post("/login", data={"username": name.upper(), "password": password})
    assert resp.status_code == 429, "locked account accepted a login under another case variant"


def test_default_admin_bootstrap_fails_closed_for_unrecognised_env(tmp_path):
    env = {**os.environ, "FLASK_ENV": "prod", "DEFAULT_ADMIN_PASSWORD": "", "JTC_DATA_DIR": str(tmp_path),
           "DHAN_CLIENT_ID": "", "DHAN_ACCESS_TOKEN": "", "TRADING_MODE": "paper"}
    proc = subprocess.run([sys.executable, "-c", "import auth; print(bool(auth._load_users()))"],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-500:]
    assert proc.stdout.strip().endswith("False"), "a default admin with a known password was created"


def test_price_alerts_validate_symbol_and_target(user_client, monkeypatch, tmp_path):
    import dashboard

    monkeypatch.setattr(dashboard.price_watcher, "filepath", str(tmp_path / "price_alerts.json"))
    bad_symbol = user_client.post("/api/alerts/price", json={"symbol": "<svg onload=x>", "target_price": 10})
    assert bad_symbol.status_code == 400
    bad_target = user_client.post("/api/alerts/price", json={"symbol": "INFY", "target_price": "abc"})
    assert bad_target.status_code == 400


def test_compose_does_not_publish_gunicorn_on_all_interfaces():
    compose = _read("docker-compose.yml")
    published = re.findall(r'-\s*"([^"]*5050[^"]*)"', compose)
    assert all(p.startswith("127.0.0.1:") for p in published), published


def test_content_security_policy_is_sent(admin_client):
    resp = admin_client.get("/")
    assert "Content-Security-Policy" in resp.headers or "Content-Security-Policy" in _read("nginx.conf")


def test_nginx_does_not_log_the_postback_secret():
    conf = _read("nginx.conf")
    assert re.search(r"location\s+\^?~?\s*/api/webhooks/dhan/[^{]*\{[^}]*access_log\s+off", conf)


# ── Behaviour that was already correct ────────────────

def test_login_clears_any_pre_existing_session(app, credentials):
    name, password = credentials["admin"]
    c = app.test_client()
    with c.session_transaction() as sess:
        sess["planted"] = "attacker-value"
        sess["_csrf_token"] = "attacker-csrf"
    assert c.post("/login", data={"username": name, "password": password}).status_code == 302
    with c.session_transaction() as sess:
        assert "planted" not in sess
        assert sess.get("_csrf_token") != "attacker-csrf"


@pytest.mark.parametrize("target", ["https://evil.example", "//evil.example", "/\\evil.example"])
def test_login_never_redirects_off_site(app, credentials, target):
    name, password = credentials["admin"]
    c = app.test_client()
    resp = c.post(f"/login?next={target}", data={"username": name, "password": password, "next": target})
    assert resp.status_code == 302
    assert resp.headers["Location"] in ("/", "http://localhost/")


def test_postback_secret_is_redacted_from_access_logs():
    import logger

    line = '127.0.0.1 - - "POST /api/webhooks/dhan/s3cr3t-value HTTP/1.1" 200'
    assert "s3cr3t-value" not in logger.redact_secrets(line)


def test_alert_dropdown_escapes_alert_text():
    """Alert dropdown text is escaped (base.html)."""
    src = _read("templates", "base.html")
    assert "${escHtml(a.title)}" in src and "${escHtml(a.message)}" in src
    assert "${a.title}" not in src and "${a.message}" not in src


def test_normal_user_cannot_manage_the_broker_or_users(user_client):
    assert user_client.get("/api/broker/dhan").status_code == 403
    assert user_client.post("/api/broker/dhan", json={}).status_code == 403
    assert user_client.delete("/api/broker/dhan").status_code == 403
    assert user_client.post("/api/admin/users", json={"username": "evil", "password": "Aa1!aaaaaaaa",
                                                      "role": "admin"}).status_code in (302, 401, 403)


# ── Hardening added with the fixes ─────────────────────

def test_csp_blocks_plugins_framing_and_foreign_connections(admin_client):
    csp = admin_client.get("/").headers["Content-Security-Policy"]
    for directive in ("object-src 'none'", "frame-ancestors 'self'", "connect-src 'self'", "base-uri 'self'"):
        assert directive in csp


def test_journal_rejects_bad_index_and_clamps_rating(user_client, monkeypatch, tmp_path):
    import dashboard

    monkeypatch.setattr(dashboard, "_journal_file", str(tmp_path / "trade_journal.json"))
    monkeypatch.setattr(dashboard, "_account_trades", lambda: ([{"symbol": "SBIN"}, {"symbol": "ITC"}], 1000))
    assert user_client.post("/api/journal/note", json={"trade_idx": "0"}).status_code == 400
    assert user_client.post("/api/journal/note", json={"trade_idx": -1}).status_code == 400
    ok = user_client.post("/api/journal/note", json={"trade_idx": 1, "rating": 99, "tags": "not-a-list"})
    assert ok.status_code == 200
    entry = json_store.read(dashboard._journal_file, [])[0]
    assert entry["rating"] == 5 and entry["tags"] == []


@pytest.mark.parametrize("path", ["/api/symbol/validate?symbol=<svg>", "/api/multiframe/%3Csvg%3E"])
def test_symbol_endpoints_reject_markup(admin_client, path):
    assert admin_client.get(path).status_code == 400


def test_password_change_locks_out_repeated_wrong_guesses(sign_in, credentials):
    import dashboard
    import security

    c = sign_in(credentials["user"][0])
    body = {"current_password": "wrong-guess", "new_password": "Brand-New-Passw0rd!",
            "confirm_password": "Brand-New-Passw0rd!"}
    codes = []
    for _ in range(security.LOCKOUT_THRESHOLD + 1):
        dashboard.limiter._buckets.clear()
        codes.append(c.post("/api/settings/password", json=body).status_code)
    assert codes[-1] == 429 and set(codes[:-1]) == {400}


def test_dev_bootstrap_uses_a_random_password_and_never_prints_it(tmp_path):
    env = {**os.environ, "FLASK_ENV": "development", "DEFAULT_ADMIN_PASSWORD": "", "JTC_DATA_DIR": str(tmp_path),
           "DHAN_CLIENT_ID": "", "DHAN_ACCESS_TOKEN": "", "TRADING_MODE": "paper"}
    proc = subprocess.run([sys.executable, "-c", "import auth; print(auth.authenticate('admin', 'admin123'))"],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-500:]
    assert proc.stdout.strip().endswith("None"), "admin123 still works"
    secret_file = tmp_path / ".dev_admin_password"
    password = secret_file.read_text().strip()
    assert password and password not in proc.stdout + proc.stderr
    assert oct(secret_file.stat().st_mode & 0o777) == "0o600"


def test_deployments_pin_production_and_loopback():
    compose = _read("docker-compose.yml")
    assert "FLASK_ENV: production" in compose and "TRADING_MODE: paper" in compose
    gunicorn = _read("gunicorn.conf.py")
    assert "os.environ.get('HOST', '127.0.0.1')" in gunicorn
    assert 'os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1")' in gunicorn
    assert "FLASK_ENV=production" in _read("jtc.service")


def test_broker_key_must_be_dedicated_in_production_but_old_records_still_decrypt(monkeypatch):
    import broker_connection as bc

    monkeypatch.setenv("FLASK_SECRET_KEY", "session-secret-for-this-test-only")
    monkeypatch.delenv("BROKER_ENCRYPTION_KEY", raising=False)
    legacy = bc.cipher().encrypt(b"old-record")
    monkeypatch.setenv("FLASK_ENV", "production")
    with pytest.raises(bc.ConnectionError):
        bc.cipher(for_write=True)
    monkeypatch.setenv("BROKER_ENCRYPTION_KEY", "dedicated-broker-key-for-this-test")
    assert bc.cipher().decrypt(legacy) == b"old-record"
    assert bc.cipher(for_write=True).decrypt(bc.cipher(for_write=True).encrypt(b"new")) == b"new"


def test_unknown_flask_env_is_production(monkeypatch):
    import paths

    for value, prod in (("production", True), ("prod", True), ("", True), ("Development", False), ("testing", False)):
        monkeypatch.setenv("FLASK_ENV", value)
        assert paths.is_production() is prod, value


def test_rate_limiter_memory_is_bounded():
    from middleware import RateLimiter

    rl = RateLimiter()
    rl._buckets = {f"ip{i}:x": {"tokens": 1.0, "last": 0.0} for i in range(RateLimiter.MAX_BUCKETS)}
    rl._prune(now=1000.0)
    assert len(rl._buckets) == 0
