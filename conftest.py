"""Shared pytest harness: an isolated data directory, paper mode, and no live broker.

The environment is set at import time, before pytest imports any test module,
because importing `dashboard` creates the database in the data directory and
`paths.py` loads the code directory's `.env` (which holds real Dhan credentials;
load_dotenv never overrides variables that are already set).
"""

import os
import tempfile

import pytest

_DATA_DIR = tempfile.mkdtemp(prefix="jtc-test-data-")

os.environ["JTC_DATA_DIR"] = _DATA_DIR
os.environ["TRADING_MODE"] = "paper"
os.environ["FLASK_ENV"] = "testing"
for _blank in ("DHAN_CLIENT_ID", "DHAN_ACCESS_TOKEN", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
               "PANIC_SENTINEL_RSS_URLS",
               # Real model keys from .env must never reach a test: no test may spend or call out.
               "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "GEMINI_API_KEY", "GOOGLE_API_KEY",
               "AGENTS_PROVIDER", "AGENTS_MODEL"):
    os.environ[_blank] = ""
os.environ.setdefault("FLASK_SECRET_KEY", "pytest-only-secret-not-for-deployment")
os.environ.setdefault("DHAN_POSTBACK_SECRET", "pytest-postback-secret-0123456789")
os.environ.setdefault("METRICS_TOKEN", "pytest-metrics-token")
os.environ.setdefault("BROKER_ENCRYPTION_KEY", "pytest-broker-encryption-key-0123456789")
os.environ.setdefault("DEFAULT_ADMIN_PASSWORD", "Pytest-Admin-Pw-1!")

ADMIN = ("qa_admin", "QaAdmin-Passw0rd!")
USER = ("qa_user", "QaUser-Passw0rd!")


class LiveBrokerBlocked(RuntimeError):
    """Raised when a test reaches real broker code without mocking it."""


@pytest.fixture(autouse=True)
def no_live_broker(request, monkeypatch):
    """Hard safety net: no test may construct a real Dhan client or call api.dhan.co.

    Patch `dhan_client.DhanClient` in the test to use a fake. Mark a test
    `broker_sdk` only when it stubs the `dhanhq` module itself.
    """
    if request.node.get_closest_marker("broker_sdk") is None:
        import dhan_client

        def _blocked(self, *args, **kwargs):
            raise LiveBrokerBlocked("Real DhanClient constructed in a test; patch dhan_client.DhanClient")

        monkeypatch.setattr(dhan_client.DhanClient, "__init__", _blocked)

    import requests

    real_request = requests.Session.request

    def _guarded(self, method, url, *args, **kwargs):
        if "dhan.co" in str(url):
            raise LiveBrokerBlocked(f"HTTP call to Dhan in a test: {method} {url}")
        return real_request(self, method, url, *args, **kwargs)

    monkeypatch.setattr(requests.Session, "request", _guarded)
    yield
    assert os.environ.get("TRADING_MODE") == "paper", "a test switched TRADING_MODE away from paper"


@pytest.fixture(scope="session")
def data_dir():
    return _DATA_DIR


@pytest.fixture(scope="session")
def app():
    import dashboard

    dashboard.app.config.update(TESTING=True)
    _ensure_user(*ADMIN, role="admin")
    _ensure_user(*USER, role="user")
    return dashboard.app


def _ensure_user(username, password, role):
    import auth

    if auth.get_user(username) is None:
        auth.create_user(username, password, role=role)


@pytest.fixture(autouse=True)
def _reset_throttles():
    """Rate-limit buckets and lockout counters are process-global; isolate tests."""
    import sys

    yield
    dashboard = sys.modules.get("dashboard")
    if dashboard is not None:
        dashboard.limiter._buckets.clear()
    security = sys.modules.get("security")
    if security is not None:
        security.reset_lockouts()


def _signed_in(app, username):
    import auth
    import security

    client = app.test_client()
    user = auth.get_user(username)
    token = "pytest-csrf-token"
    with client.session_transaction() as sess:
        sess["user"] = user["username"]
        sess["role"] = user.get("role", "user")
        sess["sv"] = user.get("session_version", 0)
        sess[security._CSRF_KEY] = token
    client.environ_base["HTTP_X_CSRF_TOKEN"] = token
    return client


@pytest.fixture
def credentials():
    """{"admin": (username, password), "user": (username, password)} for the seeded accounts."""
    return {"admin": ADMIN, "user": USER}


@pytest.fixture
def sign_in(app):
    """sign_in(username) -> a test client with a session and CSRF header for that account."""
    return lambda username: _signed_in(app, username)


@pytest.fixture
def client(app):
    """Anonymous client."""
    return app.test_client()


@pytest.fixture
def admin_client(app):
    """Client signed in as an admin, sending a valid CSRF header."""
    return _signed_in(app, ADMIN[0])


@pytest.fixture
def user_client(app):
    """Client signed in as a non-admin user, sending a valid CSRF header."""
    return _signed_in(app, USER[0])


@pytest.fixture
def fresh_db(monkeypatch, tmp_path):
    """Point the SQLite layer at an empty per-test database."""
    import database

    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "trading_console.db"))
    return database.DB_PATH
