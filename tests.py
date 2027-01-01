"""
Comprehensive Test Suite for the Jakhade Trading Console
=========================================================
Uses Python's built-in unittest module.
Run:  python tests.py
"""

import unittest
import tempfile
import os
import json
import shutil
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from flask import Flask

# ---------------------------------------------------------------------------
# Synthetic price helpers
# ---------------------------------------------------------------------------

def _random_walk(start=100.0, n=200, seed=42):
    """Generate a synthetic random-walk price series."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(loc=0.0005, scale=0.02, size=n)
    prices = start * np.cumprod(1 + steps)
    return prices


def _ohlcv(n=200, seed=42):
    """Return (highs, lows, closes, volumes) arrays of length n."""
    closes = _random_walk(start=100.0, n=n, seed=seed)
    rng = np.random.default_rng(seed + 1)
    spreads = rng.uniform(0.5, 2.0, size=n)
    highs = closes + spreads
    lows = closes - spreads
    volumes = rng.uniform(10000, 500000, size=n)
    return highs, lows, closes, volumes


# ═══════════════════════════════════════════════════════════════════════════
# 1. TestIndicators
# ═══════════════════════════════════════════════════════════════════════════

class TestIndicators(unittest.TestCase):
    """Test all indicator functions from indicators.py."""

    @classmethod
    def setUpClass(cls):
        cls.n = 200
        cls.highs, cls.lows, cls.closes, cls.volumes = _ohlcv(n=cls.n)

    # -- RSI -----------------------------------------------------------------
    def test_rsi_range(self):
        from indicators import rsi
        vals = rsi(self.closes, period=14)
        self.assertEqual(len(vals), self.n)
        self.assertTrue(np.all(vals >= 0))
        self.assertTrue(np.all(vals <= 100))

    def test_rsi_short_input(self):
        from indicators import rsi
        short = np.array([100.0, 101.0, 99.0])
        vals = rsi(short, period=14)
        self.assertEqual(len(vals), len(short))

    # -- Bollinger Bands -----------------------------------------------------
    def test_bollinger_bands_ordering(self):
        from indicators import bollinger_bands
        bb = bollinger_bands(self.closes, period=20, std_dev=2.0)
        # After the warm-up period, upper > middle > lower
        for i in range(19, self.n):
            if not np.isnan(bb.upper[i]):
                self.assertGreaterEqual(bb.upper[i], bb.middle[i])
                self.assertGreaterEqual(bb.middle[i], bb.lower[i])

    def test_bollinger_bands_bandwidth_positive(self):
        from indicators import bollinger_bands
        bb = bollinger_bands(self.closes, period=20)
        for i in range(19, self.n):
            if not np.isnan(bb.bandwidth[i]):
                self.assertGreaterEqual(bb.bandwidth[i], 0)

    # -- MACD ----------------------------------------------------------------
    def test_macd_histogram_equals_diff(self):
        from indicators import macd
        m = macd(self.closes, fast=12, slow=26, signal_period=9)
        for i in range(self.n):
            if not np.isnan(m.macd_line[i]) and not np.isnan(m.signal_line[i]):
                expected = m.macd_line[i] - m.signal_line[i]
                self.assertAlmostEqual(m.histogram[i], expected, places=8)

    def test_macd_lengths(self):
        from indicators import macd
        m = macd(self.closes)
        self.assertEqual(len(m.macd_line), self.n)
        self.assertEqual(len(m.signal_line), self.n)
        self.assertEqual(len(m.histogram), self.n)

    # -- ADX -----------------------------------------------------------------
    def test_adx_range(self):
        from indicators import adx
        result = adx(self.highs, self.lows, self.closes, period=14)
        self.assertEqual(len(result.adx), self.n)
        self.assertTrue(np.all(result.adx >= 0))
        self.assertTrue(np.all(result.adx <= 100))

    def test_adx_di_range(self):
        from indicators import adx
        result = adx(self.highs, self.lows, self.closes, period=14)
        self.assertTrue(np.all(result.plus_di >= 0))
        self.assertTrue(np.all(result.minus_di >= 0))

    # -- OBV -----------------------------------------------------------------
    def test_obv_length(self):
        from indicators import obv
        result = obv(self.closes, self.volumes)
        self.assertEqual(len(result), self.n)

    def test_obv_first_element(self):
        from indicators import obv
        result = obv(self.closes, self.volumes)
        self.assertAlmostEqual(result[0], self.volumes[0])

    # -- Stochastic ----------------------------------------------------------
    def test_stochastic_k_range(self):
        from indicators import stochastic
        result = stochastic(self.highs, self.lows, self.closes, k_period=14, d_period=3)
        self.assertEqual(len(result.k), self.n)
        self.assertTrue(np.all(result.k >= 0))
        self.assertTrue(np.all(result.k <= 100))

    def test_stochastic_d_range(self):
        from indicators import stochastic
        result = stochastic(self.highs, self.lows, self.closes, k_period=14, d_period=3)
        self.assertEqual(len(result.d), self.n)
        self.assertTrue(np.all(result.d >= 0))
        self.assertTrue(np.all(result.d <= 100))

    # -- EMA -----------------------------------------------------------------
    def test_ema_length(self):
        from indicators import ema
        result = ema(self.closes, period=20)
        self.assertEqual(len(result), self.n)

    def test_ema_nan_warmup(self):
        from indicators import ema
        result = ema(self.closes, period=20)
        # First 18 values should be NaN (period-1 warmup)
        self.assertTrue(np.all(np.isnan(result[:19])))
        self.assertFalse(np.isnan(result[19]))

    # -- ATR -----------------------------------------------------------------
    def test_atr_non_negative(self):
        from indicators import atr
        result = atr(self.highs, self.lows, self.closes, period=14)
        self.assertEqual(len(result), self.n)
        self.assertTrue(np.all(result >= 0))

    # -- SuperTrend ----------------------------------------------------------
    def test_supertrend_direction_values(self):
        from indicators import supertrend
        result = supertrend(self.highs, self.lows, self.closes, period=10, multiplier=3.0)
        self.assertEqual(len(result.values), self.n)
        self.assertEqual(len(result.direction), self.n)
        unique_dirs = set(result.direction)
        self.assertTrue(unique_dirs.issubset({1.0, -1.0}))

    # -- VWAP ----------------------------------------------------------------
    def test_vwap_length(self):
        from indicators import vwap
        result = vwap(self.highs, self.lows, self.closes, self.volumes)
        self.assertEqual(len(result), self.n)

    # -- Relative Volume -----------------------------------------------------
    def test_relative_volume_length(self):
        from indicators import relative_volume
        result = relative_volume(self.volumes, period=20)
        self.assertEqual(len(result), self.n)

    # -- RSI Divergence ------------------------------------------------------
    def test_rsi_divergence_returns_tuple(self):
        from indicators import rsi, detect_rsi_divergence
        rsi_vals = rsi(self.closes)
        bull, bear = detect_rsi_divergence(self.closes, rsi_vals, lookback=20)
        self.assertIsInstance(bull, bool)
        self.assertIsInstance(bear, bool)

    @staticmethod
    def _divergence_path():
        # Sharp drop to a deep-RSI low, a rebound, then a gentle slide to a
        # marginally lower close: a lower low in price with a higher RSI.
        return np.array(list(np.linspace(100, 105, 25)) + [103, 100, 97, 95]
                        + list(np.linspace(96, 99, 6)) + list(np.linspace(98.4, 94.8, 6)), float)

    def test_rsi_divergence_detects_bullish_and_bearish(self):
        # Regression: the window used to include the current bar, so a new
        # low (or high) relative to it was impossible and nothing ever fired.
        from indicators import rsi, detect_rsi_divergence
        closes = self._divergence_path()
        self.assertEqual(detect_rsi_divergence(closes, rsi(closes), lookback=20), (True, False))
        mirrored = 200 - closes
        self.assertEqual(detect_rsi_divergence(mirrored, rsi(mirrored), lookback=20), (False, True))

    def test_rsi_divergence_ignores_trends_without_divergence(self):
        from indicators import rsi, detect_rsi_divergence
        steady = 100 * 0.995 ** np.arange(60)
        accelerating = 100 - np.cumsum(np.linspace(0.05, 1.0, 60))
        for closes in (steady, accelerating):
            self.assertEqual(detect_rsi_divergence(closes, rsi(closes), lookback=20), (False, False))


# ═══════════════════════════════════════════════════════════════════════════
# 2. TestDatabase
# ═══════════════════════════════════════════════════════════════════════════

class TestDatabase(unittest.TestCase):
    """Test database.py operations using a temporary DB."""

    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.mkdtemp()
        cls._tmp_db = os.path.join(cls._tmpdir, "test.db")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

    def setUp(self):
        """Patch DB_PATH to use the temp DB and reinitialise."""
        import database
        self._orig_db = database.DB_PATH
        database.DB_PATH = Path(self._tmp_db)
        # Remove old DB so each test starts fresh
        if os.path.exists(self._tmp_db):
            os.remove(self._tmp_db)
        database.init_db()

    def tearDown(self):
        import database
        database.DB_PATH = self._orig_db

    # -- init_db -------------------------------------------------------------
    def test_init_db_creates_tables(self):
        import database
        import sqlite3
        conn = sqlite3.connect(str(database.DB_PATH))
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()]
        conn.close()
        for expected in ("trades", "journal_notes", "equity_snapshots",
                         "backtest_results", "user_settings",
                         "market_data_batches", "market_ohlcv", "audit_events",
                         "signal_decisions", "loss_autopsies", "news_panic_events"):
            self.assertIn(expected, tables)

    # -- save_trade / get_trades round-trip ----------------------------------
    def test_save_and_get_trades(self):
        import database
        trade = {
            "symbol": "RELIANCE",
            "side": "LONG",
            "strategy": "ORB",
            "entry_price": 2500.0,
            "exit_price": 2550.0,
            "quantity": 1,
            "pnl": 50.0,
            "status": "CLOSED",
        }
        tid = database.save_trade(trade)
        self.assertIsNotNone(tid)
        trades = database.get_trades()
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["symbol"], "RELIANCE")
        self.assertAlmostEqual(trades[0]["pnl"], 50.0)

    def test_save_trade_update(self):
        import database
        tid = database.save_trade({
            "symbol": "SBIN", "side": "LONG", "strategy": "MACD_X",
            "entry_price": 600.0, "status": "OPEN",
        })
        database.save_trade({
            "id": tid, "symbol": "SBIN", "side": "LONG", "strategy": "MACD_X",
            "entry_price": 600.0, "exit_price": 620.0, "pnl": 20.0,
            "status": "CLOSED",
        })
        trades = database.get_trades()
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["status"], "CLOSED")

    # -- journal notes -------------------------------------------------------
    def test_save_and_get_journal_notes(self):
        import database
        tid = database.save_trade({
            "symbol": "INFY", "side": "SHORT", "strategy": "BB_SQZ",
            "entry_price": 1500.0, "status": "CLOSED", "pnl": -10,
        })
        nid = database.save_journal_note(
            trade_id=tid, notes="Entered too early",
            lessons="Wait for confirmation", tags=["timing", "patience"],
            rating=2,
        )
        self.assertIsNotNone(nid)
        notes = database.get_journal_notes()
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]["notes"], "Entered too early")
        self.assertIn("timing", notes[0]["tags"])

    # -- settings ------------------------------------------------------------
    def test_get_set_setting(self):
        import database
        database.set_setting("theme", "dark")
        val = database.get_setting("theme")
        self.assertEqual(val, "dark")

    def test_get_setting_default(self):
        import database
        val = database.get_setting("nonexistent", default="fallback")
        self.assertEqual(val, "fallback")

    def test_set_setting_upsert(self):
        import database
        database.set_setting("mode", "paper")
        database.set_setting("mode", "live")
        self.assertEqual(database.get_setting("mode"), "live")

    def test_audit_events_are_bounded_and_exclude_payloads(self):
        import database
        event_id = database.save_audit_event({
            "request_id": "req-123",
            "actor": "admin",
            "method": "POST",
            "route": "/api/broker/dhan",
            "status_code": 200,
            "remote_addr": "127.0.0.1",
            "access_token": "must-not-be-stored",
        })
        self.assertGreater(event_id, 0)
        events = database.get_audit_events(limit=9999)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["request_id"], "req-123")
        self.assertNotIn("access_token", events[0])
        self.assertNotIn("must-not-be-stored", json.dumps(events))

    def test_save_and_get_market_ohlcv(self):
        import database
        batch_id = database.save_market_data_batch(
            symbol="RELIANCE",
            market_type="NSE",
            timeframe="1d",
            period_label="1mo",
            source="test",
            row_count=2,
            first_ts="2024-01-01T00:00:00",
            last_ts="2024-01-02T00:00:00",
            checksum="abc",
        )
        count = database.save_market_ohlcv(
            symbol="RELIANCE",
            market_type="NSE",
            timeframe="1d",
            rows=[
                {"ts": "2024-01-01T00:00:00", "open": 100, "high": 110, "low": 95, "close": 105, "volume": 1000},
                {"ts": "2024-01-02T00:00:00", "open": 105, "high": 115, "low": 100, "close": 112, "volume": 1200},
            ],
            source="test",
            batch_id=batch_id,
        )
        self.assertEqual(count, 2)
        latest_batch = database.get_latest_market_data_batch("RELIANCE", "1d", "test", "1mo")
        self.assertEqual(latest_batch["id"], batch_id)
        rows = database.get_market_ohlcv("RELIANCE", "1d", source="test", batch_id=batch_id)
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[-1]["close"], 112.0)

    # -- backtest results ----------------------------------------------------
    def test_save_and_get_backtests(self):
        import database
        bid = database.save_backtest(
            name="Test Run",
            config={"days": 30, "symbols": ["SBIN"]},
            stats={"total_trades": 10, "win_rate": 60.0, "sharpe": 1.5,
                   "max_drawdown": 5.0, "total_return_pct": 12.0},
            trades=[{"symbol": "SBIN", "pnl": 5}],
        )
        self.assertIsNotNone(bid)
        results = database.get_backtests()
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["name"], "Test Run")
        self.assertEqual(results[0]["total_trades"], 10)


# ═══════════════════════════════════════════════════════════════════════════
# 3. TestAuth
# ═══════════════════════════════════════════════════════════════════════════

class TestAuth(unittest.TestCase):
    """Test auth.py password hashing and user management."""

    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.mkdtemp()
        cls._tmp_users = os.path.join(cls._tmpdir, "users.json")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

    def setUp(self):
        """Point USERS_FILE to a temp location and start clean."""
        import auth
        self._orig_file = auth.USERS_FILE
        auth.USERS_FILE = self._tmp_users
        if os.path.exists(self._tmp_users):
            os.remove(self._tmp_users)

    def tearDown(self):
        import auth
        auth.USERS_FILE = self._orig_file

    # -- hash_password -------------------------------------------------------
    def test_hash_password_different_inputs(self):
        from auth import hash_password
        h1, s1 = hash_password("password1")
        h2, s2 = hash_password("password2")
        self.assertNotEqual(h1, h2)

    def test_hash_password_same_salt_deterministic(self):
        from auth import hash_password
        h1, _ = hash_password("test", salt="fixedsalt")
        h2, _ = hash_password("test", salt="fixedsalt")
        self.assertEqual(h1, h2)

    # -- verify_password -----------------------------------------------------
    def test_verify_password_correct(self):
        from auth import hash_password, verify_password
        hashed, salt = hash_password("secret")
        self.assertTrue(verify_password("secret", hashed, salt))

    def test_verify_password_wrong(self):
        from auth import hash_password, verify_password
        hashed, salt = hash_password("secret")
        self.assertFalse(verify_password("wrong", hashed, salt))

    def test_verify_password_legacy_sha256(self):
        from auth import verify_password
        salt = "fixedsalt"
        hashed = __import__("hashlib").sha256((salt + "secret").encode("utf-8")).hexdigest()
        self.assertTrue(verify_password("secret", hashed, salt, "sha256"))

    # -- create_user + authenticate round-trip -------------------------------
    def test_create_and_authenticate(self):
        from auth import create_user, authenticate
        create_user("testuser", "mypass", role="user")
        user = authenticate("testuser", "mypass")
        self.assertIsNotNone(user)
        self.assertEqual(user["username"], "testuser")
        self.assertEqual(user["role"], "user")

    def test_authenticate_normalizes_username_and_tracks_login(self):
        from auth import create_user, authenticate, _load_users
        create_user("mixed.user", "mypass", role="user")
        user = authenticate("MIXED.User", "mypass")
        self.assertEqual(user["username"], "mixed.user")
        self.assertIsNotNone(_load_users()["mixed.user"].get("last_login_at"))

    def test_authenticate_wrong_password(self):
        from auth import create_user, authenticate
        create_user("testuser2", "correct", role="user")
        user = authenticate("testuser2", "incorrect")
        self.assertIsNone(user)

    def test_authenticate_nonexistent_user(self):
        from auth import authenticate
        user = authenticate("ghost", "doesntmatter")
        self.assertIsNone(user)

    def test_create_user_duplicate_raises(self):
        from auth import create_user
        create_user("dupuser", "pass1")
        with self.assertRaises(ValueError):
            create_user("dupuser", "pass2")

    def test_create_user_stores_hash_scheme(self):
        from auth import create_user, _load_users
        create_user("schemeuser", "pass1")
        users = _load_users()
        self.assertEqual(users["schemeuser"]["hash_scheme"], "scrypt")

    def test_update_user_password_returns_public_user(self):
        from auth import create_user, update_user_password, authenticate
        create_user("resetuser", "oldpass", role="user")
        public = update_user_password("resetuser", "newpass")
        self.assertEqual(public["username"], "resetuser")
        self.assertIn("password_changed_at", public)
        self.assertNotIn("hashed_password", public)
        self.assertIsNotNone(authenticate("resetuser", "newpass"))

    def test_require_admin_uses_stored_role(self):
        from auth import create_user, require_admin

        app = Flask(__name__)
        app.secret_key = "test-secret"
        app.add_url_rule("/login", "login", lambda: "login")
        create_user("admin", "Str0ng!Passw0rd", role="admin")
        create_user("viewer", "Str0ng!Passw0rd", role="user")

        @require_admin
        def protected():
            return "ok"

        from flask import session
        with app.test_request_context("/admin"):
            session["user"] = "admin"
            session["role"] = "admin"
            self.assertEqual(protected(), "ok")
        with app.test_request_context("/admin"):
            # A stale admin role in the session does not outrank storage.
            session["user"] = "viewer"
            session["role"] = "admin"
            self.assertEqual(protected().status_code, 302)

    def test_password_change_signs_out_older_sessions(self):
        from auth import create_user, current_user, require_auth, update_user_password

        app = Flask(__name__)
        app.secret_key = "test-secret"
        app.add_url_rule("/login", "login", lambda: "login")
        create_user("trader", "Str0ng!Passw0rd", role="user")

        @require_auth
        def page():
            return "ok"

        from flask import session
        with app.test_request_context("/"):
            session["user"] = "trader"
            session["sv"] = 0
            self.assertEqual(page(), "ok")
            update_user_password("trader", "N3w!Passw0rd-x")
            self.assertIsNone(current_user())
            self.assertEqual(page().status_code, 302)


# ═══════════════════════════════════════════════════════════════════════════
# 4. TestAPI
# ═══════════════════════════════════════════════════════════════════════════

class TestAPI(unittest.TestCase):
    """Test Flask API endpoints using the test client."""

    @classmethod
    def setUpClass(cls):
        # Prepare a temp users file so auth module doesn't pollute real data
        cls._tmpdir = tempfile.mkdtemp()
        cls._tmp_users = os.path.join(cls._tmpdir, "users.json")
        import auth
        cls._orig_users_file = auth.USERS_FILE
        auth.USERS_FILE = cls._tmp_users
        # Create the admin user for login tests
        auth.create_user("admin", "admin123", role="admin")

        from dashboard import app
        app.config["TESTING"] = True
        app.config["SECRET_KEY"] = "test-secret"
        cls.app = app
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls):
        import auth
        auth.USERS_FILE = cls._orig_users_file
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

    def _auth_session(self):
        """Authenticated admin session + CSRF token."""
        with self.client.session_transaction() as s:
            s["user"] = "admin"
            s["role"] = "admin"
            s["_csrf_token"] = "test-csrf"

    def _csrf(self):
        return {"X-CSRF-Token": "test-csrf"}

    # -- Health check --------------------------------------------------------
    def test_health_returns_200(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "healthy")

    # -- Unauthenticated redirect -------------------------------------------
    def test_root_without_auth_redirects(self):
        # Clear any session
        with self.client.session_transaction() as s:
            s.clear()
        resp = self.client.get("/")
        self.assertIn(resp.status_code, (301, 302))

    def test_registered_apis_require_auth_but_health_and_404_remain_public(self):
        with self.client.session_transaction() as s:
            s.clear()
        resp = self.client.get("/api/strategies")
        self.assertEqual(resp.status_code, 401)
        self.assertEqual(resp.get_json()["error"], "Authentication required")
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertNotIn("Set-Cookie", health.headers)
        self.assertEqual(self.client.get("/api/does-not-exist").status_code, 404)

    def test_prometheus_metrics_accept_dedicated_bearer_token(self):
        with self.client.session_transaction() as s:
            s.clear()
        self.assertEqual(self.client.get("/api/metrics/prom").status_code, 401)
        with patch.dict(os.environ, {"METRICS_TOKEN": "metrics-secret"}):
            response = self.client.get(
                "/api/metrics/prom",
                headers={"Authorization": "Bearer metrics-secret"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn("jtc_uptime_seconds", response.get_data(as_text=True))

    def test_admin_mutation_uses_stored_role_and_is_audited(self):
        with self.client.session_transaction() as s:
            s["user"] = "reader"
            s["role"] = "admin"
            s["_csrf_token"] = "test-csrf"
        with patch("dashboard.get_user", return_value={"username": "reader", "role": "user"}):
            denied = self.client.post(
                "/api/strategy/toggle",
                json={"strategy": "ORB", "enabled": False},
                headers=self._csrf(),
            )
        self.assertEqual(denied.status_code, 403)

        self._auth_session()
        with patch("dashboard.save_audit_event") as save:
            allowed = self.client.post(
                "/api/strategy/toggle",
                json={"strategy": "ORB", "enabled": True},
                headers={**self._csrf(), "X-Request-ID": "audit-request"},
            )
        self.assertEqual(allowed.status_code, 200)
        event = save.call_args.args[0]
        self.assertEqual(event["actor"], "admin")
        self.assertEqual(event["route"], "/api/strategy/toggle")
        self.assertEqual(event["request_id"], "audit-request")

    # -- Login page ----------------------------------------------------------
    def test_login_page_returns_200(self):
        resp = self.client.get("/login")
        self.assertEqual(resp.status_code, 200)

    def test_login_valid_creds_redirects(self):
        resp = self.client.post("/login", data={
            "username": "admin", "password": "admin123"
        }, follow_redirects=False)
        self.assertIn(resp.status_code, (301, 302))

    def test_login_invalid_creds_shows_error(self):
        resp = self.client.post("/login", data={
            "username": "admin", "password": "wrongpass"
        })
        self.assertEqual(resp.status_code, 401)

    def test_change_password_enforces_policy(self):
        self._auth_session()
        resp = self.client.post(
            "/api/settings/password",
            json={
                "current_password": "admin123",
                "new_password": "short",
                "confirm_password": "short",
            },
            headers=self._csrf(),
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Password policy failed", resp.get_json()["error"])

    def test_admin_can_create_list_and_reset_user(self):
        self._auth_session()
        strong = "UserPass9!safe"
        resp = self.client.post("/api/admin/users", json={
            "username": "analyst_one", "password": strong, "role": "user"
        }, headers=self._csrf())
        self.assertEqual(resp.status_code, 201)
        self.assertEqual(resp.get_json()["user"], {"username": "analyst_one", "role": "user"})
        listing = self.client.get("/api/admin/users")
        self.assertEqual(listing.status_code, 200)
        self.assertIn("analyst_one", [u["username"] for u in listing.get_json()["users"]])
        self.assertNotIn("hashed_password", listing.get_data(as_text=True))
        reset = self.client.post("/api/admin/users/analyst_one/password", json={
            "password": "ResetPass9!safe"
        }, headers=self._csrf())
        self.assertEqual(reset.status_code, 200)
        from auth import authenticate
        self.assertIsNotNone(authenticate("analyst_one", "ResetPass9!safe"))

    def test_user_management_rejects_weak_duplicate_and_non_admin(self):
        self._auth_session()
        headers = self._csrf()
        weak = self.client.post("/api/admin/users", json={"username": "weakuser", "password": "short"}, headers=headers)
        self.assertEqual(weak.status_code, 400)
        created = self.client.post("/api/admin/users", json={"username": "reader", "password": "ReaderPass9!"}, headers=headers)
        self.assertEqual(created.status_code, 201)
        duplicate = self.client.post("/api/admin/users", json={"username": "reader", "password": "ReaderPass9!"}, headers=headers)
        self.assertEqual(duplicate.status_code, 409)
        with self.client.session_transaction() as s:
            s["user"] = "reader"
            s["role"] = "admin"  # stale client-controlled role must not grant access
        denied = self.client.get("/api/admin/users")
        self.assertEqual(denied.status_code, 403)
        self.assertEqual(denied.get_json()["error"], "Administrator access required")

    # -- Authenticated page routes -------------------------------------------
    def test_dashboard_authed(self):
        self._auth_session()
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)

    def test_backtest_page_authed(self):
        self._auth_session()
        resp = self.client.get("/backtest")
        self.assertEqual(resp.status_code, 200)

    def test_strategies_page_authed(self):
        self._auth_session()
        resp = self.client.get("/strategies")
        self.assertEqual(resp.status_code, 200)

    def test_journal_page_authed(self):
        self._auth_session()
        resp = self.client.get("/journal")
        self.assertEqual(resp.status_code, 200)

    def test_analytics_page_authed(self):
        self._auth_session()
        resp = self.client.get("/analytics")
        self.assertEqual(resp.status_code, 200)

    def test_scanner_page_authed(self):
        self._auth_session()
        resp = self.client.get("/scanner")
        self.assertEqual(resp.status_code, 200)

    def test_report_has_dashboard_return_action(self):
        self._auth_session()
        resp = self.client.get("/report")
        self.assertEqual(resp.status_code, 200)
        page = resp.get_data(as_text=True)
        self.assertIn('href="/"', page)
        self.assertIn("Back to dashboard", page)
        self.assertIn(".report-actions { display: none; }", page)

    def test_report_escapes_trade_fields(self):
        from reports import html_report
        page = html_report([{
            "symbol": "<script>alert(1)</script>",
            "strategy": "TEST",
            "side": "LONG",
            "pnl": -1,
        }])
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", page)

    # -- API: analytics summary ----------------------------------------------
    def test_analytics_summary_returns_data(self):
        self._auth_session()
        resp = self.client.get("/api/analytics/summary")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        # Either real figures or an explicit empty state, never a 404.
        self.assertTrue(data.get("empty") or "total_pnl" in data)

    def test_news_panic_api_requires_auth_and_returns_regime(self):
        self.assertEqual(self.app.test_client().get("/api/risk/news-panic").status_code, 401)
        self._auth_session()
        resp = self.client.get("/api/risk/news-panic")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(resp.get_json()["level"], ("NORMAL", "WATCH", "CAUTION", "PANIC"))

    # -- API: market overview ------------------------------------------------
    def test_market_overview_returns_data(self):
        self._auth_session()
        resp = self.client.get("/api/market/overview")
        # 200 or 500 if external dependency unavailable
        self.assertIn(resp.status_code, (200, 500))

    # -- API: journal --------------------------------------------------------
    def test_journal_api_returns_list(self):
        self._auth_session()
        resp = self.client.get("/api/journal")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIsInstance(data, list)

    # -- API: strategies list ------------------------------------------------
    def test_strategies_api_returns_list(self):
        self._auth_session()
        resp = self.client.get("/api/strategies")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIsInstance(data, list)
        self.assertGreater(len(data), 0)
        self.assertIn("SJ_ALGO", [item["id"] for item in data])

    def test_evolution_memory_api_is_authenticated_and_structured(self):
        self._auth_session()
        response = self.client.get("/api/evolution/memory?limit=5")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            {"summary", "cause_counts", "decisions", "autopsies", "paper_only"},
            set(response.get_json()),
        )

    # -- API: strategy toggle ------------------------------------------------
    def test_strategy_toggle(self):
        self._auth_session()
        resp = self.client.post("/api/strategy/toggle",
                                json={"strategy": "ORB", "enabled": False},
                                headers=self._csrf())
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertFalse(data["enabled"])
        self.assertIn("ORB", data["disabled"])

    def test_sj_toggle_gates_sj_ideas(self):
        self._auth_session()
        with patch("dashboard._disabled_strategies", {"SJ_ALGO"}):
            response = self.client.get("/api/sj/ideas")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertFalse(payload["enabled"])
        self.assertEqual(payload["ideas"], [])

    # -- API: 404 on unknown route -------------------------------------------
    def test_api_404(self):
        resp = self.client.get("/api/does-not-exist")
        self.assertEqual(resp.status_code, 404)


# ═══════════════════════════════════════════════════════════════════════════
# 5. TestMonteCarlo
# ═══════════════════════════════════════════════════════════════════════════

class TestMonteCarlo(unittest.TestCase):
    """Test monte_carlo.py simulation functions."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(123)
        # Mix of wins and losses
        cls.sample_pnls = list(rng.normal(loc=2.0, scale=10.0, size=50))

    # -- run_monte_carlo expected keys ---------------------------------------
    def test_run_monte_carlo_keys(self):
        from monte_carlo import run_monte_carlo
        result = run_monte_carlo(self.sample_pnls, initial_capital=1000,
                                 num_simulations=100, seed=1)
        expected_keys = [
            "num_simulations", "initial_capital", "return_percentiles",
            "capital_percentiles", "drawdown_percentiles",
            "expected_return_pct", "prob_profit_pct", "risk_of_ruin_pct",
            "equity_curves", "histogram", "dd_histogram",
        ]
        for key in expected_keys:
            self.assertIn(key, result, f"Missing key: {key}")

    # -- prob_profit_pct in range -------------------------------------------
    def test_prob_profit_in_range(self):
        from monte_carlo import run_monte_carlo
        result = run_monte_carlo(self.sample_pnls, initial_capital=1000,
                                 num_simulations=200, seed=2)
        self.assertGreaterEqual(result["prob_profit_pct"], 0)
        self.assertLessEqual(result["prob_profit_pct"], 100)

    # -- equity_curves count -------------------------------------------------
    def test_equity_curves_max_50(self):
        from monte_carlo import run_monte_carlo
        result = run_monte_carlo(self.sample_pnls, initial_capital=1000,
                                 num_simulations=200, seed=3)
        self.assertLessEqual(len(result["equity_curves"]), 50)

    # -- too few trades returns error ----------------------------------------
    def test_too_few_trades_error(self):
        from monte_carlo import run_monte_carlo
        result = run_monte_carlo([1.0, 2.0], initial_capital=1000)
        self.assertIn("error", result)

    # -- run_walk_forward ----------------------------------------------------
    def test_walk_forward_basic(self):
        from monte_carlo import run_walk_forward
        trades = [{"pnl": p} for p in self.sample_pnls]
        result = run_walk_forward(trades, initial_capital=1000, num_folds=3)
        self.assertIn("folds", result)
        self.assertIn("avg_consistency_pct", result)
        self.assertIsInstance(result["folds"], list)
        self.assertGreater(len(result["folds"]), 0)

    def test_walk_forward_steady_edge_is_fully_consistent(self):
        from monte_carlo import run_walk_forward
        result = run_walk_forward([{"pnl": 10.0}] * 50, initial_capital=1000)
        self.assertEqual([f["consistency"] for f in result["folds"]], [100.0] * 5)
        self.assertTrue(result["robust"])

    def test_walk_forward_too_few_trades(self):
        from monte_carlo import run_walk_forward
        trades = [{"pnl": 5}] * 5
        result = run_walk_forward(trades, initial_capital=1000)
        self.assertIn("error", result)

    # -- deterministic with seed ---------------------------------------------
    def test_monte_carlo_deterministic(self):
        from monte_carlo import run_monte_carlo
        r1 = run_monte_carlo(self.sample_pnls, seed=99, num_simulations=50)
        r2 = run_monte_carlo(self.sample_pnls, seed=99, num_simulations=50)
        self.assertEqual(r1["expected_return_pct"], r2["expected_return_pct"])
        self.assertEqual(r1["prob_profit_pct"], r2["prob_profit_pct"])


class TestEvolution(unittest.TestCase):
    """Test self-evolution policy generation and signal gating."""

    def setUp(self):
        import database
        self._temp = tempfile.TemporaryDirectory()
        self._orig_db = database.DB_PATH
        database.DB_PATH = Path(self._temp.name) / "evolution.db"
        database.init_db()

    def tearDown(self):
        import database
        database.DB_PATH = self._orig_db
        self._temp.cleanup()

    def test_analyze_trades_builds_guarded_policy(self):
        from evolution import analyze_trades, build_learning_plan
        trades = [
            {"strategy": "ORB", "symbol": "A", "pnl": 100, "reason": "TARGET_1"},
            {"strategy": "ORB", "symbol": "B", "pnl": 80, "reason": "TARGET_1"},
            {"strategy": "ORB", "symbol": "C", "pnl": -30, "reason": "STOP_LOSS"},
            {"strategy": "SCALP", "symbol": "A", "pnl": -100, "reason": "STOP_LOSS"},
            {"strategy": "SCALP", "symbol": "A", "pnl": -90, "reason": "STOP_LOSS"},
            {"strategy": "SCALP", "symbol": "A", "pnl": -70, "reason": "STOP_LOSS"},
        ]
        report = analyze_trades(trades)
        self.assertTrue(report["sample"]["enough_data"])
        self.assertIn(report["strategies"]["ORB"]["action"], ("promote", "keep"))
        self.assertIn(report["strategies"]["SCALP"]["action"], ("tighten", "quarantine"))
        self.assertTrue(report["policy"]["paper_only"])
        plan = build_learning_plan(report, report["policy"])
        self.assertFalse(plan["live_execution_allowed"])
        self.assertEqual(plan["phase"], "loss_containment")
        self.assertEqual(plan["queue"][0]["strategy"], "SCALP")
        self.assertIn("Evidence", "Evidence: " + plan["queue"][0]["evidence_required"])

    def test_decision_for_signal_is_paper_only(self):
        from evolution import decision_for_signal
        from strategies import Signal, StrategyName, Side
        signal = Signal(
            strategy=StrategyName.SCALPING,
            side=Side.LONG,
            symbol="A",
            entry_price=100,
            stop_loss=95,
            target_1=105,
            target_2=110,
            confidence=0.55,
            reason="test",
        )
        policy = {
            "enabled": True,
            "paper_only": True,
            "strategies": {"SCALP": {"enabled": False, "confidence_floor": 0.7, "size_multiplier": 0.5}},
        }
        self.assertFalse(decision_for_signal(signal, "paper", policy)["allowed"])
        self.assertTrue(decision_for_signal(signal, "live", policy)["allowed"])

    def test_position_multiplier_does_not_corrupt_signal_confidence(self):
        from evolution import decision_for_signal
        from strategies import Signal, StrategyName, Side
        signal = Signal(
            strategy=StrategyName.SCALPING, side=Side.LONG, symbol="SBIN",
            entry_price=100, stop_loss=95, target_1=105, target_2=110,
            confidence=0.75, reason="test",
        )
        policy = {"enabled": True, "paper_only": True, "strategies": {
            "SCALP": {"enabled": True, "confidence_floor": 0.60,
                      "size_multiplier": 0.40,
                      "symbol_rules": {"SBIN": {"size_multiplier": 0.50}}},
        }}
        decision = decision_for_signal(signal, "paper", policy)
        self.assertTrue(decision["allowed"])
        self.assertEqual(decision["confidence"], 0.75)
        self.assertAlmostEqual(decision["size_multiplier"], 0.20)

    def test_continuous_policy_updates_then_rolls_back_after_losses(self):
        import evolution
        winning = [
            {"strategy": "MOM_BRK", "symbol": "SBIN", "pnl": 10,
             "reason": "TARGET", "sequence": i}
            for i in range(20)
        ]
        with patch.dict(os.environ, {
            "EVOLUTION_AUTO_ENABLED": "true",
            "EVOLUTION_ROLLBACK_TRADES": "5",
        }):
            first = evolution.continuous_evolve(winning, force=True)
            self.assertEqual(first["continuous"]["status"], "updated")
            self.assertTrue(first["active_policy"]["enabled"])
            self.assertTrue(first["validation"]["MOM_BRK"]["passed"])
            self.assertEqual(first["learning_plan"]["phase"], "validation")
            self.assertTrue(first["learning_plan"]["queue"][0]["automatic"])

            losses = [
                {"strategy": "MOM_BRK", "symbol": "SBIN", "pnl": -20,
                 "reason": "STOP_LOSS", "sequence": 20 + i}
                for i in range(5)
            ]
            second = evolution.continuous_evolve(winning + losses, force=True)
        self.assertEqual(second["continuous"]["status"], "rolled_back")
        self.assertFalse(second["active_policy"]["enabled"])
        self.assertIn("lost", second["active_policy"]["rollback_reason"].lower())

    def test_continuous_learning_never_activates_in_live_mode(self):
        import evolution
        trades = [{"strategy": "ORB", "symbol": "A", "pnl": 10}] * 20
        result = evolution.continuous_evolve(trades, trading_mode="live", force=True)
        self.assertEqual(result["continuous"]["status"], "blocked")
        self.assertFalse(result["active_policy"].get("enabled", False))

    def test_fresh_portfolio_restarts_old_evolution_epoch(self):
        import evolution
        from database import set_setting
        set_setting(evolution.SETTING_STATE, {
            "last_processed_trade_count": 29,
            "last_processed_shadow_count": 61,
            "cooldown_until_trade_count": 34,
            "active_since_trade_count": 24,
            "baseline_total_pnl": -26225,
        })
        with patch.dict(os.environ, {"EVOLUTION_AUTO_ENABLED": "true"}):
            reset = evolution.continuous_evolve([])
            state = reset["continuous"]
            self.assertEqual(state["last_action"], "portfolio_reset")
            self.assertEqual(state["last_processed_trade_count"], 0)
            self.assertEqual(state["cooldown_until_trade_count"], 0)

            fresh_trades = [
                {"strategy": "ORB", "symbol": "SBIN", "pnl": 10, "sequence": index}
                for index in range(5)
            ]
            learned = evolution.continuous_evolve(fresh_trades)
        self.assertEqual(learned["continuous"]["status"], "updated")
        self.assertTrue(learned["active_policy"]["enabled"])

    def test_scheduler_hot_reloads_changed_policy(self):
        import scheduler

        class Engine:
            trading_mode = "paper"

            def __init__(self):
                self.reloads = 0

            def get_trades(self):
                return [{"pnl": -1}]

            def reload_evolution_policy(self):
                self.reloads += 1

        engine = Engine()
        report = {"continuous": {"status": "updated", "reason": "test"}}
        with patch("evolution.continuous_evolve", return_value=report) as evolve:
            self.assertIs(scheduler._run_continuous_evolution(engine), report)
        evolve.assert_called_once_with(engine.get_trades(), trading_mode="paper")
        self.assertEqual(engine.reloads, 1)


class TestDecisionMemory(unittest.TestCase):
    """Test paper-only candidate paths and explainable loss autopsies."""

    def setUp(self):
        import database
        self._temp = tempfile.TemporaryDirectory()
        self._orig_db = database.DB_PATH
        database.DB_PATH = Path(self._temp.name) / "memory.db"
        database.init_db()

    def tearDown(self):
        import database
        database.DB_PATH = self._orig_db
        self._temp.cleanup()

    @staticmethod
    def signal(side="LONG"):
        from strategies import Signal, StrategyName, Side
        return Signal(
            strategy=StrategyName.MOMENTUM_BREAKOUT,
            side=Side.LONG if side == "LONG" else Side.SHORT,
            symbol="SBIN", entry_price=100, stop_loss=95 if side == "LONG" else 105,
            target_1=105 if side == "LONG" else 95,
            target_2=110 if side == "LONG" else 90,
            confidence=0.75, reason="test candidate",
        )

    def test_candidate_is_idempotent_and_decision_can_be_refined(self):
        import decision_memory
        signal = self.signal()
        first = decision_memory.record_candidate(
            signal, "2026-01-01T09:15:00", "not_selected", "ranked second"
        )
        second = decision_memory.record_candidate(
            signal, "2026-01-01T09:15:00", "taken", "opened"
        )
        snapshot = decision_memory.memory_snapshot()
        self.assertEqual(first, second)
        self.assertEqual(snapshot["summary"]["total"], 1)
        self.assertEqual(snapshot["decisions"][0]["decision"], "taken")

    def test_engine_memory_helpers_are_inert_in_live_mode(self):
        from paper_trader import PaperTradingEngine
        engine = PaperTradingEngine.__new__(PaperTradingEngine)
        engine.trading_mode = "live"
        engine._evolution_policy = {"enabled": False}
        engine._current_data = {"SBIN": {
            "last_price": 100, "highs": [101], "lows": [99],
            "last_timestamp": "bar-1",
        }}
        with patch("decision_memory.record_candidate") as record, \
                patch("decision_memory.observe_prices") as observe:
            self.assertIsNone(engine._remember_candidate(self.signal(), "bar-1", "taken"))
            engine._observe_counterfactual_paths()
        record.assert_not_called()
        observe.assert_not_called()

    def test_shadow_path_advances_once_per_candle_and_completes(self):
        import decision_memory
        decision_memory.record_candidate(
            self.signal(), "bar-0", "policy_blocked", "quarantined", horizon_bars=2
        )
        first = decision_memory.observe_prices(
            {"SBIN": {"close": 102, "high": 103, "low": 99}}, "bar-1"
        )
        duplicate = decision_memory.observe_prices(
            {"SBIN": {"close": 102, "high": 103, "low": 99}}, "bar-1"
        )
        second = decision_memory.observe_prices(
            {"SBIN": {"close": 104, "high": 106, "low": 101}}, "bar-2"
        )
        item = decision_memory.memory_snapshot()["decisions"][0]
        self.assertEqual(first, {"observed": 1, "completed": 0})
        self.assertEqual(duplicate, {"observed": 0, "completed": 0})
        self.assertEqual(second, {"observed": 1, "completed": 1})
        self.assertEqual(item["outcome"], "profit")
        self.assertAlmostEqual(item["mfe_pct"], 6.0)
        self.assertAlmostEqual(item["mae_pct"], -1.0)
        self.assertAlmostEqual(item["counterfactual_pnl_pct"], 4.0)

    def test_short_path_uses_direction_adjusted_excursions(self):
        import decision_memory
        decision_memory.record_candidate(self.signal("SHORT"), "bar-0", "not_selected")
        decision_memory.observe_prices(
            {"SBIN": {"close": 97, "high": 102, "low": 94}}, "bar-1"
        )
        item = decision_memory.memory_snapshot()["decisions"][0]
        self.assertAlmostEqual(item["mfe_pct"], 6.0)
        self.assertAlmostEqual(item["mae_pct"], -2.0)

    def test_profitable_rejected_signals_create_guarded_probation_evidence(self):
        import decision_memory
        import evolution
        for index in range(5):
            decision_memory.record_candidate(
                self.signal(), f"bar-{index}", "policy_blocked",
                "quarantined", horizon_bars=1,
            )
        decision_memory.observe_prices(
            {"SBIN": {"close": 101, "high": 102, "low": 99.5}}, "bar-final"
        )
        shadow = decision_memory.counterfactual_strategy_evidence()
        self.assertEqual(shadow["MOM_BRK"]["samples"], 5)
        self.assertEqual(shadow["MOM_BRK"]["win_rate_pct"], 100.0)

        losing_trades = [
            {"strategy": "MOM_BRK", "symbol": "SBIN", "pnl": -10,
             "reason": "STOP_LOSS"}
            for _ in range(3)
        ]
        report = evolution.analyze_trades(losing_trades)
        report["counterfactual_evidence"] = shadow
        policy, _ = evolution._continuous_policy(losing_trades, report)
        rule = policy["strategies"]["MOM_BRK"]
        self.assertEqual(rule["action"], "probation")
        self.assertTrue(rule["enabled"])
        self.assertEqual(rule["size_multiplier"], 0.25)

    def test_loss_autopsy_is_idempotent_and_uses_excursion_evidence(self):
        import decision_memory
        loss = {
            "symbol": "SBIN", "strategy": "ORB", "side": "LONG",
            "entry": 100, "exit": 95, "stop_loss": 95, "quantity": 10,
            "pnl": -50, "reason": "STOP_LOSS", "entry_time": "t1",
            "exit_time": "t2", "highest_since_entry": 103,
            "lowest_since_entry": 95, "confidence": 0.7,
        }
        self.assertEqual(decision_memory.autopsy_new_losses([loss]), 1)
        self.assertEqual(decision_memory.autopsy_new_losses([loss]), 0)
        snapshot = decision_memory.memory_snapshot()
        autopsy = snapshot["autopsies"][0]
        self.assertEqual(autopsy["primary_cause"], "profit_protection_failure")
        self.assertAlmostEqual(autopsy["evidence"]["max_favorable_r"], 0.6)
        self.assertTrue(all(item["hypothetical"] for item in autopsy["alternatives"]))


class TestPanicSentinel(unittest.TestCase):
    def test_panic_requires_recent_independent_sources(self):
        from panic_sentinel import analyze_articles
        now = datetime(2026, 9, 16, 9, 0, tzinfo=timezone.utc)
        articles = [
            {"title": "Market crash as bank run fears trigger trading halt", "url": "https://source-one.example/a", "published_at": now},
            {"title": "Market crash as bank run fears trigger trading halt", "url": "https://source-two.example/b", "published_at": now},
        ]
        result = analyze_articles(articles, now=now)
        self.assertEqual(result["level"], "PANIC")
        self.assertEqual(result["action"], "pause_new_paper_entries")

    def test_single_headline_is_caution_not_panic(self):
        from panic_sentinel import analyze_articles
        now = datetime(2026, 9, 16, 9, 0, tzinfo=timezone.utc)
        result = analyze_articles([
            {"title": "Market crash prompts emergency rate discussion", "url": "https://single.example/a", "published_at": now},
        ], now=now)
        self.assertEqual(result["level"], "CAUTION")
        self.assertEqual(result["size_multiplier"], 0.5)

    def test_live_mode_never_blocks_from_news(self):
        from panic_sentinel import PanicSentinel
        sentinel = PanicSentinel()
        sentinel._state = {"level": "PANIC", "articles": [], "score": 20, "source_count": 2,
                           "action": "pause_new_paper_entries", "size_multiplier": 0.0,
                           "assessed_at": datetime.now(timezone.utc).isoformat()}
        paper = sentinel.decision_for_new_entry("paper")
        live = sentinel.decision_for_new_entry("live")
        self.assertFalse(paper["allowed"])
        self.assertTrue(live["allowed"])


class TestLiveDataFetcher(unittest.TestCase):
    def test_fetch_limits_requests_and_keeps_last_good_payload(self):
        from paper_trader import LiveDataFetcher

        fetcher = LiveDataFetcher(["RELIANCE", "SBIN"])
        fresh = {"symbol": "RELIANCE", "last_price": 1500.0}
        cached = {"symbol": "SBIN", "last_price": 800.0}
        fetcher._cache["SBIN"] = cached

        def fake_fetch(symbol):
            return symbol, fresh if symbol == "RELIANCE" else None

        with patch.object(fetcher, "_fetch_symbol", side_effect=fake_fetch) as request:
            result = fetcher.fetch(["RELIANCE", "SBIN"])

        self.assertEqual(set(result), {"RELIANCE", "SBIN"})
        self.assertIs(result["RELIANCE"], fresh)
        self.assertIs(result["SBIN"], cached)
        self.assertEqual({call.args[0] for call in request.call_args_list}, {"RELIANCE", "SBIN"})


class TestMarketHistoryService(unittest.TestCase):
    """Test DB-backed market history ingest/read flow."""

    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.mkdtemp()
        cls._tmp_db = os.path.join(cls._tmpdir, "market_history.db")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

    def setUp(self):
        import database
        self._orig_db = database.DB_PATH
        database.DB_PATH = Path(self._tmp_db)
        if os.path.exists(self._tmp_db):
            os.remove(self._tmp_db)
        database.init_db()

    def tearDown(self):
        import database
        database.DB_PATH = self._orig_db

    def test_ingest_and_read_payload(self):
        from market_history_service import ingest_historical_data, get_historical_data_payload

        class FakeHistory:
            empty = False

            def iterrows(self):
                rows = [
                    ("2024-01-01T00:00:00", {"Open": 100, "High": 110, "Low": 95, "Close": 105, "Volume": 1000}),
                    ("2024-01-02T00:00:00", {"Open": 105, "High": 115, "Low": 101, "Close": 112, "Volume": 1200}),
                ]
                for item in rows:
                    yield item

        def provider(symbol, period, interval):
            return FakeHistory()

        ingested = ingest_historical_data("RELIANCE", "1mo", "1d", source="test", history_provider=provider)
        self.assertEqual(ingested["count"], 2)

        payload = get_historical_data_payload("RELIANCE", "1mo", "1d", source="test")
        self.assertEqual(payload["count"], 2)
        self.assertEqual(payload["closes"][-1], 112.0)
        self.assertTrue(payload["stored"])

    def test_backfill_symbol_uses_incremental_period_after_seed(self):
        from market_history_service import backfill_symbol

        calls = []

        class FakeHistory:
            empty = False

            def iterrows(self):
                rows = [
                    ("2024-01-01T00:00:00", {"Open": 100, "High": 110, "Low": 95, "Close": 105, "Volume": 1000}),
                    ("2024-01-02T00:00:00", {"Open": 105, "High": 115, "Low": 101, "Close": 112, "Volume": 1200}),
                ]
                for item in rows:
                    yield item

        def provider(symbol, period, interval):
            calls.append((symbol, period, interval))
            return FakeHistory()

        first = backfill_symbol("RELIANCE", intervals=["1d"], source="test", history_provider=provider)
        second = backfill_symbol("RELIANCE", intervals=["1d"], source="test", history_provider=provider)

        self.assertEqual(first["successful"], 1)
        self.assertEqual(second["successful"], 1)
        self.assertEqual(calls[0], ("RELIANCE", "6mo", "1d"))
        self.assertEqual(calls[1], ("RELIANCE", "1mo", "1d"))


# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    unittest.main()
