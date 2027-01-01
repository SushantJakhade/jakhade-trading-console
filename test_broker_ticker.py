import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from flask import Flask

import broker_connection as broker
import database
import market_data
import security


CREDENTIALS = {"client_id": "1234567890", "access_token": "test-token-not-a-real-credential"}
PROFILE = {"dhanClientId": "1234567890", "tokenValidity": "12/09/2026 15:30",
           "activeSegment": "Equity", "dataPlan": "Active"}


class BrokerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        db_patch = patch.object(database, "DB_PATH", Path(self.temp.name) / "db.sqlite")
        db_patch.start()
        self.addCleanup(db_patch.stop)
        database.init_db()
        self.app = Flask(__name__)
        self.app.secret_key = "test-encryption-key"
        security.init_app(self.app)
        self.runtime = {"running": False, "mode": "paper"}
        self.app.register_blueprint(broker.create_broker_blueprint(lambda: self.runtime))
        user_patch = patch.object(broker, "get_user", side_effect=lambda name: {"role": "admin" if name == "admin" else "user"} if name else None)
        user_patch.start()
        self.addCleanup(user_patch.stop)
        self.client = self.app.test_client()
        with self.client.session_transaction() as session:
            session["user"] = "admin"
            session["_csrf_token"] = "csrf-test"
        self.headers = {"X-CSRF-Token": "csrf-test"}

    def post(self, path, data):
        return self.client.post(path, json=data, headers=self.headers)

    def test_encrypted_save_status_retest_remove(self):
        with patch.object(broker.requests, "get", return_value=Mock(status_code=200, json=lambda: PROFILE)) as get:
            self.assertEqual(self.post("/api/broker/dhan", CREDENTIALS).status_code, 200)
            stored = database.get_setting(broker.SETTING)
            self.assertNotIn(CREDENTIALS["access_token"], json.dumps(stored))
            response = self.client.get("/api/broker/dhan")
            self.assertNotIn("encrypted", response.text)
            self.assertNotIn(CREDENTIALS["access_token"], response.text)
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertTrue(response.json["configured"])
            self.assertFalse(response.json["live_activation_available"])
            self.assertEqual(self.post("/api/broker/dhan/test", {"use_saved": True}).status_code, 200)
            self.assertEqual(get.call_args.kwargs["headers"]["access-token"], CREDENTIALS["access_token"])
            self.assertEqual(get.call_args.args[0], "https://api.dhan.co/v2/profile")
        self.assertEqual(self.client.delete("/api/broker/dhan", headers=self.headers).status_code, 200)
        self.assertIsNone(database.get_setting(broker.SETTING))

    def test_errors_and_mismatched_accounts_never_saved(self):
        for response in [Mock(status_code=401), Mock(status_code=429),
                         Mock(status_code=200, json=lambda: {"status": "failure"}),
                         Mock(status_code=200, json=lambda: {**PROFILE, "dhanClientId": "99999"})]:
            with patch.object(broker.requests, "get", return_value=response):
                self.assertEqual(self.post("/api/broker/dhan", CREDENTIALS).status_code, 400)
                self.assertIsNone(database.get_setting(broker.SETTING))
        with patch.object(broker.requests, "get", side_effect=requests.Timeout(CREDENTIALS["access_token"])):
            response = self.post("/api/broker/dhan", CREDENTIALS)
            self.assertNotIn(CREDENTIALS["access_token"], response.text)

    def test_admin_auth_csrf_and_malformed_payload(self):
        self.assertEqual(self.client.post("/api/broker/dhan", json=CREDENTIALS).status_code, 403)
        for payload in [[], None, {"client_id": 12}, {"client_id": "12345", "access_token": "x\ny"}]:
            self.assertEqual(self.post("/api/dhan/test", payload).status_code, 400)
        with self.client.session_transaction() as session:
            session["user"] = "reader"
            session["role"] = "admin"  # Stored role is authoritative, not a stale cookie.
        self.assertEqual(self.client.get("/api/broker/dhan").status_code, 403)
        with self.client.session_transaction() as session:
            session.clear()
        self.assertEqual(self.client.get("/api/broker/dhan").status_code, 401)

    def test_failed_replacement_preserves_connection_and_live_blocks_changes(self):
        with patch.object(broker, "check_credentials", return_value=PROFILE):
            self.post("/api/broker/dhan", CREDENTIALS)
        original = database.get_setting(broker.SETTING)
        with patch.object(broker, "check_credentials", side_effect=broker.ConnectionError("Rejected")):
            self.assertEqual(self.post("/api/broker/dhan", CREDENTIALS).status_code, 400)
        self.assertEqual(database.get_setting(broker.SETTING), original)
        self.runtime["mode"] = "live"
        self.assertEqual(self.client.delete("/api/broker/dhan", headers=self.headers).status_code, 409)

    def test_retest_cannot_resurrect_removed_credentials(self):
        with patch.object(broker, "check_credentials", return_value=PROFILE):
            self.post("/api/broker/dhan", CREDENTIALS)
        def remove_during_request(credentials):
            database.set_setting(broker.SETTING, None)
            return PROFILE
        with patch.object(broker, "check_credentials", side_effect=remove_during_request):
            self.assertEqual(self.post("/api/broker/dhan/test", {"use_saved": True}).status_code, 409)
        self.assertIsNone(database.get_setting(broker.SETTING))

    def test_engine_can_decrypt_saved_credentials_outside_request(self):
        with patch.dict("os.environ", {"BROKER_ENCRYPTION_KEY": "shared-server-encryption-secret"}):
            with patch.object(broker, "check_credentials", return_value=PROFILE):
                self.post("/api/broker/dhan", CREDENTIALS)
            self.assertEqual(broker.load_saved_credentials(), CREDENTIALS)

    def test_live_adapter_uses_saved_account_and_rejects_failed_auth(self):
        from paper_trader import PaperTradingEngine
        engine = PaperTradingEngine.__new__(PaperTradingEngine)
        engine.trading_mode = "live"
        engine._dhan = None
        with patch.object(broker, "load_saved_credentials", return_value=CREDENTIALS), \
                patch.object(broker, "check_credentials", return_value=PROFILE) as check, \
                patch("dhan_client.DhanClient") as client:
            engine._init_dhan()
            client.assert_called_once_with(**CREDENTIALS)
            check.assert_called_once_with(CREDENTIALS)
        with patch.object(broker, "load_saved_credentials", return_value=CREDENTIALS), \
                patch.object(broker, "check_credentials", side_effect=broker.ConnectionError("Expired")), \
                patch("dhan_client.DhanClient") as client:
            engine._init_dhan()
            client.assert_not_called()
            self.assertEqual(engine.trading_mode, "paper")
            self.assertIsNone(engine._dhan)


class TickerCacheTests(unittest.TestCase):
    def setUp(self):
        for name, value in [("_cache", {}), ("_overview_refreshing", False),
                            ("_overview_last_attempt", float("-inf"))]:
            p = patch.object(market_data, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_slow_refresh_is_single_flight_and_does_not_block_readers(self):
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        def fetch():
            entered.set()
            release.wait(2)
            return {"indices": [{"name": "Test", "price": 100}], "timestamp": "now"}
        original_refresh = market_data._refresh_market_overview
        def refresh():
            try:
                original_refresh()
            finally:
                finished.set()
        with patch.object(market_data, "_fetch_market_overview", side_effect=fetch) as call, \
                patch.object(market_data, "_refresh_market_overview", side_effect=refresh):
            try:
                start = time.monotonic()
                first = market_data.get_market_overview()
                self.assertLess(time.monotonic() - start, 0.2)
                self.assertTrue(first["refreshing"])
                self.assertTrue(entered.wait(1))
                for _ in range(10):
                    market_data.get_market_overview()
                self.assertEqual(call.call_count, 1)
            finally:
                release.set()
                self.assertTrue(finished.wait(2))
        self.assertEqual(market_data.get_market_overview()["indices"][0]["price"], 100)

    def test_failed_refresh_preserves_previous_snapshot(self):
        previous = {"indices": [{"price": 100}], "timestamp": "old"}
        market_data._cache["market_overview"] = (previous, time.time() - 100)
        with patch.object(market_data, "_fetch_market_overview", return_value={"indices": []}):
            market_data._refresh_market_overview()
        with patch.object(market_data.threading, "Thread"):
            response = market_data.get_market_overview()
        self.assertEqual(response["indices"], previous["indices"])
        self.assertTrue(response["stale"])
