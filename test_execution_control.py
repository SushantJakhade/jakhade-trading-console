import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from flask import Flask

import auth
import database
from execution_control import create_execution_blueprint, normalize_order_event, readiness
import security


class ExecutionControlTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db_patch = patch.object(database, "DB_PATH", Path(self.temp.name) / "control.db")
        self.db_patch.start()
        self.addCleanup(self.db_patch.stop)
        database.init_db()
        # Accounts live in a throwaway file, not the developer's users.json.
        users = patch.object(auth, "USERS_FILE", str(Path(self.temp.name) / "users.json"))
        users.start()
        self.addCleanup(users.stop)
        auth.create_user("admin", "Str0ng!Passw0rd", role="admin")
        auth.create_user("reader", "Str0ng!Passw0rd", role="user")
        self.app = Flask(__name__)
        self.app.secret_key = "test-secret"
        security.init_app(self.app)
        self.app.add_url_rule("/login", "login", lambda: "Sign in")
        self.runtime = {"running": False, "mode": "paper"}
        self.app.register_blueprint(create_execution_blueprint(lambda: self.runtime))
        self.client = self.app.test_client()
        with self.client.session_transaction() as session:
            session["user"] = "admin"
            session["_csrf_token"] = "csrf"
        self.headers = {"X-CSRF-Token": "csrf"}

    def configure_account(self):
        database.set_setting("broker.dhan.connection", {
            "client_id": "1234567890",
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "profile": {"tokenValidity": "tomorrow"},
        })

    def payload(self, **changes):
        value = {"dhanClientId": "1234567890", "orderId": "order-1",
                 "correlationId": "signal-1", "orderStatus": "TRADED",
                 "transactionType": "BUY", "tradingSymbol": "SBIN",
                 "securityId": "3045", "quantity": 2, "filled_qty": 2,
                 "tradedPrice": 801.5, "updateTime": "2026-09-11 10:00:00"}
        value.update(changes)
        return value

    def test_postback_authentication_deduplication_and_ledger(self):
        self.configure_account()
        with patch.dict("os.environ", {"DHAN_POSTBACK_SECRET": "hook-secret"}):
            response = self.client.post("/api/webhooks/dhan/hook-secret", json=self.payload())
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json["duplicate"])
            duplicate = self.client.post("/api/webhooks/dhan/hook-secret", json=self.payload())
            self.assertTrue(duplicate.json["duplicate"])
            events = self.client.get("/api/execution/events").json["events"]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["order_status"], "TRADED")
            self.assertEqual(self.client.post("/api/webhooks/dhan/wrong", json=self.payload()).status_code, 404)
            self.assertEqual(self.client.post("/api/webhooks/dhan/hook-secret", json=self.payload(dhanClientId="9999999999")).status_code, 403)

    def test_postback_rejects_malformed_payload(self):
        self.configure_account()
        with patch.dict("os.environ", {"DHAN_POSTBACK_SECRET": "hook-secret"}):
            for payload in [None, {}, self.payload(orderStatus="UNKNOWN"), self.payload(orderId="bad id")]:
                self.assertEqual(self.client.post("/api/webhooks/dhan/hook-secret", json=payload).status_code, 400)
            self.assertEqual(self.client.post("/api/webhooks/dhan/hook-secret", json=self.payload(orderId="order-2", quantity=float("nan"))).status_code, 400)

    def test_readiness_is_explicit_about_missing_controls(self):
        with patch.dict("os.environ", {}, clear=True):
            result = readiness(self.runtime)
        self.assertFalse(result["ready"])
        self.assertEqual({check["id"] for check in result["checks"] if not check["ok"]}, {"broker", "token", "postback"})
        self.configure_account()
        with patch.dict("os.environ", {"DHAN_POSTBACK_SECRET": "hook-secret"}):
            result = readiness(self.runtime)
        self.assertTrue(result["ready"])
        self.runtime.update(mode="live", running=True)
        self.assertFalse(readiness(self.runtime)["ready"])

    def test_control_room_requires_admin_and_get_is_authenticated(self):
        self.assertEqual(self.client.get("/control-room").status_code, 200)
        with self.client.session_transaction() as session:
            session["user"] = "reader"
        self.assertEqual(self.client.get("/control-room").status_code, 302)
        with self.client.session_transaction() as session:
            session.clear()
        self.assertEqual(self.client.get("/api/execution/events").status_code, 302)

    def test_normalized_event_does_not_mutate_payload(self):
        payload = self.payload()
        event = normalize_order_event(payload)
        self.assertEqual(event["dhan_client_id"], "1234567890")
        self.assertEqual(payload["orderStatus"], "TRADED")
        self.assertNotIn("access-token", event["payload"])


if __name__ == "__main__":
    unittest.main()
