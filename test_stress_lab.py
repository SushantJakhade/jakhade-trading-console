import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask

import database
import security
from stress_lab import evaluate
from stress_routes import stress


def portfolio():
    return {"equity": 10000, "currency": "USD", "shock_pct": -10,
            "exit_cost_bps": 0, "loss_budget_pct": 5,
            "positions": [{"symbol": "TEST", "side": "LONG", "price": 100,
                           "quantity": 100, "beta": 1}]}


class StressMathTests(unittest.TestCase):
    def test_long_loss_and_reverse_threshold(self):
        result = evaluate(portfolio())
        self.assertEqual(result["selected"]["net_pnl"], -1000)
        self.assertEqual(result["selected"]["equity_after"], 9000)
        self.assertEqual(result["nearest_breach_pct"], -5)
        self.assertTrue(result["selected"]["budget_breached"])
        self.assertEqual(result, evaluate(result["inputs"]))

    def test_short_and_costs_at_stressed_price(self):
        p = portfolio()
        p["positions"][0]["side"] = "SHORT"
        p["exit_cost_bps"] = 100
        result = evaluate(p)
        self.assertEqual(result["selected"]["net_pnl"], 910)
        self.assertEqual(result["selected"]["positions"][0]["exit_cost"], 90)

    def test_offsetting_exposures_and_removal(self):
        p = portfolio()
        short = dict(p["positions"][0], symbol="HEDGE", side="SHORT")
        p["positions"].append(short)
        result = evaluate(p)
        self.assertEqual(result["selected"]["net_pnl"], 0)
        self.assertIsNone(result["nearest_breach_pct"])
        self.assertEqual(result["selected"]["positions"][0]["pnl_without_position"], 1000)

    def test_price_floor_and_zero_shock_cost_breach(self):
        p = portfolio()
        p["shock_pct"] = -50
        p["positions"][0]["beta"] = 5
        self.assertEqual(evaluate(p)["selected"]["net_pnl"], -10000)
        p["exit_cost_bps"] = 1000
        self.assertEqual(evaluate(p)["nearest_breach_pct"], 0)

    def test_rejects_invalid_numbers_and_shapes(self):
        for value in [None, [], {}, {"positions": []}]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluate(value)
        for field in ["equity", "shock_pct", "exit_cost_bps", "loss_budget_pct"]:
            for value in [float("nan"), float("inf"), True, "5", None]:
                p = portfolio()
                p[field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    evaluate(p)
        p = portfolio()
        p["positions"] *= 2
        with self.assertRaises(ValueError):
            evaluate(p)
        p = portfolio()
        p["positions"][0]["price"] = -1
        with self.assertRaises(ValueError):
            evaluate(p)


class StressApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = patch.object(database, "DB_PATH", Path(self.temp.name) / "test.db")
        self.db.start()
        self.addCleanup(self.db.stop)
        database.init_db()
        self.app = Flask(__name__)
        self.app.secret_key = "test-only"
        security.init_app(self.app)
        self.app.register_blueprint(stress)
        self.app.add_url_rule("/login", "login", lambda: "Sign in")
        # These tests cover the stress API, not accounts: any signed-in name is a valid user.
        users = patch("auth.get_user", side_effect=lambda name: {"username": name, "role": "user", "session_version": 0})
        users.start()
        self.addCleanup(users.stop)
        self.client = self.app.test_client()
        with self.client.session_transaction() as session:
            session["user"] = "alice"
            session["_csrf_token"] = "test-token"
        self.headers = {"X-CSRF-Token": "test-token"}

    def save(self):
        response = self.client.post("/api/stress/runs", json={"name": "Gap review", "inputs": portfolio()}, headers=self.headers)
        self.assertEqual(response.status_code, 201)
        return response.json["id"]

    def test_save_list_replay_and_owner_isolation(self):
        run_id = self.save()
        self.assertEqual(len(self.client.get("/api/stress/runs").json["runs"]), 1)
        replay = self.client.get("/api/stress/runs/" + run_id)
        self.assertTrue(replay.json["verified"])
        with self.client.session_transaction() as session:
            session["user"] = "bob"
        self.assertEqual(self.client.get("/api/stress/runs").json["runs"], [])
        self.assertEqual(self.client.get("/api/stress/runs/" + run_id).status_code, 404)

    def test_integrity_failure_is_explicit(self):
        run_id = self.save()
        with database.get_connection() as conn:
            conn.execute("UPDATE stress_runs SET result_json = ? WHERE id = ?", ('{}', run_id))
        self.assertEqual(self.client.get("/api/stress/runs/" + run_id).status_code, 409)

    def test_auth_csrf_and_invalid_inputs(self):
        self.assertEqual(self.client.post("/api/stress/evaluate", json=portfolio()).status_code, 403)
        response = self.client.post("/api/stress/evaluate", json=[], headers=self.headers)
        self.assertEqual(response.status_code, 400)
        with self.client.session_transaction() as session:
            session.clear()
        self.assertEqual(self.client.get("/api/stress/runs").status_code, 302)


class RiskRecoveryTests(unittest.TestCase):
    def setUp(self):
        from risk_manager import RiskManager
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = str(Path(self.temp.name) / "portfolio.json")
        self.manager = RiskManager(initial_capital=1000, state_file=self.path)

    def test_unaffordable_and_invalid_positions_size_to_zero(self):
        self.assertEqual(self.manager.calculate_quantity(100000, 1), 0)
        for price in [0, -1, float("nan"), float("inf")]:
            self.assertEqual(self.manager.calculate_quantity(price, 1), 0)

    def test_research_state_never_reads_or_writes_portfolio(self):
        from risk_manager import RiskManager
        with patch("risk_manager.os.path.exists", side_effect=AssertionError("disk read")), \
                patch("risk_manager.tempfile.mkstemp", side_effect=AssertionError("disk write")):
            research = RiskManager(initial_capital=7500, state_file=None)
            research.save()
        self.assertEqual(research.state.capital, 7500)

    def test_daily_stop_survives_restart_and_same_day_reset(self):
        from risk_manager import RiskManager
        self.manager.new_day("2026-09-11")
        self.manager._today.stopped = True
        self.manager._today.pnl = -100
        self.manager.save()
        restored = RiskManager(state_file=self.path)
        restored.new_day("2026-09-11")
        self.assertFalse(restored.can_open()[0])
        self.assertEqual(restored._today.pnl, -100)
        restored.new_day("2026-09-12")
        self.assertTrue(restored.can_open()[0])

    def test_failed_atomic_save_preserves_previous_file(self):
        self.manager.save()
        before = Path(self.path).read_bytes()
        self.manager.state.capital = 50
        with patch("risk_manager.os.replace", side_effect=OSError("disk failed")):
            with self.assertRaises(OSError):
                self.manager.save()
        self.assertEqual(Path(self.path).read_bytes(), before)
        self.assertEqual(list(Path(self.temp.name).glob(".portfolio-*")), [])

    def test_corrupted_state_does_not_reset_capital(self):
        from risk_manager import RiskManager
        Path(self.path).write_text("broken")
        with self.assertRaises(RuntimeError):
            RiskManager(state_file=self.path)
