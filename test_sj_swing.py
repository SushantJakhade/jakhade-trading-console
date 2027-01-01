"""Tests for SJ v2 (sj_swing.py): signals, the daily backtest, delivery costs,
the paper book and the /api/sj endpoints. All market data is synthetic."""

import os
import shutil
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch

import numpy as np
import pandas as pd

import config as cfg
import sj_swing
from costs import delivery_side_charges
from risk_analytics import risk_score

N = 300          # sessions of synthetic history
DIP_DAY = 259    # AAA closes 9.5% below its level five sessions earlier here


def _frame(dates, close):
    close = np.asarray(close, float)
    opens = np.concatenate([[close[0]], close[:-1]])          # open = previous close
    return pd.DataFrame({"Open": opens, "High": np.maximum(opens, close) * 1.002,
                         "Low": np.minimum(opens, close) * 0.998, "Close": close,
                         "Volume": 1e6}, index=dates)


def _path(drift, shocks=None):
    """Compounded daily path from 100 with {day: return} overrides."""
    rets = np.full(N, drift)
    rets[0] = 0.0
    for day, r in (shocks or {}).items():
        rets[day] = r
    return 100 * np.cumprod(1 + rets)


def make_history(index_drift=0.0005, aaa_after=0.03):
    """AAA: a steady uptrend, four -2.5% days into DIP_DAY, then +`aaa_after` a day.
    BBB: a steady uptrend that never dips."""
    dates = pd.bdate_range("2024-01-01", periods=N)
    shocks = {d: -0.025 for d in range(DIP_DAY - 3, DIP_DAY + 1)}
    shocks.update({d: aaa_after for d in range(DIP_DAY + 1, N)})
    return {
        sj_swing.INDEX: _frame(dates, 10000 * _path(index_drift) / 100),
        "AAA": _frame(dates, _path(0.002, shocks)),
        "BBB": _frame(dates, _path(0.001)),
    }


def ist(day, hour=17, minute=0):
    d = pd.Timestamp(day)
    return datetime(d.year, d.month, d.day, hour, minute, tzinfo=sj_swing._IST)


class SignalTests(unittest.TestCase):
    def setUp(self):
        self.params = sj_swing.SwingParams()
        self.history = make_history()

    def test_dip_inside_uptrend_signals_once(self):
        panel = sj_swing.build_panel(self.history, self.params)
        col = panel.symbols.index("AAA")
        self.assertLessEqual(panel.dip[DIP_DAY, col], self.params.dip_threshold)
        self.assertGreater(panel.C[DIP_DAY, col], panel.sma_trend[DIP_DAY, col])
        fired = [k for k in range(201, N) if sj_swing.candidates(panel, k, self.params)]
        self.assertEqual(fired, [DIP_DAY])
        self.assertEqual(panel.symbols[sj_swing.candidates(panel, DIP_DAY, self.params)[0][0]], "AAA")

    def test_market_below_its_average_blocks_entries(self):
        history = make_history(index_drift=-0.001)
        panel = sj_swing.build_panel(history, self.params)
        self.assertFalse(panel.market_ok[DIP_DAY])
        self.assertEqual(sj_swing.candidates(panel, DIP_DAY, self.params), [])

    def test_signal_uses_only_data_up_to_its_bar(self):
        full = sj_swing.build_panel(self.history, self.params)
        cut = {s: df.iloc[:DIP_DAY + 1] for s, df in self.history.items()}
        part = sj_swing.build_panel(cut, self.params)
        for name in ("dip", "sma_trend", "sma_exit", "atr"):
            np.testing.assert_allclose(getattr(part, name)[DIP_DAY], getattr(full, name)[DIP_DAY])
        self.assertEqual(sj_swing.candidates(part, DIP_DAY, self.params),
                         sj_swing.candidates(full, DIP_DAY, self.params))

    def test_ghost_holiday_bar_and_missing_day_do_not_blank_the_average(self):
        history = make_history()
        friday = next(d for d in history["BBB"].index[150:] if d.weekday() == 4)
        ghost = friday + pd.Timedelta(days=1)   # a Saturday the index never traded
        history["BBB"] = pd.concat([history["BBB"], history["BBB"].loc[[friday]].set_axis([ghost])]).sort_index()
        history["AAA"] = history["AAA"].drop(history["AAA"].index[100])
        panel = sj_swing.build_panel(history, self.params)
        self.assertNotIn(ghost, panel.dates)
        col = panel.symbols.index("AAA")
        self.assertTrue(np.isnan(panel.C[100, col]))
        self.assertTrue(np.isfinite(panel.sma_trend[DIP_DAY, col]))
        self.assertEqual(len(sj_swing.candidates(panel, DIP_DAY, self.params)), 1)

    def test_params_are_validated(self):
        from dataclasses import replace
        for bad in ({"slots": 0}, {"dip_threshold": 0.05}, {"entry": "noon"}, {"stop_atr": -1}):
            with self.assertRaises(ValueError):
                replace(self.params, **bad).validate()


class BacktestTests(unittest.TestCase):
    def setUp(self):
        self.history = make_history()
        self.dates = self.history["AAA"].index

    def test_trade_fills_next_open_and_exits_after_bounce(self):
        r = sj_swing.backtest(self.history, cost_multiplier=0.0)
        self.assertEqual(len(r["trade_history"]), 1)
        t = r["trade_history"][0]
        aaa = self.history["AAA"]
        self.assertEqual(t["symbol"], "AAA")
        self.assertEqual(t["entry_time"], self.dates[DIP_DAY + 1].strftime("%Y-%m-%d"))
        self.assertAlmostEqual(t["entry"], aaa["Open"].iloc[DIP_DAY + 1], places=3)
        # first close above the 5-day average is DIP_DAY + 2; the sale is the next open
        self.assertEqual(t["exit_time"], self.dates[DIP_DAY + 3].strftime("%Y-%m-%d"))
        self.assertAlmostEqual(t["exit"], aaa["Open"].iloc[DIP_DAY + 3], places=3)
        self.assertEqual((t["reason"], t["hold_days"], t["charges"]), ("BOUNCE", 2, 0.0))
        self.assertAlmostEqual(t["pnl"], (t["exit"] - t["entry"]) * t["quantity"], places=0)

    def test_costs_are_delivery_charges_on_both_legs(self):
        gross = sj_swing.backtest(self.history, cost_multiplier=0.0)["trade_history"][0]
        net = sj_swing.backtest(self.history)["trade_history"][0]
        self.assertEqual(net["quantity"], gross["quantity"])
        expected = (delivery_side_charges(net["entry"] * net["quantity"], "BUY")
                    + delivery_side_charges(net["exit"] * net["quantity"], "SELL"))
        self.assertAlmostEqual(net["charges"], expected, places=1)
        self.assertAlmostEqual(gross["pnl"] - net["pnl"], net["charges"], places=1)

    def test_equity_is_capital_plus_realised_pnl(self):
        r = sj_swing.backtest(self.history)
        self.assertEqual(r["open_positions"], [])
        self.assertAlmostEqual(r["current_capital"], r["initial_capital"] + sum(t["pnl"] for t in r["trade_history"]), places=0)
        self.assertEqual(len(r["equity_curve"]), len(r["equity_dates"]))
        self.assertEqual(len(r["benchmark_curve"]), len(r["equity_dates"]))
        self.assertAlmostEqual(r["benchmark_curve"][0], r["initial_capital"])

    def test_idle_cash_yield_is_credited(self):
        plain = sj_swing.backtest(self.history)
        with_yield = sj_swing.backtest(self.history, cash_yield=0.06)
        self.assertGreater(with_yield["current_capital"], plain["current_capital"] * 1.02)

    def test_entry_at_close_fills_on_the_signal_bar(self):
        from dataclasses import replace
        params = replace(sj_swing.SwingParams(), entry="close")
        t = sj_swing.backtest(self.history, params, cost_multiplier=0.0)["trade_history"][0]
        self.assertEqual(t["entry_time"], self.dates[DIP_DAY].strftime("%Y-%m-%d"))
        self.assertAlmostEqual(t["entry"], self.history["AAA"]["Close"].iloc[DIP_DAY], places=3)

    def test_disaster_stop_exits_a_falling_position(self):
        history = make_history(aaa_after=-0.03)
        t = sj_swing.backtest(history)["trade_history"][0]
        self.assertEqual(t["reason"], "STOP")
        self.assertLess(t["pnl"], 0)

    def test_time_exit_after_max_hold(self):
        history = make_history(aaa_after=-0.001)
        t = sj_swing.backtest(history)["trade_history"][0]
        self.assertEqual(t["reason"], "TIME")
        self.assertEqual(t["hold_days"], sj_swing.SwingParams().max_hold_days + 1)

    def test_scan_and_stress_tests_run_on_synthetic_data(self):
        cut = {s: df.iloc[:DIP_DAY + 1] for s, df in self.history.items()}
        scan = sj_swing.scan(cut)
        self.assertEqual([r["symbol"] for r in scan["setups"]], ["AAA"])
        self.assertTrue(scan["market"]["regime_ok"])
        self.assertFalse(scan["provisional"])
        rows = sj_swing.stress_tests(self.history)
        self.assertEqual(rows[0]["label"], "Default rules")
        self.assertEqual(len(rows), 11)
        control = sj_swing.random_entry_control(self.history, samples_per_symbol=10)
        self.assertGreater(control["n"], 0)


class SettleTimeTests(unittest.TestCase):
    def test_bar_is_final_after_settle_time(self):
        day = pd.Timestamp("2026-10-05")
        self.assertFalse(sj_swing.bar_is_final(day, ist(day, 15, 40)))
        self.assertTrue(sj_swing.bar_is_final(day, ist(day, 16, 0)))
        self.assertTrue(sj_swing.bar_is_final(day, ist("2026-10-06", 9, 0)))

    def test_completed_only_drops_the_forming_bar(self):
        history = make_history()
        last = history["AAA"].index[-1]
        trimmed = sj_swing.completed_only(history, ist(last, 11, 0))
        self.assertEqual(trimmed["AAA"].index[-1], history["AAA"].index[-2])
        self.assertIs(sj_swing.completed_only(history, ist(last, 16, 30)), history)


class SwingBookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "book.json")
        self.history = make_history()
        self.dates = self.history["AAA"].index

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def upto(self, k):
        return {s: df.iloc[:k + 1] for s, df in self.history.items()}

    def test_first_step_starts_at_last_settled_close_without_backfill(self):
        book = sj_swing.SwingBook(path=self.path)
        events = book.step(self.upto(DIP_DAY + 5), now=ist(self.dates[DIP_DAY + 5]))
        self.assertIn("initialised", events[0])
        self.assertEqual(book.state["last_close_processed"], self.dates[DIP_DAY + 5].strftime("%Y-%m-%d"))
        self.assertEqual((book.state["trades"], book.state["positions"]), ([], {}))

    def test_book_trades_like_the_backtest(self):
        book = sj_swing.SwingBook(path=self.path)
        book.step(self.upto(DIP_DAY - 1), now=ist(self.dates[DIP_DAY - 1]))
        # forming bar before the settle time: no decision yet
        book.step(self.upto(DIP_DAY), now=ist(self.dates[DIP_DAY], 15, 0))
        self.assertEqual(book.state["pending_entries"], [])
        book.step(self.upto(DIP_DAY), now=ist(self.dates[DIP_DAY]))
        self.assertEqual([o["symbol"] for o in book.state["pending_entries"]], ["AAA"])
        book.step(self.upto(DIP_DAY + 1), now=ist(self.dates[DIP_DAY + 1], 9, 30))
        self.assertIn("AAA", book.state["positions"])
        for k in range(DIP_DAY + 1, DIP_DAY + 4):
            book.step(self.upto(k), now=ist(self.dates[k]))
        self.assertEqual(len(book.state["trades"]), 1)
        mine = book.state["trades"][0]
        theirs = sj_swing.backtest(self.history)["trade_history"][0]
        for key in ("symbol", "entry_time", "exit_time", "reason", "quantity"):
            self.assertEqual(mine[key], theirs[key], key)
        self.assertAlmostEqual(mine["pnl"], theirs["pnl"], places=1)
        reloaded = sj_swing.SwingBook(path=self.path)
        self.assertEqual(reloaded.state["trades"], book.state["trades"])
        snap = reloaded.snapshot(self.history)
        self.assertEqual(snap["summary"]["closed_trades"], 1)
        self.assertAlmostEqual(snap["summary"]["equity"], snap["summary"]["cash"])

    def test_paused_book_takes_no_new_entries(self):
        book = sj_swing.SwingBook(path=self.path)
        book.step(self.upto(DIP_DAY - 1), now=ist(self.dates[DIP_DAY - 1]))
        book.step(self.upto(DIP_DAY), now=ist(self.dates[DIP_DAY]), allow_new_entries=False)
        self.assertEqual(book.state["pending_entries"], [])


class RiskScoreTests(unittest.TestCase):
    def test_rising_equity_has_no_drawdown_risk(self):
        trades = [{"symbol": f"S{i}", "pnl": 10.0} for i in range(20)]
        self.assertEqual(risk_score(trades, 1000)["components"]["drawdown_risk"], 0)

    def test_drawdown_uses_running_peak(self):
        trades = [{"symbol": "A", "pnl": p} for p in (-100, 400, -50)]
        # equity 1000 -> 900 -> 1300 -> 1250: worst fall is 10% from the starting peak
        self.assertAlmostEqual(risk_score(trades, 1000)["components"]["drawdown_risk"], 12.5)


class SJRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.mkdtemp()
        import auth
        cls._orig_users_file = auth.USERS_FILE
        auth.USERS_FILE = os.path.join(cls._tmpdir, "users.json")
        auth.create_user("admin", "admin123", role="admin")
        from dashboard import app
        app.config["TESTING"] = True
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls):
        import auth
        auth.USERS_FILE = cls._orig_users_file
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

    def setUp(self):
        with self.client.session_transaction() as s:
            s["user"] = "admin"
            s["role"] = "admin"
            s["_csrf_token"] = "test-csrf"
        history = make_history()
        for target, value in (("sj_swing.load_history", lambda *a, **k: history),
                              ("sj_swing._book", sj_swing.SwingBook(path=os.path.join(self._tmpdir, "book.json"))),
                              ("dashboard.save_audit_event", lambda *a, **k: None)):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        import dashboard
        dashboard._sj_validation_cache.clear()

    def post(self, url, body):
        return self.client.post(url, json=body, headers={"X-CSRF-Token": "test-csrf"})

    def test_backtest_runs_and_is_remembered(self):
        res = self.post("/api/sj/backtest", {"capital": 100000, "cash_yield": 0.06})
        self.assertEqual(res.status_code, 200, res.get_json())
        data = res.get_json()
        self.assertEqual(data["strategy"], "SJ_SWING")
        self.assertEqual(len(data["trade_history"]), 1)
        history = self.client.get("/api/sj/trade-history").get_json()
        self.assertEqual(history["equity_dates"], data["equity_dates"])
        self.assertEqual(len(history["trades"]), 1)

    def test_backtest_rejects_bad_parameters(self):
        for body in ({"slots": 0}, {"entry": "noon"}, {"cash_yield": 0.5}, {"start": "yesterday"},
                     {"confirm_upper_half": "maybe"}, {"capital": 5}, {"panic_breadth": -1},
                     {"panic_slots": 0}, {"min_breadth": 0}):
            self.assertEqual(self.post("/api/sj/backtest", body).status_code, 400, body)

    def test_backtest_takes_the_sizing_settings(self):
        off = self.post("/api/sj/backtest", {"panic_breadth": 0}).get_json()
        self.assertEqual(off["params"]["panic_breadth"], 0)
        on = self.post("/api/sj/backtest", {"panic_breadth": 1, "panic_slots": 4}).get_json()
        self.assertEqual((on["params"]["panic_breadth"], on["params"]["panic_slots"]), (1, 4))
        self.assertGreater(on["trade_history"][0]["quantity"], off["trade_history"][0]["quantity"] * 3)
        setups = self.client.get("/api/sj/setups").get_json()
        self.assertEqual(set(setups["sell_off"]), {"qualifying", "threshold", "active", "position_pct", "needed"})
        self.assertGreaterEqual(setups["days_old"], 0)

    def test_setups_book_and_validation(self):
        setups = self.client.get("/api/sj/setups").get_json()
        self.assertIn("market", setups)
        self.assertIn("news_panic", setups)
        scan = self.client.get("/api/sj/scan").get_json()
        self.assertIn("results", scan)
        book = self.client.get("/api/sj/book").get_json()
        self.assertEqual(book["summary"]["equity"], cfg.SJ_SWING_CAPITAL)
        self.assertIn("enabled", book)
        val = self.client.get("/api/sj/validation").get_json()
        self.assertEqual(val["variants"][0]["label"], "Default rules")
        self.assertIn("random_entry_control", val)
        self.assertIn("cost_aware_threshold", val["research"])

    def test_chat_commands(self):
        def ask(message):
            return self.post("/api/sj/chat", {"message": message}).get_json()["response"]

        self.assertIn("SJ Brain commands", ask("hello"))
        self.assertIn("Quality Dip Reversal", ask("explain"))
        self.assertIn("SJ v2 setups", ask("setups"))
        self.assertIn("SJ v2 check", ask("analyze AAA"))
        self.assertIn("SJ paper book", ask("book"))
        reply = ask("analyze <script>")
        self.assertNotIn("<script>", reply)

    def test_page_renders_with_defaults(self):
        res = self.client.get("/sj")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"QUALITY DIP REVERSAL", res.data)


if __name__ == "__main__":
    unittest.main()
