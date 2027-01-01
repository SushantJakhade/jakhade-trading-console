"""Regression tests for chart data: backtest trade logs, NaN-safe market data,
heatmap day change, vectorized indicators and the efficient frontier."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import indicators
import market_data
import monitoring
import optimizer
import risk_analytics
from backtest import run_backtest


def _bollinger_reference(closes, period=20, std_dev=2.0):
    n = len(closes)
    out = {k: np.full(n, np.nan) for k in ("upper", "middle", "lower", "bandwidth", "percent_b")}
    for i in range(period - 1, n):
        window = closes[i - period + 1:i + 1]
        sma = np.mean(window)
        std = np.std(window, ddof=1) if len(window) > 1 else 0
        out["middle"][i] = sma
        out["upper"][i] = sma + std_dev * std
        out["lower"][i] = sma - std_dev * std
        bw = out["upper"][i] - out["lower"][i]
        out["bandwidth"][i] = bw / sma if sma > 0 else 0
        out["percent_b"][i] = (closes[i] - out["lower"][i]) / bw if bw > 0 else 0.5
    return out


def _stochastic_reference(highs, lows, closes, k_period=14, d_period=3):
    n = len(closes)
    k = np.full(n, 50.0)
    for i in range(k_period - 1, n):
        rng = np.max(highs[i - k_period + 1:i + 1]) - np.min(lows[i - k_period + 1:i + 1])
        k[i] = ((closes[i] - np.min(lows[i - k_period + 1:i + 1])) / rng * 100) if rng > 0 else 50.0
    d = np.full(n, 50.0)
    for i in range(k_period + d_period - 2, n):
        d[i] = np.mean(k[i - d_period + 1:i + 1])
    return k, d


class VectorizedIndicatorTests(unittest.TestCase):
    def test_bollinger_matches_loop_reference(self):
        rng = np.random.default_rng(3)
        for n in (0, 5, 19, 20, 21, 120):
            closes = np.cumsum(rng.normal(0, 1, n)) + 100
            if n > 10:
                closes[n // 2] = np.nan
            got = indicators.bollinger_bands(closes)
            want = _bollinger_reference(closes)
            for key, expected in want.items():
                np.testing.assert_array_equal(getattr(got, key), expected, err_msg=f"{key} n={n}")

    def test_stochastic_matches_loop_reference(self):
        rng = np.random.default_rng(4)
        for n in (0, 13, 14, 16, 120):
            closes = np.cumsum(rng.normal(0, 1, n)) + 100
            highs, lows = closes + 1, closes - 1
            got = indicators.stochastic(highs, lows, closes)
            k, d = _stochastic_reference(highs, lows, closes)
            np.testing.assert_array_equal(got.k, k)
            np.testing.assert_array_equal(got.d, d)


class MarketDataCleaningTests(unittest.TestCase):
    def test_clean_history_drops_priceless_bars(self):
        idx = pd.date_range("2026-10-01", periods=3, freq="D", tz="Asia/Kolkata")
        hist = pd.DataFrame({
            "Open": [1.0, 2.0, np.nan], "High": [1.0, 2.0, np.nan],
            "Low": [1.0, 2.0, np.nan], "Close": [1.0, 2.0, np.nan],
            "Volume": [10.0, np.nan, np.nan],
        }, index=idx)
        cleaned = market_data.clean_history(hist)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned["Volume"].tolist(), [10.0, 0.0])

    def test_previous_close_uses_quote_when_history_has_one_bar(self):
        one_bar = pd.DataFrame({"Close": [110.0]})
        ticker = SimpleNamespace(fast_info=SimpleNamespace(previous_close=100.0))
        self.assertEqual(market_data.previous_close(ticker, one_bar), 100.0)
        two_bars = pd.DataFrame({"Close": [105.0, 110.0]})
        self.assertEqual(market_data.previous_close(ticker, two_bars), 105.0)


class RiskAnalyticsTests(unittest.TestCase):
    def test_parametric_var_needs_no_scipy(self):
        with patch.dict(sys.modules, {"scipy": None, "scipy.stats": None}):
            result = risk_analytics.calculate_var([10, -5, 3, -20, 8, -1, 4], 0.95, "parametric")
        self.assertGreater(result["var_amount"], 0)

    def test_correlation_of_flat_series_is_finite(self):
        corr = risk_analytics.correlation_matrix({"A": [5] * 10, "B": list(range(1, 11))})
        self.assertTrue(np.isfinite(np.array(corr["matrix"])).all())
        self.assertEqual(corr["matrix"][0][0], 1.0)


class OptimizerFrontierTests(unittest.TestCase):
    def test_frontier_is_the_non_dominated_edge(self):
        np.random.seed(1)
        returns = np.random.default_rng(1).normal(0.0005, 0.01, (120, 4))
        ef = optimizer.efficient_frontier(returns, num_portfolios=1500)
        points = ef["frontier_points"]
        self.assertGreater(len(points), 2)
        for a, b in zip(points, points[1:]):
            self.assertLessEqual(a["volatility"], b["volatility"])
            self.assertLessEqual(a["return"], b["return"])
        self.assertEqual(points[0]["volatility"], ef["min_variance"]["volatility"])


class BacktestTradeLogTests(unittest.TestCase):
    def test_backtest_returns_its_trade_log(self):
        stats = run_backtest(initial_capital=100000, days=10, symbols=["RELIANCE", "SBIN"], verbose=False)
        self.assertGreater(stats["total_trades"], 0)
        self.assertEqual(len(stats["trade_history"]), stats["total_trades"])


class MonitoringTests(unittest.TestCase):
    def test_engine_stats_read_the_risk_manager(self):
        engine = SimpleNamespace(
            rm=SimpleNamespace(state=SimpleNamespace(trade_history=[{}, {}], positions={"A": {}})),
            equity=12345.678, symbols=["A", "B"],
        )
        stats = monitoring._engine_stats(engine)
        self.assertEqual(stats["trades"], 2)
        self.assertEqual(stats["open_positions"], 1)
        self.assertEqual(stats["equity"], 12345.68)


class ChartApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.mkdtemp()
        import auth
        cls._orig_users_file = auth.USERS_FILE
        auth.USERS_FILE = os.path.join(cls._tmpdir, "users.json")
        auth.create_user("admin", "admin123", role="admin")
        from dashboard import app
        app.config["TESTING"] = True
        cls.app = app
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
        self.headers = {"X-CSRF-Token": "test-csrf"}
        patcher = patch("dashboard.save_audit_event")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_json_never_contains_nan(self):
        body = self.app.json.dumps({"a": float("nan"), "b": np.float64("inf"), "c": [np.int64(3)]})
        self.assertEqual(json.loads(body), {"a": None, "b": None, "c": [3]})

    def test_backtest_feeds_equity_curve_and_monte_carlo(self):
        resp = self.client.post("/api/backtest/run", headers=self.headers,
                                json={"capital": 100000, "days": 10, "symbols": ["RELIANCE", "SBIN"]})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        trades = data["trade_history"]
        self.assertGreater(len(trades), 4)
        self.assertEqual(len(data["equity_curve"]), len(trades) + 1)
        self.assertTrue(data["strategy_breakdown"])

        mc = self.client.post("/api/backtest/monte-carlo", headers=self.headers,
                              json={"capital": 500, "simulations": 100})
        self.assertEqual(mc.status_code, 200)
        mc = mc.get_json()
        self.assertEqual(mc["source"], "backtest")
        self.assertEqual(mc["num_trades_per_sim"], len(trades))
        self.assertEqual(mc["initial_capital"], 100000)  # the backtest's, not the form's

    def test_sj_trade_history_returns_last_sj_backtest(self):
        resp = self.client.post("/api/sj/backtest", headers=self.headers,
                                json={"capital": 5000, "days": 10, "symbols": ["RELIANCE", "SBIN"]})
        self.assertEqual(resp.status_code, 200)
        backtest = resp.get_json()
        history = self.client.get("/api/sj/trade-history").get_json()
        self.assertEqual(len(history["trades"]), len(backtest["trade_history"]))
        self.assertEqual(history["equity_curve"], backtest["equity_curve"])

    def test_heatmap_day_change_is_against_previous_close(self):
        idx = pd.date_range("2026-10-01", periods=3, freq="D", tz="Asia/Kolkata")
        hist = pd.DataFrame({"Open": [90.0, 100.0, np.nan], "High": [90.0, 100.0, np.nan],
                             "Low": [90.0, 100.0, np.nan], "Close": [90.0, 100.0, np.nan],
                             "Volume": [1.0, 2.0, np.nan]}, index=idx)
        fake = SimpleNamespace(history=lambda **kwargs: hist, fast_info=SimpleNamespace(previous_close=1.0))
        market_data._cache.pop("moves_crypto", None)
        with patch("yfinance.Ticker", return_value=fake):
            resp = self.client.get("/api/heatmap?group=crypto&period=1d")
        market_data._cache.pop("moves_crypto", None)
        cells = resp.get_json()
        self.assertTrue(cells)
        self.assertEqual(cells[0]["change_pct"], 11.11)  # 100 vs 90; the NaN placeholder bar is ignored
        self.assertEqual(self.client.get("/api/heatmap?period=2y").status_code, 400)

    def test_telegram_status_does_not_send(self):
        import dashboard
        with patch.object(dashboard._telegram, "send") as send:
            resp = self.client.get("/api/alerts/telegram/status")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("configured", resp.get_json())
        send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
