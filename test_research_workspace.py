"""Tests for equity research scoring, chart bars, ticker resolution and the
dashboard workspace layouts. Network and database access are mocked."""

import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import market_data
import research
import workspace


def _statement(rows: dict, periods):
    return pd.DataFrame(rows, index=periods).T


class ScoringTests(unittest.TestCase):
    def test_scale_score_interpolates_and_clamps(self):
        points = [(0, 0), (10, 50), (20, 100)]
        self.assertEqual(research.scale_score(5, points), 25.0)
        self.assertEqual(research.scale_score(-50, points), 0.0)
        self.assertEqual(research.scale_score(99, points), 100.0)
        self.assertIsNone(research.scale_score(None, points))
        self.assertIsNone(research.scale_score(float("nan"), points))

    def test_cheap_high_quality_company_scores_positive(self):
        metrics = {"pe": 12, "forward_pe": 10, "ev_ebitda": 7, "roe": 24, "roa": 9, "operating_margin": 25,
                   "net_margin": 18, "revenue_growth": 18, "earnings_growth": 20, "revenue_cagr": 15,
                   "debt_to_equity": 0.2, "interest_coverage": 20, "return_6m": 15, "return_1y": 25,
                   "vs_200dma": 8, "rsi": 58, "volatility": 22, "max_drawdown": 15, "beta": 0.9}
        scores = research.score_factors(metrics)
        self.assertEqual(scores["view"], "Positive")
        self.assertEqual(scores["coverage"], 6)
        self.assertGreater(scores["composite"], 65)

    def test_loss_maker_scores_zero_on_pe(self):
        scores = research.score_factors({"pe": -15})
        driver = scores["factors"]["value"]["drivers"][0]
        self.assertEqual((driver["metric"], driver["score"]), ("pe", 0.0))

    def test_financials_skip_leverage_metrics(self):
        scores = research.score_factors({"debt_to_equity": 8, "current_ratio": 0.2, "roe": 15}, financial=True)
        self.assertIsNone(scores["factors"]["health"]["score"])
        self.assertIsNotNone(scores["factors"]["quality"]["score"])

    def test_missing_data_is_reported_not_guessed(self):
        scores = research.score_factors({})
        self.assertIsNone(scores["composite"])
        self.assertEqual(scores["view"], "Insufficient data")


class StatementTests(unittest.TestCase):
    def setUp(self):
        periods = [pd.Timestamp("2025-03-31"), pd.Timestamp("2024-03-31"), pd.Timestamp("2023-03-31"), pd.Timestamp("2022-03-31")]
        self.income = _statement({
            "Total Revenue": [1331.0, 1210.0, 1100.0, 1000.0],
            "Operating Income": [266.0, 230.0, 200.0, 150.0],
            "Net Income": [133.0, 120.0, 110.0, 100.0],
            "Interest Expense": [13.3, 12.0, 11.0, 10.0],
        }, periods)
        self.balance = _statement({
            "Stockholders Equity": [700.0, 630.0, 600.0, 550.0],
            "Total Debt": [210.0, 200.0, 190.0, 180.0],
            "Current Assets": [500.0, 450.0, 400.0, 380.0],
            "Current Liabilities": [250.0, 240.0, 230.0, 220.0],
            "Total Assets": [1500.0, 1400.0, 1300.0, 1200.0],
            "Cash And Cash Equivalents": [300.0, 280.0, 260.0, 240.0],
        }, periods)
        self.cashflow = _statement({"Free Cash Flow": [120.0, 100.0, 90.0, np.nan],
                                    "Operating Cash Flow": [200.0, 180.0, 170.0, 150.0]}, periods)

    def test_statement_rows_run_oldest_to_newest(self):
        rows = research.statement_table(self.income, self.balance, self.cashflow)
        self.assertEqual([r["period"] for r in rows], ["2022-03-31", "2023-03-31", "2024-03-31", "2025-03-31"])
        self.assertIsNone(rows[0]["free_cf"])

    def test_ratios_are_derived_when_yahoo_omits_them(self):
        annual = research.statement_table(self.income, self.balance, self.cashflow)
        info = {"marketCap": 2400.0, "debtToEquity": 30.0, "trailingPE": 18.0}
        m = research.build_metrics(info, annual, {"price": 100.0})
        self.assertAlmostEqual(m["roe"], round(133 / ((700 + 630) / 2) * 100, 2))
        self.assertAlmostEqual(m["current_ratio"], 2.0)
        self.assertAlmostEqual(m["debt_to_equity"], 0.3)        # Yahoo reports D/E x100
        self.assertAlmostEqual(m["fcf_yield"], 5.0)
        self.assertAlmostEqual(m["interest_coverage"], 20.0)
        self.assertAlmostEqual(m["revenue_cagr"], 10.0, places=2)  # 1000 -> 1331 over 3 years
        self.assertAlmostEqual(m["net_debt"], -90.0)
        self.assertAlmostEqual(m["earnings_yield"], round(100 / 18, 2))

    def test_implausible_ratios_are_dropped(self):
        m = research.build_metrics({"enterpriseToEbitda": 921.6, "priceToBook": -3}, [], {})
        self.assertIsNone(m["ev_ebitda"])
        self.assertIsNone(m["pb"])


class TechnicalAndInsightTests(unittest.TestCase):
    def test_uptrend_is_recognised(self):
        closes = np.linspace(100, 160, 252) + np.sin(np.arange(252)) * 0.5
        tech = research.technical_snapshot(closes)
        self.assertEqual(tech["trend"], "Uptrend")
        self.assertGreater(tech["vs_200dma"], 0)
        self.assertGreater(tech["return_1y"], 50)

    def test_short_history_returns_nothing(self):
        self.assertEqual(research.technical_snapshot([1, 2, 3]), {})

    def test_insights_cite_the_numbers(self):
        metrics = {"roe": 25.0, "pe": 55.0, "net_debt": -10.0, "vs_200dma": -12.0, "rsi": 25.0}
        out = research.build_insights(metrics, {"upside_pct": 20.0, "analysts": 12}, {}, financial=False)
        text = " ".join(out["bull"] + out["bear"] + out["watch"])
        for fragment in ("25.0%", "55.0x", "Net cash", "12.0% below", "RSI 25", "+20.0% upside"):
            self.assertIn(fragment, text)


class MarketDataTests(unittest.TestCase):
    def test_resolve_ticker(self):
        cases = {
            "RELIANCE": ("RELIANCE.NS", "NSE"), "INFY.NS": ("INFY.NS", "NSE"), "^NSEI": ("^NSEI", "INDEX"),
            "BTC-USD": ("BTC-USD", "CRYPTO"), "AAPL": ("AAPL", "US"), "NFLX": ("NFLX", "US"), "GC=F": ("GC=F", "INDEX"),
        }
        for symbol, expected in cases.items():
            self.assertEqual(market_data.resolve_ticker(symbol), expected, symbol)

    def test_dividend_yield_prefers_rate_over_ambiguous_field(self):
        self.assertEqual(market_data.dividend_yield_pct({"dividendRate": 6.0, "dividendYield": 0.51}, 1200.0), 0.5)
        self.assertEqual(market_data.dividend_yield_pct({"trailingAnnualDividendYield": 0.0123}), 1.23)
        self.assertIsNone(market_data.dividend_yield_pct({}))

    def test_chart_bars_resample_4h_drop_nan_and_use_exchange_time(self):
        idx = pd.date_range("2026-10-01 09:15", periods=7, freq="1h", tz="Asia/Kolkata")
        hist = pd.DataFrame({"Open": [1, 2, 3, 4, 5, 6, np.nan], "High": [2, 3, 4, 5, 6, 7, np.nan],
                             "Low": [0.5, 1, 2, 3, 4, 5, np.nan], "Close": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, np.nan],
                             "Volume": [10, 10, 10, 10, 10, 10, 10]}, index=idx)
        fake = SimpleNamespace(history=lambda **kw: hist)
        market_data._cache.pop("chart_TEST_4h", None)
        with patch.object(market_data, "resolve_ticker", return_value=("TEST.NS", "NSE")), \
                patch.object(market_data.yf, "Ticker", return_value=fake):
            data = market_data.get_chart_bars("TEST", "4h")
        market_data._cache.pop("chart_TEST_4h", None)
        bars = data["bars"]
        self.assertEqual(len(bars), 2)                     # 08:00-12:00 and 12:00-16:00 buckets
        self.assertEqual((bars[0]["open"], bars[0]["close"], bars[0]["volume"]), (1.0, 3.5, 30.0))
        self.assertEqual(bars[1]["close"], 6.5)            # the NaN 15:15 bar was dropped
        first = pd.Timestamp("2026-10-01 08:00", tz="Asia/Kolkata")
        self.assertEqual(bars[0]["time"], int(first.timestamp()) + 19800)

    def test_unknown_interval_is_rejected(self):
        self.assertIn("error", market_data.get_chart_bars("RELIANCE", "2d"))


class WorkspaceLayoutTests(unittest.TestCase):
    def test_presets_are_valid_layouts(self):
        for name, preset in workspace.PRESETS.items():
            workspace.validate_layout({"mode": "custom", "widgets": preset["widgets"]})

    def test_normalizes_and_rejects_bad_input(self):
        clean = workspace.validate_layout({"mode": "custom", "widgets": [
            {"id": "a1", "type": "mini_chart", "w": "l", "h": "tall", "config": {"symbol": " infy ", "interval": "1h", "junk": 1}},
            {"id": "a2", "type": "watchlist", "config": {"symbols": ["tcs", "TCS", "aapl"]}},
        ]})
        self.assertEqual(clean["widgets"][0]["config"], {"symbol": "INFY", "interval": "1h"})
        self.assertEqual(clean["widgets"][1]["config"], {"symbols": ["TCS", "AAPL"]})
        self.assertEqual((clean["widgets"][1]["w"], clean["widgets"][1]["h"]), ("m", "medium"))
        bad = [
            {"mode": "fancy"},
            {"widgets": [{"id": "x", "type": "nope"}]},
            {"widgets": [{"id": "x", "type": "equity"}, {"id": "x", "type": "equity"}]},
            {"widgets": [{"id": "Bad Id!", "type": "equity"}]},
            {"widgets": [{"id": "x", "type": "equity", "w": "huge"}]},
            {"widgets": [{"id": "x", "type": "mini_chart", "config": {"symbol": "<script>"}}]},
            {"widgets": [{"id": "x", "type": "kpi", "config": {"metric": "secret"}}]},
            {"widgets": [{"id": f"w{i}", "type": "equity"} for i in range(workspace.MAX_WIDGETS + 1)]},
        ]
        for layout in bad:
            with self.assertRaises(ValueError, msg=str(layout)[:80]):
                workspace.validate_layout(layout)

    def test_layouts_are_stored_per_user(self):
        store = {}
        with patch.object(workspace, "get_setting", side_effect=lambda k, d=None: store.get(k, d)), \
                patch.object(workspace, "set_setting", side_effect=lambda k, v: store.__setitem__(k, v)):
            workspace.save_layout("alice", {"mode": "custom", "widgets": [{"id": "e", "type": "equity"}]})
            self.assertEqual(workspace.load_layout("alice")["mode"], "custom")
            self.assertEqual(workspace.load_layout("bob")["mode"], "classic")
            store["workspace_layout:carol"] = {"mode": "custom", "widgets": [{"id": "x", "type": "gone"}]}
            self.assertEqual(workspace.load_layout("carol"), workspace.default_layout())


class ResearchRouteTests(unittest.TestCase):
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
        self.store = {}
        for target, fn in (("workspace.get_setting", lambda k, d=None: self.store.get(k, d)),
                           ("workspace.set_setting", lambda k, v: self.store.__setitem__(k, v)),
                           ("dashboard.save_audit_event", lambda *a, **k: None)):
            p = patch(target, side_effect=fn)
            p.start()
            self.addCleanup(p.stop)

    def test_pages_render(self):
        for path in ("/chart", "/research", "/"):
            self.assertEqual(self.client.get(path).status_code, 200, path)

    def test_layout_round_trip_requires_csrf(self):
        layout = {"mode": "custom", "widgets": [{"id": "k1", "type": "kpi", "w": "s", "h": "short", "config": {"metric": "drawdown"}}]}
        self.assertEqual(self.client.put("/api/workspace/layout", json=layout).status_code, 403)
        resp = self.client.put("/api/workspace/layout", json=layout, headers={"X-CSRF-Token": "test-csrf"})
        self.assertEqual(resp.status_code, 200)
        got = self.client.get("/api/workspace/layout").get_json()
        self.assertEqual(got["layout"]["widgets"][0]["config"], {"metric": "drawdown"})
        self.assertIn("active_trader", got["presets"])
        bad = self.client.put("/api/workspace/layout", json={"widgets": [{"id": "x", "type": "nope"}]},
                              headers={"X-CSRF-Token": "test-csrf"})
        self.assertEqual(bad.status_code, 400)

    def test_chart_and_research_validate_inputs(self):
        self.assertEqual(self.client.get("/api/chart/RELIANCE?interval=2d").status_code, 400)
        self.assertEqual(self.client.get("/api/chart/<bad>").status_code, 400)
        with patch("market_data.get_chart_bars", return_value={"bars": [{"time": 1, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 0}]}):
            self.assertEqual(self.client.get("/api/chart/RELIANCE?interval=1h").status_code, 200)
        with patch("research.analyze", return_value={"error": "No data for ZZZ"}):
            self.assertEqual(self.client.get("/api/research/ZZZ").status_code, 404)

    def test_custom_peers_are_validated(self):
        self.assertEqual(self.client.get("/api/research/TCS/peers?symbols=INFY,<x>").status_code, 400)
        with patch("research.peer_comparison", return_value=[{"symbol": "TCS"}, {"symbol": "INFY"}]) as peers:
            resp = self.client.get("/api/research/TCS/peers?symbols=infy,wipro")
        self.assertEqual(resp.get_json()["basis"], "custom")
        peers.assert_called_once_with("TCS", ["INFY", "WIPRO"])


if __name__ == "__main__":
    unittest.main()
