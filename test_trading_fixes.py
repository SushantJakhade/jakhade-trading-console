"""Regression tests for risk, session, cost and tribunal fixes."""

import unittest
from datetime import datetime
from unittest import mock

import numpy as np

import config as cfg
import decision_memory
import paper_trader
import trade_tribunal
from costs import round_trip_charges
from indicators import vwap
from risk_manager import RiskManager
from strategies import Signal, Side, StrategyName


def make_signal(symbol="RELIANCE", side=Side.LONG, entry=100.0, stop=98.0,
                t1=104.0, t2=108.0, confidence=0.7):
    return Signal(StrategyName.ORB, side, symbol, entry, stop, t1, t2, confidence, "test")


class CostModelTests(unittest.TestCase):
    def test_round_trip_has_positive_charges(self):
        charges = round_trip_charges(100.0, 101.0, 100)
        self.assertGreater(charges, 0)
        # Sanity: well under 1% of ~20k turnover for a discount-broker schedule.
        self.assertLess(charges, 0.01 * 20100)

    def test_costs_can_be_disabled(self):
        with mock.patch.object(cfg, "APPLY_TRANSACTION_COSTS", False):
            self.assertEqual(round_trip_charges(100.0, 101.0, 100), 0.0)


class RiskManagerFixTests(unittest.TestCase):
    def setUp(self):
        self.rm = RiskManager(initial_capital=100000, state_file=None)
        self.rm.new_day("2026-09-28")

    def test_single_share_partial_book_closes_instead_of_ghost(self):
        self.rm.open_position(make_signal(), 1)
        result = self.rm.update_position("RELIANCE", 104.5)
        self.assertEqual(result["action"], "CLOSE")
        self.assertEqual(result["reason"], "TARGET_1")
        self.assertNotIn("RELIANCE", self.rm.state.positions)

    def test_close_pnl_is_net_of_charges(self):
        self.rm.open_position(make_signal(), 10)
        result = self.rm.update_position("RELIANCE", 97.0)
        gross = (97.0 - 100.0) * 10
        self.assertLess(result["pnl"], gross)
        self.assertGreater(self.rm.state.total_charges, 0)

    def test_sizing_uses_signal_stop(self):
        with mock.patch.object(cfg, "COMPOUNDING", False), \
                mock.patch.object(cfg, "MAX_POSITION_PCT", 5.0):
            wide = self.rm.calculate_quantity(100.0, 0.5, 0, stop_loss=95.0)
            tight = self.rm.calculate_quantity(100.0, 0.5, 0, stop_loss=99.0)
        self.assertGreater(tight, wide)
        risk_amount = 100000 * cfg.RISK_PER_TRADE_PCT * (0.6 + 0.5 * 0.8)
        self.assertLessEqual(wide * 5.0, risk_amount + 5.0)

    def test_compounding_risk_is_capped(self):
        self.rm.state.capital = 100000 * 3  # level far above cap
        qty = self.rm.calculate_quantity(100.0, 1.0, 0, stop_loss=90.0)
        max_loss = qty * 10.0
        self.assertLessEqual(max_loss, self.rm.state.capital * cfg.MAX_EFFECTIVE_RISK_PCT + 10.0)

    def test_max_drawdown_is_historical_not_current(self):
        self.rm.open_position(make_signal(symbol="A"), 100)
        self.rm.update_position("A", 97.0)          # loss
        dd_after_loss = self.rm.state.max_drawdown_pct
        self.rm.open_position(make_signal(symbol="B"), 100)
        self.rm.update_position("B", 108.5)          # T1 partial
        self.rm.update_position("B", 108.5)          # T2 full
        self.assertGreater(dd_after_loss, 0)
        self.assertGreaterEqual(self.rm.get_stats()["max_drawdown_pct"], round(dd_after_loss, 2))

    def test_daily_limit_uses_session_start_equity(self):
        self.rm.state.capital = 1000.0
        self.rm.new_day("2026-09-29")
        self.rm._today.pnl = -59.0
        self.rm.state.capital = 941.0
        self.rm._mark_equity()
        # 59 < 6% of 1000 start equity; old code compared with 6% of 941 (=56.5).
        self.assertFalse(self.rm.is_day_stopped())


class SessionFixTests(unittest.TestCase):
    def test_candle_index_counts_bars_in_same_day(self):
        ts = ["2026-09-25 15:00", "2026-09-25 15:15",
              "2026-09-28 09:15", "2026-09-28 09:30", "2026-09-28 09:45"]
        self.assertEqual(paper_trader.candle_index_in_session(ts, 4, 25), 2)
        self.assertEqual(paper_trader.candle_index_in_session(ts, 2, 25), 0)

    def test_vwap_resets_on_date_change(self):
        ts = ["2026-09-25 15:15", "2026-09-28 09:15"]
        h = np.array([200.0, 101.0])
        low = np.array([198.0, 99.0])
        c = np.array([199.0, 100.0])
        v = np.array([10.0, 10.0])
        self.assertAlmostEqual(vwap(h, low, c, v, 25, timestamps=ts)[1], 100.0)

    def test_us_session_uses_new_york_calendar(self):
        # Friday 10:00 EDT = Friday 19:30 IST; Friday 15:00 EDT = Saturday 00:30 IST.
        fake = datetime(2026, 9, 25, 15, 0, tzinfo=paper_trader._ET)
        with mock.patch.object(paper_trader, "datetime") as dt:
            dt.now.side_effect = lambda tz=None: fake.astimezone(tz) if tz else fake
            self.assertTrue(paper_trader.is_market_open_for(paper_trader.MarketType.US))

    def test_panic_and_tribunal_decisions_are_recordable(self):
        self.assertIn("news_panic_blocked", decision_memory.DECISIONS)
        self.assertIn("tribunal_vetoed", decision_memory.DECISIONS)


class TribunalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.closes = 100 + np.cumsum(rng.normal(0.05, 0.3, 120))
        self.volumes = np.full(120, 1_000_000.0)

    def test_thin_edge_is_vetoed_by_cost_desk(self):
        sig = make_signal(entry=100.0, stop=99.0, t1=100.3)
        verdict = trade_tribunal.convene(sig, 50, self.closes, self.volumes, 0.5)
        self.assertEqual(verdict["verdict"], trade_tribunal.VETO)
        self.assertIn("cost", verdict["summary"])

    def test_clean_trade_is_approved(self):
        entry = float(self.closes[-1])
        sig = make_signal(entry=entry, stop=entry - 1.0, t1=entry + 2.5, t2=entry + 5)
        verdict = trade_tribunal.convene(sig, 50, self.closes, self.volumes, 0.8,
                                         session_open=entry - 0.5)
        self.assertEqual(verdict["verdict"], trade_tribunal.APPROVE, verdict["summary"])
        self.assertEqual(verdict["size_multiplier"], 1.0)

    def test_correlated_same_direction_bet_is_reduced(self):
        entry = float(self.closes[-1])
        sig = make_signal(symbol="HDFCBANK", entry=entry, stop=entry - 1.0,
                          t1=entry + 2.5, t2=entry + 5)
        twin = self.closes * 2.0  # perfectly correlated returns
        verdict = trade_tribunal.convene(
            sig, 50, self.closes, self.volumes, 0.8,
            open_positions={"ICICIBANK": {"side": "LONG"}},
            price_history={"ICICIBANK": twin},
            session_open=entry - 0.5,
        )
        self.assertEqual(verdict["verdict"], trade_tribunal.REDUCE)
        self.assertIn("ICICIBANK", verdict["summary"])

    def test_opposite_direction_hedge_is_not_penalised(self):
        entry = float(self.closes[-1])
        sig = make_signal(symbol="HDFCBANK", entry=entry, stop=entry - 1.0,
                          t1=entry + 2.5, t2=entry + 5)
        verdict = trade_tribunal.convene(
            sig, 50, self.closes, self.volumes, 0.8,
            open_positions={"ICICIBANK": {"side": "SHORT"}},
            price_history={"ICICIBANK": self.closes * 2.0},
            session_open=entry - 0.5,
        )
        self.assertNotIn("correlation", verdict["summary"])


class ClosedBarTests(unittest.TestCase):
    """Entries must only be decided on closed bars (no repainting)."""

    def test_bar_completion_uses_timeframe(self):
        start = datetime(2026, 9, 28, 9, 15, tzinfo=paper_trader._IST)
        self.assertFalse(paper_trader.is_bar_complete(start, "15m", start.replace(minute=29)))
        self.assertTrue(paper_trader.is_bar_complete(start, "15m", start.replace(minute=30)))

    def test_closed_bar_view_drops_forming_bar_only(self):
        data = {"closes": np.arange(5.0), "timestamps": list("abcde"),
                "last_price": 4.0, "last_bar_complete": False}
        view = paper_trader.closed_bar_view(data)
        self.assertEqual(len(view["closes"]), 4)
        self.assertEqual(view["timestamps"][-1], "d")
        self.assertEqual(view["last_price"], 4.0)
        self.assertEqual(len(data["closes"]), 5)  # original untouched
        data["last_bar_complete"] = True
        self.assertIs(paper_trader.closed_bar_view(data), data)

    def _engine(self, data):
        engine = object.__new__(paper_trader.PaperTradingEngine)
        engine.rm = RiskManager(initial_capital=100000, state_file=None)
        engine.agg = mock.Mock()
        engine.agg.evaluate_all.return_value = []
        engine.panic_sentinel = mock.Mock()
        engine.panic_sentinel.decision_for_new_entry.return_value = {"allowed": True, "reason": ""}
        engine._current_data = {"RELIANCE": data}
        engine._last_signal_bar = {}
        engine._disabled_strategies = set()
        engine._evolution_policy = {}
        engine._tribunal_log = []
        engine._signal_log = []
        engine.trading_mode = "paper"
        return engine

    def _payload(self, n=80, complete=False):
        closes = 100 + np.linspace(0, 5, n)
        return {
            "opens": closes.copy(), "highs": closes + 0.5, "lows": closes - 0.5,
            "closes": closes, "volumes": np.full(n, 1e6),
            "timestamps": [f"2026-09-28 {9 + i // 60:02d}:{i % 60:02d}" for i in range(n)],
            "candles_per_day": 75, "last_price": float(closes[-1]),
            "last_timestamp": "forming", "last_bar_complete": complete,
        }

    def test_strategies_never_see_forming_bar_and_run_once_per_bar(self):
        data = self._payload()
        engine = self._engine(data)
        engine._process_signals()
        seen_closes = engine.agg.evaluate_all.call_args.args[3]
        self.assertEqual(seen_closes[-1], data["closes"][-2])
        data["closes"][-1] += 50  # forming bar keeps moving
        data["last_price"] = float(data["closes"][-1])
        engine._process_signals()
        self.assertEqual(engine.agg.evaluate_all.call_count, 1)

    def test_exits_still_use_live_price_on_forming_bar(self):
        data = self._payload()
        engine = self._engine(data)
        entry = float(data["closes"][-1])
        engine.rm.open_position(make_signal(entry=entry, stop=entry - 2, t1=entry + 4, t2=entry + 8), 10)
        data["last_price"] = entry - 3  # stop breached intrabar
        engine._log_trade = mock.Mock()
        engine._process_signals()
        self.assertNotIn("RELIANCE", engine.rm.state.positions)


class BacktestSessionTests(unittest.TestCase):
    """Backtest days come from timestamps, not bar counts."""

    TS = (["2026-09-24 09:15", "2026-09-24 09:30", "2026-09-24 09:45"]   # full-ish day
          + ["2026-09-25 09:15"]                                          # half-day
          + ["2026-09-28 09:15", "2026-09-28 09:30", "2026-09-28 09:45"])

    def test_layout_follows_dates(self):
        from backtest import SessionLayout
        layout = SessionLayout(self.TS, fallback_cpd=3)
        self.assertEqual(layout.candle_in_day, [0, 1, 2, 0, 0, 1, 2])
        self.assertEqual(layout.day_index, [0, 0, 0, 1, 2, 2, 2])
        self.assertEqual(layout.last_of_day,
                         [False, False, True, True, False, False, True])
        self.assertEqual(layout.candles_per_day, 3)

    def test_layout_falls_back_without_timestamps(self):
        from backtest import SessionLayout
        layout = SessionLayout([], fallback_cpd=3)
        self.assertEqual(layout.candle_in_day, [])

    def test_resample_never_merges_bars_across_days(self):
        from multiframe_backtest import resample_ohlcv
        n = len(self.TS)
        data = {"symbol": "X", "timestamps": self.TS, "candles_per_day": 3,
                "opens": np.arange(n, dtype=float), "highs": np.arange(n, dtype=float) + 1,
                "lows": np.arange(n, dtype=float) - 1, "closes": np.arange(n, dtype=float),
                "volumes": np.ones(n)}
        out = resample_ohlcv(data, 2)
        # Day 1: [0,1],[2]; half-day: [3]; day 3: [4,5],[6]
        self.assertEqual(list(out["closes"]), [1.0, 2.0, 3.0, 5.0, 6.0])
        self.assertEqual(out["timestamps"][2], "2026-09-25 09:15")

    def test_synthetic_backtests_still_run(self):
        import io
        import contextlib
        from backtest import run_backtest
        with contextlib.redirect_stdout(io.StringIO()):
            stats = run_backtest(initial_capital=100000, days=5, symbols=["RELIANCE"], verbose=False)
        self.assertIn("total_trades", stats)
        self.assertEqual(stats["open_positions"], 0)  # every day ends flat


if __name__ == "__main__":
    unittest.main()
