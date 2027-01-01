"""Risk and performance figures that used to be wrong, each checked against a sum done the plain way."""

import io
import math
from contextlib import redirect_stdout

import numpy as np
import pytest

import dashboard
import evolution
import monte_carlo
import reports
import risk_analytics as ra

pytestmark = [pytest.mark.trading, pytest.mark.unit]


# ── profit factor ────────────────────────────────────────

def test_a_profit_factor_without_a_loss_has_no_limit():
    assert ra.profit_factor(300, 150) == 2.0 and ra.profit_factor(0, 150) == 0.0 and ra.profit_factor(0, 0) == 0.0
    assert ra.profit_factor(318.2, 0) is None                    # was shown as 318.2 on one page and 0 on others
    assert ra.pf_number(None) == math.inf and ra.pf_number(0.4) == 0.4


@pytest.mark.parametrize("gain", [0.5, 318.2])
def test_evolution_does_not_score_a_winner_by_the_size_of_its_rupees(gain):
    """Half a rupee won and nothing lost was read as a profit factor of 0.5, a losing record."""
    stats = evolution.analyze_trades([{"strategy": "ORB", "symbol": "SBIN", "pnl": gain}] * 6)["strategies"]["ORB"]
    assert stats["profit_factor"] is None and stats["action"] == "promote"


def test_reports_and_strategy_table_say_there_was_no_loss():
    trades = [{"strategy": "ORB", "symbol": "SBIN", "pnl": 100.0, "side": "LONG"}] * 3
    assert dashboard._strategy_stats_from_trades(trades)["ORB"]["profit_factor"] is None
    page = reports.html_report(trades)
    assert page.count("∞") == 2 and "None" not in page               # the summary and the strategy's row


def test_printed_backtest_reports_survive_a_run_without_a_loss():
    import backtest
    import multiframe_backtest
    stats = {k: 1.0 for k in ("current_capital", "total_pnl", "total_return_pct", "win_rate_pct", "avg_win", "avg_loss",
                              "max_drawdown_pct", "sharpe_approx")}
    stats |= {"total_trades": 3, "profit_factor": None, "max_consecutive_wins": 3, "max_consecutive_losses": 0, "compound_level": 1}
    with redirect_stdout(io.StringIO()) as out:
        backtest._print_report(stats, 1000, 10)
        multiframe_backtest._print_multiframe_report({"5m": stats, "15m": {**stats, "profit_factor": 1.4}}, 1000, 10)
    assert "inf" in out.getvalue() and "Best Profit Factor:    5m" in out.getvalue()


# ── value at risk, drawdown, ratios ──────────────────────

def test_var_is_a_share_of_the_account_and_never_a_gain():
    pnls = [-100.0] * 10 + [50.0] * 90
    var = ra.calculate_var(pnls, 0.95, capital=20_000)
    assert var["var_amount"] == 100.0 and var["var_pct"] == 0.5
    always_up = [10.0, 20.0, 30.0]
    assert ra.calculate_var(always_up, 0.95, capital=1000)["var_amount"] == 0 == ra.calculate_cvar(always_up)
    assert ra.calculate_var(always_up, 0.95, "parametric", 1000)["var_amount"] == 0


def test_recovery_is_measured_from_the_deepest_point():
    #          high  ....deepest....  back      a small dip, still open
    curve = [100, 110, 104, 99, 105, 111, 108]
    dd = ra.drawdown_analysis(curve)
    assert dd["max_drawdown"] == 10.0 and dd["recovery_time"] == 2 and dd["max_dd_duration"] == 3
    assert ra.drawdown_analysis([100, 90, 95])["recovery_time"] is None         # not back yet
    assert ra.drawdown_analysis([100, 101, 102])["max_dd_duration"] == 0


def test_yearly_ratios_count_days_and_not_trades():
    # 30 weekdays from Thu 1 Oct 2026; results on some of them, one of them a Saturday.
    results = {"2026-10-01": 500.0, "2026-10-08": -200.0, "2026-10-17": 300.0, "2026-11-02": -100.0, "2026-11-11": 250.0}
    daily, equity = [], 100_000.0
    for day in np.arange("2026-10-01", "2026-11-12", dtype="datetime64[D]"):
        pnl = results.get(str(day), 0.0)
        if np.is_busday(day) or pnl:
            daily.append(pnl / equity)
            equity += pnl
    daily = np.array(daily)
    got = ra.yearly_ratios(results, 100_000)
    assert got["days"] == len(daily) == 31
    assert got["sharpe"] == round(daily.mean() / daily.std(ddof=1) * math.sqrt(252), 2)
    assert got["sortino"] == round(daily.mean() / daily[daily < 0].std(ddof=1) * math.sqrt(252), 2)


def test_too_few_days_give_no_yearly_ratio():
    assert ra.yearly_ratios({"2026-10-01": 5.0, "2026-10-05": -3.0}, 1000) == {"sharpe": None, "sortino": None, "days": 3}
    assert ra.yearly_ratios({}, 1000)["sharpe"] is None
    assert ra.yearly_ratios({"2026-10-01": -2000.0, "2026-12-01": 5.0}, 1000)["sharpe"] is None        # the account went to zero


def test_analytics_books_results_on_the_day_they_closed(admin_client, monkeypatch):
    trades = [{"symbol": "SBIN", "side": "LONG", "strategy": "ORB", "pnl": 100.0, "entry_time": "2026-10-01 10:00:00", "exit_time": "2026-10-05 11:00:00"},
              {"symbol": "SBIN", "side": "LONG", "strategy": "ORB", "pnl": -40.0, "entry_time": "2026-10-05 10:00:00", "exit_time": "2026-10-05 15:00:00"},
              {"symbol": "ITC", "side": "SHORT", "strategy": "ORB", "pnl": 0.0, "entry_time": "2026-10-06 10:00:00", "exit_time": "2026-10-06 15:00:00"}]
    monkeypatch.setattr(dashboard, "_account_trades", lambda: (trades, 100_000))
    got = admin_client.get("/api/analytics/summary").get_json()
    assert got["daily_pnl"] == {"2026-10-05": 60.0, "2026-10-06": 0.0}
    assert got["expectancy"] == 20.0 and got["sharpe_ratio"] is None and got["days_covered"] == 2


def test_risk_score_measures_the_fall_from_where_the_account_started(admin_client, monkeypatch):
    """It began from today's capital, so an account that had lost half looked half as risky."""
    trades = [{"symbol": "SBIN", "pnl": -10_000.0}, {"symbol": "ITC", "pnl": 90_000.0}]
    monkeypatch.setattr(dashboard, "_account_trades", lambda: (trades, 100_000))
    got = admin_client.get("/api/risk/summary").get_json()
    assert got["drawdown"]["max_drawdown"] == 10.0
    assert got["risk_score"]["components"]["drawdown_risk"] == 12.5          # 10% of the 20% that scores full marks


# ── Monte Carlo ──────────────────────────────────────────

def one_trade_at_a_time(pnls, capital, sims, trades, seed=42):
    rng, ends, falls, lows = np.random.RandomState(seed), [], [], []
    for _ in range(sims):
        level = peak = low = capital
        fall = 0.0
        for pnl in rng.choice(pnls, size=trades):
            level = max(0.0, level + pnl)
            peak, low = max(peak, level), min(low, level)
            fall = max(fall, (peak - level) / peak)
        ends.append(level)
        falls.append(fall * 100)
        lows.append(low)
    return np.array(ends), np.array(falls), np.array(lows)


@pytest.mark.parametrize("name, mean, spread, block", [
    ("steady", 3, 20, 1_000_000), ("goes broke", -12, 120, 1_000_000), ("split into blocks", 1, 60, 500), ("one at a time", -4, 90, 1)])
def test_simulation_matches_one_trade_at_a_time(monkeypatch, name, mean, spread, block):
    monkeypatch.setattr(monte_carlo, "_BLOCK", block)
    pnls = list(np.random.default_rng(5).normal(mean, spread, 70).round(2))
    ends, falls, lows = one_trade_at_a_time(pnls, 1000.0, 120, 70)
    got = monte_carlo.run_monte_carlo(pnls, 1000.0, 120)
    assert got["worst_case"] == round((ends.min() / 1000 - 1) * 100, 2)
    assert got["median_return"] == round(float(np.median(ends / 1000 - 1)) * 100, 2)
    assert got["mean_max_drawdown"] == round(falls.mean(), 2)
    assert got["risk_of_ruin_pct"] == round((lows < 500).mean() * 100, 1)
    assert (name == "goes broke") <= (ends.min() == 0)
    assert got["worst_curve"][0] == 1000 and got["worst_curve"][-1] == round(ends.min())
    assert got["median_curve"][-1] == round(np.sort(ends)[60])
    assert [curve[-1] for curve in got["equity_curves"]] == [round(e) for e in ends[:50]]


def test_long_histories_send_short_paths_and_leave_the_shared_random_state_alone():
    np.random.seed(1)
    expected = np.random.random(3)
    np.random.seed(1)
    got = monte_carlo.run_monte_carlo([1.0, -1.0, 2.0] * 2000, 100_000, 100)
    assert (np.random.random(3) == expected).all()               # it used to reseed every other user of numpy's random numbers
    assert {len(c) for c in got["equity_curves"]} == {monte_carlo.PATH_POINTS} and got["num_trades_per_sim"] == 6000


def test_the_report_shows_the_trades_of_the_account(admin_client, monkeypatch):
    # It used to read a table that is filled once, on the first start, and never again.
    trades = [{"symbol": "SBIN", "strategy": "ORB", "side": "LONG", "entry": 800.0, "exit": 810.5, "pnl": 105.0, "exit_time": "2026-12-23T15:01:22"},
              {"symbol": "ADA-USD", "strategy": "ORB", "side": "SHORT", "entry": 0.133217, "exit": 0.14, "pnl": -2222.75, "exit_time": "2026-12-24T09:30:00"}]
    monkeypatch.setattr(dashboard, "_account_trades", lambda: (trades, 100_000))
    page = admin_client.get("/report").get_data(as_text=True)
    assert "-₹2,117.75" in page and "<td>0.13322</td><td>0.14</td>" in page and "2026-12-24 09:30" in page
    assert page.index("<td>ADA-USD</td>") < page.index("<td>SBIN</td>") and "None" not in page
    assert admin_client.get("/report.csv").get_data(as_text=True).splitlines()[1] == "SBIN,ORB,LONG,800.0,810.5,105.0,,2026-12-23T15:01:22"
