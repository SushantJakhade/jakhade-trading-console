"""Backtest honesty score: the statistics are right and the grade punishes what it should."""

import math

import numpy as np
import pytest

import honesty
import sj_swing

pytestmark = [pytest.mark.trading, pytest.mark.unit]


def test_probabilistic_sharpe_rises_with_edge_and_sample_length():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, 2000)
    assert honesty.probabilistic_sharpe(noise + 0.0015) > 0.99
    assert honesty.probabilistic_sharpe(noise - noise.mean()) == pytest.approx(0.5, abs=0.02)
    short = honesty.probabilistic_sharpe(noise[:100] - noise[:100].mean() + 0.0015)
    assert short < honesty.probabilistic_sharpe(noise - noise.mean() + 0.0015)


def test_fat_left_tails_lower_confidence_at_the_same_sharpe():
    rng = np.random.default_rng(1)
    normal = rng.normal(0.001, 0.01, 1500)
    crashes = normal.copy()
    crashes[::100] -= 0.06           # rare large losses, negative skew
    crashes += (normal.mean() - crashes.mean())
    crashes *= normal.std() / crashes.std()
    assert honesty.probabilistic_sharpe(crashes, 0.02) < honesty.probabilistic_sharpe(normal, 0.02)


def test_expected_max_sharpe_grows_with_trials():
    assert honesty.expected_max_sharpe(1, 0.01) == 0.0
    values = [honesty.expected_max_sharpe(n, 0.01) for n in (2, 10, 100, 1000)]
    assert values == sorted(values) and values[0] > 0


def test_deflated_sharpe_falls_as_more_configurations_are_tried():
    rng = np.random.default_rng(2)
    rets = rng.normal(0.0008, 0.01, 2000)
    one = honesty.deflated_sharpe(rets, 1, 0.25)
    many = honesty.deflated_sharpe(rets, 500, 0.25)
    assert one["dsr"] == pytest.approx(one["psr"])
    assert many["dsr"] < one["dsr"]
    assert many["hurdle_annual_sharpe"] > 0


def test_correlated_configurations_count_as_fewer_trials():
    assert honesty.effective_trials(500, 0.0) == 500
    assert honesty.effective_trials(500, 1.0) == 1
    assert 1 < honesty.effective_trials(500, 0.9) < 60


def test_breakeven_cost_multiplier_bisects_to_zero_pnl():
    # P&L = 100 - 40 * m crosses zero at m = 2.5.
    assert honesty.breakeven_cost_multiplier(lambda m: 100 - 40 * m) == pytest.approx(2.5, abs=0.08)
    assert honesty.breakeven_cost_multiplier(lambda m: -1) is None
    assert honesty.breakeven_cost_multiplier(lambda m: 1e9) == 10.0


def test_trial_registry_counts_distinct_configurations_once():
    name = "QA_REGISTRY_TEST"
    honesty.record_trial(name, {"dip": -0.08}, 1.0, 1000, 100)
    honesty.record_trial(name, {"dip": -0.08}, 1.1, 1000, 100)   # same config, rerun
    honesty.record_trial(name, {"dip": -0.09}, 0.7, 1000, 90)
    honesty.record_trial(name, {"dip": -0.10}, float("nan"), 1000, 80)
    stats = honesty.trial_stats(name)
    assert stats["configs"] == 3
    assert stats["sharpe_variance"] is None          # only two finite Sharpes
    honesty.record_trial(name, {"dip": -0.11}, 0.4, 1000, 70)
    assert honesty.trial_stats(name)["sharpe_variance"] == pytest.approx(np.var([1.1, 0.7, 0.4], ddof=1))


def test_config_hash_ignores_key_order():
    assert honesty.config_hash({"a": 1, "b": 2}) == honesty.config_hash({"b": 2, "a": 1})
    assert honesty.config_hash({"a": 1}) != honesty.config_hash({"a": 2})


def test_generated_prices_can_never_score_above_f():
    trades = [{"pnl": 50.0 + (i % 3)} for i in range(400)]     # a "perfect" strategy
    curve = list(np.cumsum([100000] + [t["pnl"] for t in trades]))
    report = honesty.score_generic_backtest({"trade_history": trades, "equity_curve": curve},
                                            "QA_GENERATED", real_data=False)
    assert report["grade"] == "F"
    assert any("generated" in c.lower() for c in report["capped_by"])
    assert next(c for c in report["checks"] if c["key"] == "real_data")["status"] == "fail"


def test_a_handful_of_trades_fails_the_sample_check():
    trades = [{"pnl": 10.0}, {"pnl": -5.0}, {"pnl": 12.0}]
    report = honesty.score_generic_backtest({"trade_history": trades}, "QA_FEW", real_data=True)
    assert next(c for c in report["checks"] if c["key"] == "sample_size")["status"] == "fail"
    assert next(c for c in report["checks"] if c["key"] == "multiple_testing")["status"] == "not_tested"


def test_no_a_while_multiple_testing_fails():
    checks = [{"key": "multiple_testing", "status": "fail", "weight": 1},
              {"key": "sample_size", "status": "pass", "weight": 19}]
    report = honesty._grade(checks, [])
    assert report["score"] == 84 and report["grade"] == "B" and report["capped_by"]
    checks[0]["status"] = "warn"
    assert honesty._grade(checks, [])["grade"] == "A"


def test_grade_caps_override_the_points():
    checks = [honesty._check("a", "A", honesty.PASS, 1, None, "", "")]
    assert honesty._grade(checks, [])["grade"] == "A"
    capped = honesty._grade(checks, [(39, "reason")])
    assert capped["score"] == 39 and capped["grade"] == "F" and capped["capped_by"] == ["reason"]


@pytest.fixture(scope="module")
def sj_report():
    from marketdata import swing_history
    return honesty.score_sj_swing(swing_history(symbols=25, n=1300))


def test_sj_report_runs_every_check_with_evidence(sj_report):
    keys = [c["key"] for c in sj_report["checks"]]
    assert keys == ["real_data", "multiple_testing", "out_of_sample", "replication", "sample_size", "cost_fragility",
                    "stability", "real_edge", "consistency", "benchmark", "survivorship"]
    for c in sj_report["checks"]:
        assert c["status"] in ("pass", "warn", "fail", "not_tested")
        assert c["evidence"]
    assert sj_report["grade"] in "ABCDF" and 0 <= sj_report["score"] <= 100
    assert sj_report["summary"].startswith(f"Grade {sj_report['grade']}")


def test_sj_report_counts_the_research_search(sj_report):
    trials = sj_report["trials"]
    counted = sum(study.get("configs", 0) for study in sj_swing.RESEARCH_SNAPSHOT.values() if isinstance(study, dict))
    assert trials["prior_research"] == counted >= 576 + 85 + 56
    assert trials["total"] >= trials["prior_research"]
    assert 1 <= trials["effective"] <= trials["total"]
    dsr = sj_report["deflated_sharpe"]
    assert 0 <= dsr["dsr"] <= dsr["psr"] + 1e-9 <= 1 + 1e-9
    assert math.isfinite(dsr["avg_correlation"])


def test_survivorship_is_always_flagged_for_today_universe(sj_report):
    assert next(c for c in sj_report["checks"] if c["key"] == "survivorship")["status"] == "warn"


def _with_replication(change):
    """The SJ report on a small market, with the recorded replication edited."""
    import copy

    from marketdata import swing_history
    research = copy.deepcopy(sj_swing.RESEARCH_SNAPSHOT)
    change(research)
    report = honesty.score_sj_swing(swing_history(symbols=10, n=700), research=research, variants=[], control={"n": 0})
    return next(c for c in report["checks"] if c["key"] == "replication")


def test_replication_needs_every_sample_to_agree():
    """Unseen years and other markets either back the rules or count against them."""
    assert _with_replication(lambda r: None)["status"] == "pass"

    def one_market_loses(r):
        r["replication"]["us_large_caps"][1]["avg_trade_pct"] = -0.1
    assert _with_replication(one_market_loses)["status"] == "fail"

    def random_does_as_well(r):
        r["replication"]["unseen_years"]["random_entry_pct"] = 0.7
    assert _with_replication(random_does_as_well)["status"] == "fail"

    def thin_evidence(r):
        r["replication"]["unseen_years"]["t_stat"] = 2.4
    assert _with_replication(thin_evidence)["status"] == "warn"
    assert _with_replication(lambda r: r.pop("replication"))["status"] == "not_tested"


def test_ranking_changes_which_dips_are_bought_not_which_qualify():
    from dataclasses import replace

    from marketdata import swing_history
    history = swing_history(symbols=30, n=900)
    fall = replace(sj_swing.SwingParams(), slots=1, panic_breadth=0, dip_threshold=-0.05)
    panel = sj_swing.build_panel(history, fall)
    crowded = [k for k in range(201, 899) if sj_swing.breadth(panel, k, fall) >= 4]
    assert crowded
    for k in crowded:
        by_fall = sj_swing.candidates(panel, k, fall)
        by_atr = sj_swing.candidates(panel, k, replace(fall, rank_by="atr"))
        assert sorted(by_fall) == sorted(by_atr)
        assert [dip for _, dip, _ in by_fall] == sorted(dip for _, dip, _ in by_fall)
        assert [depth for _, _, depth in by_atr] == sorted(depth for _, _, depth in by_atr)
    with pytest.raises(ValueError):
        replace(fall, rank_by="alphabet").validate()
