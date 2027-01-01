"""AI desk calibration: confidence is judged against how often each agent was right."""

import numpy as np
import pytest

import desk_calibration as dc

pytestmark = [pytest.mark.unit]


def _run(alpha, **agents):
    state = {"analysts": {}}
    for name, (stance, conf) in agents.items():
        if name in ("technical", "fundamentals", "news", "sentiment"):
            state["analysts"][name] = {"stance": stance, "confidence": conf}
        elif name == "portfolio_manager":
            state["decision"] = {"rating": stance, "confidence": conf}
        elif name == "research_manager":
            state["research_plan"] = {"recommendation": stance, "conviction": conf}
        elif name == "trader":
            state["trader"] = {"action": stance, "conviction": conf}
    return {"alpha_pct": alpha, "state": state}


def test_rightness_rules():
    assert dc.is_right(1, 0.5, 2.0) and not dc.is_right(1, -0.5, 2.0)
    assert dc.is_right(-1, -3.0, 2.0)
    assert dc.is_right(0, 1.5, 2.0) and not dc.is_right(0, -2.5, 2.0)


def test_wilson_interval_is_wide_for_small_samples():
    lo, hi = dc.wilson(6, 8)
    assert lo < 0.5 < hi
    lo, hi = dc.wilson(600, 800)
    assert 0.72 < lo < hi < 0.78


def test_an_overconfident_agent_is_called_out():
    rng = np.random.default_rng(0)
    runs = [_run(a, news=("bullish" if rng.random() < 0.5 else "bearish", 0.9)) for a in rng.normal(0, 5, 80)]
    news = next(a for a in dc.calibration(runs)["agents"] if a["agent"] == "news")
    assert news["verdict"] == "OVERCONFIDENT"
    assert news["overconfidence"] > 0.25 and news["brier"] > 0.25


def test_an_honest_informative_agent_is_calibrated_with_skill():
    rng = np.random.default_rng(1)
    runs = []
    for _ in range(200):
        conf = float(rng.choice([0.55, 0.9]))
        alpha = float(rng.normal(0, 4)) or 0.1
        right = rng.random() < conf
        sign = np.sign(alpha) if right else -np.sign(alpha)
        runs.append(_run(alpha, technical=("bullish" if sign > 0 else "bearish", conf)))
    tech = next(a for a in dc.calibration(runs)["agents"] if a["agent"] == "technical")
    assert tech["verdict"] == "CALIBRATED"
    assert tech["skill"] > 0
    buckets = {b["from"]: b for b in tech["reliability"]}
    assert buckets[0.8]["observed"] > buckets[0.5]["observed"]


def test_verdicts_wait_for_enough_calls():
    runs = [_run(1.0, portfolio_manager=("Buy", 0.99)) for _ in range(dc.MIN_CALLS - 1)]
    pm = next(a for a in dc.calibration(runs)["agents"] if a["agent"] == "portfolio_manager")
    assert pm["verdict"] == "NOT_ENOUGH_CALLS" and pm["calls"] == dc.MIN_CALLS - 1


def test_every_role_is_read_from_the_run_state():
    run = _run(3.0, technical=("bullish", 0.6), fundamentals=("neutral", 0.5), news=("bearish", 0.7),
               sentiment=("bullish", 0.4), research_manager=("Overweight", 0.6), trader=("Buy", 0.7),
               portfolio_manager=("Hold", 0.5))
    calls = {a for a, _, _ in dc._calls(run)}
    assert calls == set(dc.AGENTS)


def test_bad_confidence_values_are_ignored():
    run = _run(1.0, technical=("bullish", None), news=("bullish", 1.7), sentiment=("bullish", float("nan")))
    assert dc._calls(run) == []


def test_unsettled_runs_are_skipped_and_headline_says_so():
    out = dc.calibration([{"alpha_pct": None, "state": {}}])
    assert out["settled_runs"] == 0 and "No settled" in out["headline"]


def test_store_reader_answers_with_no_runs():
    assert dc.desk_calibration()["settled_runs"] >= 0
