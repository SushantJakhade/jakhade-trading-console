"""Ghost ledger: blocked setups are the exact trades a removed gate would add, and gates are graded honestly."""

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import reference_sj_engine as reference

import ghost_ledger
import sj_engine
import sj_swing

pytestmark = [pytest.mark.trading, pytest.mark.unit]

VARIANTS = [
    sj_swing.SwingParams(),
    replace(sj_swing.SwingParams(), entry="close"),
    replace(sj_swing.SwingParams(), stop_atr=0.0),
    replace(sj_swing.SwingParams(), confirm_upper_half=True),
    replace(sj_swing.SwingParams(), slots=3),
]


@pytest.fixture(scope="module")
def history():
    from marketdata import swing_history
    return swing_history(symbols=30, n=1200)


@pytest.mark.parametrize("params", VARIANTS, ids=lambda p: f"{p.entry}-stop{p.stop_atr}-c{p.confirm_upper_half}-s{p.slots}")
def test_ghost_tracking_leaves_the_backtest_unchanged(history, params):
    plain = sj_swing.backtest(history, params)
    ghosts = []
    tracked = sj_swing.backtest(history, params, ghosts=ghosts)
    assert json.dumps(plain, sort_keys=True, default=str) == json.dumps(tracked, sort_keys=True, default=str)
    assert ghosts, "a 30-stock, 1200-day sample always has blocked setups"


@pytest.mark.parametrize("params", VARIANTS, ids=lambda p: f"{p.entry}-stop{p.stop_atr}-c{p.confirm_upper_half}-s{p.slots}")
def test_ghost_trade_reproduces_every_real_trade(history, params):
    """Every trade the backtest books leaves where the one-trade-at-a-time follower says it should."""
    result = sj_swing.backtest(history, params)
    panel = reference.build_panel(history, params)
    assert result["trade_history"]
    for trade in result["trade_history"]:
        col = panel.symbols.index(trade["symbol"])
        entry_k = panel.dates.get_loc(pd.Timestamp(trade["entry_time"]))
        signal_k = entry_k - 1 if params.entry == "open" else entry_k
        ghost = reference.ghost_trade(panel, col, signal_k, params)
        assert ghost is not None
        assert panel.dates[ghost["exit_k"]].strftime("%Y-%m-%d") == trade["exit_time"]
        assert ghost["reason"] == trade["reason"]
        assert round(ghost["exit"], 4) == trade["exit"]
        assert round(ghost["entry"], 4) == trade["entry"]


def test_only_sole_blockers_are_counted(history):
    params = sj_swing.SwingParams()
    panel = sj_swing.build_panel(history, params)
    bars, cols, gates = sj_engine.find_blocked(panel.market, params, 250, len(panel.dates) - 1)
    assert len(bars)
    for k, col, gate in zip(bars, cols, gates):
        assert panel.dip[k, col] <= params.dip_threshold
        regime_ok = bool(panel.market_ok[k])
        trend_ok = panel.C[k, col] > panel.sma_trend[k, col]
        assert (regime_ok, trend_ok).count(False) == 1
        assert sj_swing._FILTER_GATES[gate] == ("market_regime" if not regime_ok else "trend_filter")


def test_one_ghost_per_stock_and_gate_until_it_exits(history):
    ghosts = []
    sj_swing.backtest(history, ghosts=ghosts)
    by_key = {}
    for g in ghosts:
        by_key.setdefault((g["gate"], g["symbol"]), []).append(g)
    for items in by_key.values():
        items.sort(key=lambda g: g["signal_date"])
        for prev, nxt in zip(items, items[1:]):
            assert nxt["signal_date"] > prev["exit_time"]


def test_ghosts_are_charged_in_full_at_the_slot_notional(history):
    params = sj_swing.SwingParams()
    ghosts = []
    sj_swing.backtest(history, params, capital=100000, ghosts=ghosts)
    notional = 100000 / params.slots
    for g in ghosts[:50]:
        assert g["quantity"] == int(notional / (g["entry"] * 1.002))
        gross = (g["exit"] - g["entry"]) * g["quantity"]
        assert g["pnl"] < gross + 1e-6  # charges always reduce P&L


def _ghosts(gate, returns):
    return [{"gate": gate, "return_pct": r, "pnl": r * 10} for r in returns]


def test_a_gate_blocking_losers_earns_its_keep():
    rng = np.random.default_rng(1)
    g = ghost_ledger.grade_gate("market_regime", _ghosts("market_regime", rng.normal(-1.5, 2, 80)), [0.9] * 50)
    assert g["verdict"] == "EARNS_ITS_KEEP"
    assert g["ci_high_pct"] < 0 and g["net_effect"] > 0


def test_a_gate_blocking_winners_costs_you_money():
    rng = np.random.default_rng(2)
    g = ghost_ledger.grade_gate("trend_filter", _ghosts("trend_filter", rng.normal(1.5, 2, 80)), [0.9] * 50)
    assert g["verdict"] == "COSTS_YOU_MONEY"
    assert g["ci_low_pct"] > 0 and g["net_effect"] < 0


def test_noise_has_no_clear_effect_and_small_samples_get_no_verdict():
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 3, 60)
    noise -= noise.mean()
    assert ghost_ledger.grade_gate("trend_filter", _ghosts("trend_filter", noise), [])["verdict"] == "NO_CLEAR_EFFECT"
    small = ghost_ledger.grade_gate("trend_filter", _ghosts("trend_filter", [-5.0] * 5), [])
    assert small["verdict"] == "NOT_ENOUGH_EVIDENCE" and small["ci_low_pct"] is None


def test_capacity_gates_are_judged_against_the_trades_taken():
    rng = np.random.default_rng(4)
    taken = list(rng.normal(1.0, 1.5, 200))
    better = ghost_ledger.grade_gate("slots_full", _ghosts("slots_full", rng.normal(3.0, 1.5, 60)), taken)
    worse = ghost_ledger.grade_gate("slots_full", _ghosts("slots_full", rng.normal(-1.0, 1.5, 60)), taken)
    # Skipped setups that still made money, but less than the taken ones: the ranking works.
    fine = ghost_ledger.grade_gate("slots_full", _ghosts("slots_full", rng.normal(0.3, 1.5, 60)), taken)
    assert better["verdict"] == "COSTS_YOU_MONEY"
    assert worse["verdict"] == "EARNS_ITS_KEEP"
    assert fine["verdict"] == "EARNS_ITS_KEEP"


def test_grades_are_deterministic():
    rng = np.random.default_rng(5)
    ghosts = _ghosts("trend_filter", rng.normal(0.4, 2, 50))
    assert ghost_ledger.grade_gate("trend_filter", ghosts, []) == ghost_ledger.grade_gate("trend_filter", ghosts, [])


def test_scorecard_headline_names_the_costliest_gate():
    rng = np.random.default_rng(6)
    ghosts = _ghosts("trend_filter", rng.normal(2, 1, 40)) + _ghosts("market_regime", rng.normal(-2, 1, 40))
    card = ghost_ledger.scorecard(ghosts, [1.0] * 40, 6666.67, "test")
    assert card["gates"][0]["gate"] == "trend_filter"
    assert card["headline"].startswith("Trend filter blocked 40 trades")
    assert card["blocked_trades"] == 80


def test_sj_scorecard_covers_every_gate_with_recent_examples(history):
    card = ghost_ledger.sj_backtest_scorecard(history, sample_limit=5)
    assert card["source"] == "sj_v2_backtest"
    gates = {g["gate"] for g in card["gates"]}
    assert {"market_regime", "trend_filter"} <= gates
    for g in card["gates"]:
        assert len(g["recent"]) <= 5
        assert g["blocked"] == g["would_have_won"] + g["would_have_lost"]
        assert g["net_effect"] == pytest.approx(g["losses_avoided"] - g["gains_missed"], abs=0.05)


def test_live_scorecard_grades_each_vetoing_tribunal_desk():
    import decision_memory
    from types import SimpleNamespace
    from strategies import Side, StrategyName

    def signal(symbol, entry=100.0):
        return SimpleNamespace(symbol=symbol, strategy=StrategyName.ORB, side=Side.LONG, entry_price=entry,
                               stop_loss=entry * 0.98, target_1=entry * 1.02, target_2=entry * 1.04,
                               confidence=0.7, reason="qa")

    stamp = "2031-01-0{}T10:00:00"
    decision_memory.record_candidate(signal("GHOSTA"), stamp.format(1), "tribunal_vetoed",
                                     "VETO[cost,noise] cost: thin edge; noise: tight stop", horizon_bars=1)
    decision_memory.record_candidate(signal("GHOSTB"), stamp.format(2), "price_moved",
                                     "Live price already past stop", horizon_bars=1)
    decision_memory.observe_prices({"GHOSTA": {"close": 103.0, "high": 103.5, "low": 99.5},
                                    "GHOSTB": {"close": 97.0, "high": 100.5, "low": 96.9}},
                                   observed_at="2031-01-03T10:15:00")
    card = ghost_ledger.live_scorecard(notional=10000)
    gates = {g["gate"]: g for g in card["gates"]}
    assert {"tribunal:cost", "tribunal:noise", "price_moved"} <= set(gates)
    assert gates["tribunal:cost"]["label"] == "Tribunal: cost desk"


def test_unlabelled_tribunal_vetoes_fall_back_to_the_tribunal_gate():
    assert ghost_ledger._live_gate({"decision": "tribunal_vetoed", "decision_reason": "old summary"}) == ["tribunal_vetoed"]
    assert ghost_ledger._live_gate({"decision": "tribunal_vetoed", "decision_reason": "VETO[bogus]"}) == ["tribunal_vetoed"]
    assert ghost_ledger._live_gate({"decision": "risk_blocked", "decision_reason": ""}) == ["risk_blocked"]


def test_gate_counts_match_the_sj_gate_list(history):
    ghosts = []
    sj_swing.backtest(history, replace(sj_swing.SwingParams(), confirm_upper_half=True, slots=2), ghosts=ghosts)
    assert set(Counter(g["gate"] for g in ghosts)) <= set(sj_swing.GATES)
    assert set(sj_swing.GATES) <= set(ghost_ledger.GATE_INFO)
