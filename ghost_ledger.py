"""Ghost ledger: what each rule that blocked a trade saved you, or cost you.

Every gate in a trading system (a market-regime filter, a trend filter, the
slot limit, a tribunal desk, the news sentinel) turns trades away. Platforms
show the trades you took; this follows the ones each gate refused to their
exit under the same rules and grades the gate on the result:

    filter gates    Did the trades it blocked lose money on average? A gate
                    whose blocked trades were winners is costing you money.
    capacity gates  Were the trades it skipped worse than the ones taken?
                    If not, the ranking that picks between setups is not
                    helping and more slots or a different order would.

Only gates that alone stopped a trade are counted, so each ghost is exactly
the trade that removing that gate would have added. Ghosts overlap in time
with real trades and with each other, so the totals are evidence about each
gate, not an alternative equity curve. Verdicts use a bootstrap interval of
the mean and say "not enough evidence" until a gate has blocked enough trades.

Pure functions plus one read of the paper engine's decision table; no I/O
on the trading path.
"""

from __future__ import annotations

import math
import re

import numpy as np

import config as cfg
from costs import round_trip_charges

MIN_SAMPLES = 20
BOOTSTRAP_DRAWS = 2000
CONFIDENCE = 0.90

FILTER, CAPACITY = "filter", "capacity"

# Label, kind and a plain description for every gate either source reports.
GATE_INFO = {
    # SJ v2 backtest (sj_swing.GATES)
    "market_regime": ("Market regime", FILTER, "NIFTY 50 below its long average"),
    "trend_filter": ("Trend filter", FILTER, "Stock below its own long average"),
    "close_confirmation": ("Close confirmation", FILTER, "Close in the lower half of the day's range"),
    "slots_full": ("Book full", CAPACITY, "No free slot or cash when the setup appeared"),
    # Paper engine (decision_memory.DECISIONS)
    "not_selected": ("Signal ranking", CAPACITY, "Another strategy's signal won the bar"),
    "policy_blocked": ("Evolution policy", FILTER, "The learned policy blocked the strategy"),
    "strategy_disabled": ("Strategy switched off", FILTER, "The strategy was disabled"),
    "risk_blocked": ("Risk limits", FILTER, "Daily loss, position count or capital limit"),
    "position_blocked": ("Position already open", CAPACITY, "A position was already open in the symbol"),
    "confidence_blocked": ("Confidence floor", FILTER, "Signal confidence below the minimum"),
    "size_blocked": ("Zero size", FILTER, "Risk sizing left no quantity"),
    "news_panic_blocked": ("News sentinel", FILTER, "Panic headlines paused new entries"),
    "tribunal_vetoed": ("Trade tribunal", FILTER, "A tribunal desk vetoed the trade"),
    "price_moved": ("Price moved", FILTER, "Live price was already past the stop or target"),
    "broker_failed": ("Broker rejected", FILTER, "The live order was not filled or protected"),
}
TRIBUNAL_DESKS = ("cost", "noise", "trend", "correlation", "liquidity", "exhaustion", "floor")


def gate_info(gate: str) -> tuple:
    if gate.startswith("tribunal:"):
        desk = gate.split(":", 1)[1]
        return f"Tribunal: {desk} desk", FILTER, f"The {desk} desk vetoed the trade"
    return GATE_INFO.get(gate, (gate.replace("_", " ").title(), FILTER, ""))


def _bootstrap_mean_ci(values: np.ndarray, rng, draws=BOOTSTRAP_DRAWS) -> tuple:
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    tail = (1 - CONFIDENCE) / 2 * 100
    return float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))


def _bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, rng, draws=BOOTSTRAP_DRAWS) -> tuple:
    ma = a[rng.integers(0, len(a), size=(draws, len(a)))].mean(axis=1)
    mb = b[rng.integers(0, len(b), size=(draws, len(b)))].mean(axis=1)
    tail = (1 - CONFIDENCE) / 2 * 100
    diff = ma - mb
    return float(np.percentile(diff, tail)), float(np.percentile(diff, 100 - tail))


def grade_gate(gate: str, ghosts: list, taken_returns, seed: int = 0) -> dict:
    """Grade one gate from its ghosts ({"return_pct", "pnl"}) against the taken trades."""
    label, kind, description = gate_info(gate)
    rets = np.array([g["return_pct"] for g in ghosts], dtype=float)
    pnls = np.array([g.get("pnl", 0.0) for g in ghosts], dtype=float)
    taken = np.array([r for r in taken_returns if r is not None and math.isfinite(r)], dtype=float)
    n = len(rets)
    out = {
        "gate": gate, "label": label, "kind": kind, "description": description,
        "blocked": n,
        "would_have_won": int((rets > 0).sum()),
        "would_have_lost": int((rets <= 0).sum()),
        "win_rate_pct": round(float((rets > 0).mean() * 100), 1) if n else 0.0,
        "avg_return_pct": round(float(rets.mean()), 3) if n else 0.0,
        "taken_avg_return_pct": round(float(taken.mean()), 3) if len(taken) else None,
        # Money the gate kept you out of: losses avoided, gains given up.
        "losses_avoided": round(float(-pnls[pnls < 0].sum()), 2),
        "gains_missed": round(float(pnls[pnls > 0].sum()), 2),
        "net_effect": round(float(-pnls.sum()), 2),  # > 0: the gate saved money
        "ci_low_pct": None, "ci_high_pct": None,
    }
    if n < MIN_SAMPLES:
        out.update(verdict="NOT_ENOUGH_EVIDENCE",
                   explanation=f"Only {n} blocked trade{'s' if n != 1 else ''}; "
                               f"{MIN_SAMPLES} are needed before judging this gate.")
        return out
    rng = np.random.default_rng(seed)
    if kind == CAPACITY:
        if len(taken) < MIN_SAMPLES:
            out.update(verdict="NOT_ENOUGH_EVIDENCE",
                       explanation="Too few taken trades to compare the skipped ones against.")
            return out
        lo, hi = _bootstrap_diff_ci(rets, taken, rng)
        out.update(ci_low_pct=round(lo, 3), ci_high_pct=round(hi, 3))
        if hi < 0:
            out.update(verdict="EARNS_ITS_KEEP",
                       explanation="The setups it skipped did worse than the ones taken: the ranking picks well.")
        elif lo > 0:
            out.update(verdict="COSTS_YOU_MONEY",
                       explanation="The setups it skipped did better than the ones taken. Either the ranking is "
                                   "backwards, or the best setups arrive together when capital is already "
                                   "committed. More slots only shrink every position; look at sizing on "
                                   "crowded days first.")
        else:
            out.update(verdict="NO_CLEAR_EFFECT",
                       explanation="Skipped and taken setups performed about the same.")
        return out
    lo, hi = _bootstrap_mean_ci(rets, rng)
    out.update(ci_low_pct=round(lo, 3), ci_high_pct=round(hi, 3))
    if hi < 0:
        out.update(verdict="EARNS_ITS_KEEP",
                   explanation="The trades it blocked lost money on average after charges.")
    elif lo > 0:
        out.update(verdict="COSTS_YOU_MONEY",
                   explanation="The trades it blocked made money on average after charges; "
                               "this gate is turning away winners.")
    else:
        out.update(verdict="NO_CLEAR_EFFECT",
                   explanation="The blocked trades' average is indistinguishable from zero.")
    return out


_VERDICT_ORDER = {"COSTS_YOU_MONEY": 0, "EARNS_ITS_KEEP": 1, "NO_CLEAR_EFFECT": 2, "NOT_ENOUGH_EVIDENCE": 3}


def scorecard(ghosts: list, taken_returns, notional: float, source: str, seed: int = 0) -> dict:
    """Grade every gate in `ghosts` and summarise the whole rule set."""
    by_gate = {}
    for g in ghosts:
        by_gate.setdefault(g["gate"], []).append(g)
    gates = [grade_gate(gate, items, taken_returns, seed) for gate, items in by_gate.items()]
    gates.sort(key=lambda r: (_VERDICT_ORDER[r["verdict"]], -abs(r["net_effect"])))
    costly = [g for g in gates if g["verdict"] == "COSTS_YOU_MONEY"]
    helpful = [g for g in gates if g["verdict"] == "EARNS_ITS_KEEP"]
    if costly:
        worst = max(costly, key=lambda g: -g["net_effect"])
        headline = (f"{worst['label']} blocked {worst['blocked']} trades that made "
                    f"₹{-worst['net_effect']:,.0f} after charges. Review it first.")
    elif helpful:
        best = max(helpful, key=lambda g: g["net_effect"])
        headline = (f"{best['label']} saved ₹{best['net_effect']:,.0f} across "
                    f"{best['blocked']} blocked trades. No gate is provably costing you money.")
    elif gates:
        headline = "No gate has a provable effect yet, in either direction."
    else:
        headline = "No gate blocked a trade in this sample."
    return {
        "source": source,
        "notional_per_trade": round(float(notional), 2),
        "taken_trades": len([r for r in taken_returns if r is not None]),
        "blocked_trades": len(ghosts),
        "confidence": CONFIDENCE,
        "min_samples": MIN_SAMPLES,
        "headline": headline,
        "gates": gates,
        "assumptions": [
            "Each blocked trade is followed to its exit by the strategy's own rules and charged in full.",
            "Every ghost is sized at the same notional, whatever capital was free at the time.",
            "Only gates that alone stopped a trade are counted; ghosts overlap, so totals do not add up "
            "to an alternative equity curve.",
            f"Verdicts use a {CONFIDENCE:.0%} bootstrap interval and need {MIN_SAMPLES}+ blocked trades.",
        ],
    }


def sj_backtest_scorecard(history: dict, params=None, capital: float = None, cost_multiplier: float = 1.0,
                          sample_limit: int = 40) -> dict:
    """Run the SJ v2 backtest with ghost tracking and grade its gates."""
    import sj_swing
    params = (params or sj_swing.SwingParams()).validate()
    capital = float(capital or cfg.SJ_SWING_CAPITAL)
    ghosts = []
    result = sj_swing.backtest(history, params, capital=capital, cost_multiplier=cost_multiplier, ghosts=ghosts)
    taken = [t["return_pct"] for t in result["trade_history"]]
    card = scorecard(ghosts, taken, capital / params.slots, "sj_v2_backtest")
    card.update(start=result["start"], end=result["end"], taken_avg_return_pct=result["avg_trade_pct"])
    for gate in card["gates"]:
        own = sorted((g for g in ghosts if g["gate"] == gate["gate"]), key=lambda g: g["signal_date"])
        gate["recent"] = own[-sample_limit:][::-1]
    return card


_VETO_RE = re.compile(r"^VETO\[([a-z_,]+)\]")


def _live_gate(row) -> list:
    """Gate labels for one decision row; a tribunal veto counts against each vetoing desk."""
    if row["decision"] != "tribunal_vetoed":
        return [row["decision"]]
    match = _VETO_RE.match(row["decision_reason"] or "")
    desks = [d for d in (match.group(1).split(",") if match else []) if d in TRIBUNAL_DESKS]
    return [f"tribunal:{d}" for d in desks] or ["tribunal_vetoed"]


def live_scorecard(notional: float = None) -> dict:
    """Grade the paper engine's gates from its completed counterfactual paths.

    The decision table stores gross percentage paths; each one is charged the
    intraday round trip at `notional` (default: the engine's largest position).
    """
    from database import get_connection
    notional = float(notional or max(cfg.INITIAL_CAPITAL * cfg.MAX_POSITION_PCT, 1.0))
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT decision, decision_reason, side, entry_price, counterfactual_pnl_pct, outcome
               FROM signal_decisions
               WHERE outcome != 'pending' AND counterfactual_pnl_pct IS NOT NULL"""
        ).fetchall()
    ghosts, taken = [], []
    for row in rows:
        entry = float(row["entry_price"])
        gross = float(row["counterfactual_pnl_pct"]) / 100
        qty = max(1, int(notional / entry))
        exit_price = entry * (1 + gross) if row["side"] == "LONG" else entry * (1 - gross)
        pnl = gross * entry * qty - round_trip_charges(entry, exit_price, qty, row["side"])
        ret = pnl / (entry * qty) * 100
        if row["decision"] == "taken":
            taken.append(ret)
            continue
        for gate in _live_gate(row):
            ghosts.append({"gate": gate, "return_pct": ret, "pnl": pnl})
    card = scorecard(ghosts, taken, notional, "paper_engine")
    card["assumptions"] = card["assumptions"][:1] + [
        "Paths come from the paper engine's live candles over each signal's horizon.",
        f"Each path is charged an intraday round trip at ₹{notional:,.0f} notional.",
    ] + card["assumptions"][2:]
    return card
