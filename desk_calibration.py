"""AI desk calibration: does each agent's stated confidence match how often it is right?

The desk's scorecard says whether the final rating beat the benchmark. This
goes one level down, to every agent that commits to a direction with a
confidence: the four analysts, the research manager, the trader and the
portfolio manager. A settled run gives each of them a verdict:

    directional call (bullish / Buy / Overweight, bearish / Sell / Underweight)
        right when alpha has the same sign
    neutral call (neutral / Hold)
        right when alpha stayed inside the Hold band

and each agent is scored on its record:

    hit rate       with a 90% Wilson interval, so 6 of 8 is not "75%"
    Brier score    mean (confidence - right)^2; lower is better, 0.25 is a coin
    skill score    1 - Brier / Brier of always quoting the agent's own hit
                   rate; above 0 means the confidence carries information
    overconfidence mean stated confidence minus hit rate
    reliability    hit rate by confidence bucket: a calibrated agent that
                   says 0.8 is right about 80% of the time

Verdicts wait for MIN_CALLS settled calls. Pure functions over the run store.
"""

from __future__ import annotations

import json
import math

MIN_CALLS = 20
Z90 = 1.6448536269514722
BUCKETS = ((0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01))

AGENTS = {
    "technical": "Technical analyst",
    "fundamentals": "Fundamentals analyst",
    "news": "News analyst",
    "sentiment": "Sentiment & positioning analyst",
    "research_manager": "Research manager",
    "trader": "Trader",
    "portfolio_manager": "Portfolio manager",
}
_STANCE = {"bullish": 1, "bearish": -1, "neutral": 0,
           "Buy": 1, "Overweight": 1, "Hold": 0, "Underweight": -1, "Sell": -1}


def _calls(run: dict) -> list:
    """(agent, direction, confidence) for every agent that committed in this run."""
    state = run.get("state") or {}
    out = []
    for key, report in (state.get("analysts") or {}).items():
        if isinstance(report, dict) and report.get("stance") in _STANCE:
            out.append((key, _STANCE[report["stance"]], report.get("confidence")))
    plan = state.get("research_plan") or {}
    if plan.get("recommendation") in _STANCE:
        out.append(("research_manager", _STANCE[plan["recommendation"]], plan.get("conviction")))
    trader = state.get("trader") or {}
    if trader.get("action") in _STANCE:
        out.append(("trader", _STANCE[trader["action"]], trader.get("conviction")))
    decision = state.get("decision") or {}
    if decision.get("rating") in _STANCE:
        out.append(("portfolio_manager", _STANCE[decision["rating"]], decision.get("confidence")))
    return [(a, d, float(c)) for a, d, c in out
            if c is not None and isinstance(c, (int, float)) and math.isfinite(c) and 0 <= c <= 1]


def is_right(direction: int, alpha_pct: float, hold_band_pct: float) -> bool:
    if direction == 0:
        return abs(alpha_pct) <= hold_band_pct
    return direction * alpha_pct > 0


def wilson(hits: int, n: int, z: float = Z90) -> tuple:
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def score_agent(agent: str, calls: list) -> dict:
    """calls: [(confidence, right, direction, alpha_pct)]."""
    n = len(calls)
    out = {"agent": agent, "label": AGENTS.get(agent, agent), "calls": n}
    if not n:
        return {**out, "verdict": "NO_CALLS"}
    conf = [c for c, _, _, _ in calls]
    right = [1.0 if r else 0.0 for _, r, _, _ in calls]
    hit = sum(right) / n
    brier = sum((c - y) ** 2 for c, y in zip(conf, right)) / n
    reference = hit * (1 - hit)
    lo, hi = wilson(int(sum(right)), n)
    mean_conf = sum(conf) / n
    directional = [(d, a) for _, _, d, a in calls if d]
    reliability = []
    for low, high in BUCKETS:
        inside = [(c, y) for c, y in zip(conf, right) if low <= c < high]
        if inside:
            reliability.append({"from": low, "to": min(high, 1.0), "calls": len(inside),
                                "stated": round(sum(c for c, _ in inside) / len(inside), 3),
                                "observed": round(sum(y for _, y in inside) / len(inside), 3)})
    out.update(
        hit_rate=round(hit, 3), hit_rate_low=round(lo, 3), hit_rate_high=round(hi, 3),
        mean_confidence=round(mean_conf, 3), overconfidence=round(mean_conf - hit, 3),
        brier=round(brier, 4),
        skill=round(1 - brier / reference, 3) if reference > 0 else None,
        followed_alpha_pct=round(sum(d * a for d, a in directional) / len(directional), 3) if directional else None,
        directional_calls=len(directional),
        reliability=reliability,
    )
    if n < MIN_CALLS:
        out.update(verdict="NOT_ENOUGH_CALLS",
                   explanation=f"{n} settled call{'s' if n != 1 else ''}; {MIN_CALLS} are needed for a verdict.")
    elif mean_conf > hi:
        out.update(verdict="OVERCONFIDENT",
                   explanation=f"Says {mean_conf:.0%} on average but is right {hit:.0%} of the time "
                               f"(90% range {lo:.0%}-{hi:.0%}). Discount its confidence.")
    elif mean_conf < lo:
        out.update(verdict="UNDERCONFIDENT",
                   explanation=f"Says {mean_conf:.0%} on average but is right {hit:.0%} of the time "
                               f"(90% range {lo:.0%}-{hi:.0%}). It knows more than it claims.")
    else:
        out.update(verdict="CALIBRATED",
                   explanation=f"Stated confidence {mean_conf:.0%} sits inside its hit-rate range {lo:.0%}-{hi:.0%}.")
    out["has_edge"] = bool(n >= MIN_CALLS and out.get("skill") is not None and out["skill"] > 0
                           and (out["followed_alpha_pct"] or 0) > 0)
    return out


def calibration(runs: list, hold_band_pct: float = 2.0) -> dict:
    """Score every agent over settled runs (dicts with `state` and `alpha_pct`)."""
    per_agent = {a: [] for a in AGENTS}
    used = 0
    for run in runs:
        alpha = run.get("alpha_pct")
        if alpha is None or not math.isfinite(float(alpha)):
            continue
        used += 1
        for agent, direction, conf in _calls(run):
            per_agent.setdefault(agent, []).append(
                (conf, is_right(direction, float(alpha), hold_band_pct), direction, float(alpha)))
    agents = [score_agent(a, calls) for a, calls in per_agent.items()]
    order = {"OVERCONFIDENT": 0, "UNDERCONFIDENT": 1, "CALIBRATED": 2, "NOT_ENOUGH_CALLS": 3, "NO_CALLS": 4}
    agents.sort(key=lambda r: (order[r["verdict"]], -(r.get("skill") or -9)))
    scored = [a for a in agents if a["verdict"] in ("OVERCONFIDENT", "UNDERCONFIDENT", "CALIBRATED")]
    if not used:
        headline = "No settled desk decisions yet. Calibration starts once runs pass their horizon and settle."
    elif not scored:
        headline = (f"{used} settled run{'s' if used != 1 else ''} so far; each agent needs {MIN_CALLS} "
                    "settled calls before its confidence can be judged.")
    else:
        best = max(scored, key=lambda a: a.get("skill") or -9)
        worst = max(scored, key=lambda a: a["overconfidence"])
        reliable = [a for a in scored if a["hit_rate_low"] > 0.5]
        if best.get("skill") is not None and best["skill"] > 0:
            headline = f"Most informative confidence: {best['label']} (skill {best['skill']:+.2f})."
        elif reliable:
            top = max(reliable, key=lambda a: a["hit_rate_low"])
            headline = (f"No agent's confidence level carries information yet, but {top['label']} calls direction "
                        f"better than a coin ({top['hit_rate']:.0%}, at least {top['hit_rate_low']:.0%}).")
        else:
            headline = "No agent beats a coin yet, in direction or in confidence."
        if worst["verdict"] == "OVERCONFIDENT":
            headline += f" Most overconfident: {worst['label']} (+{worst['overconfidence']:.0%})."
    return {"settled_runs": used, "min_calls": MIN_CALLS, "hold_band_pct": hold_band_pct,
            "headline": headline, "agents": agents}


def desk_calibration() -> dict:
    """Calibration over every settled desk decision in agent_runs."""
    import ta_desk
    from database import get_connection
    with get_connection() as conn:
        rows = conn.execute("SELECT id, state_json, alpha_pct FROM agent_runs "
                            "WHERE settled_at IS NOT NULL AND alpha_pct IS NOT NULL").fetchall()
    runs = []
    for row in rows:
        try:
            state = json.loads(row["state_json"]) if row["state_json"] else {}
        except ValueError:
            state = {}
        runs.append({"id": row["id"], "state": state, "alpha_pct": row["alpha_pct"]})
    return calibration(runs, ta_desk.HOLD_BAND_PCT)
