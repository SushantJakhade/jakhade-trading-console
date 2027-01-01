"""Backtest honesty score: how much of a backtest's result to believe.

Every platform shows a backtest's return. This grades the evidence behind it
with the checks a careful quant runs before trusting one:

    real data        generated prices prove nothing about markets
    multiple testing the Sharpe ratio deflated for every configuration that
                     was tried (Bailey & Lopez de Prado, 2014)
    sample size      enough trades, and a t-statistic above 3 (Harvey, Liu
                     & Zhu, 2016), not the textbook 2
    cost fragility   how many times today's charges the edge survives
    stability        whether nearby parameters keep most of the result
    real edge        whether the entry beats random entries under the same
                     filters and exits
    consistency      whether most calendar years agree
    benchmark        whether it beats simply holding the index
    survivorship     whether the universe includes stocks that later failed
    replication      whether the unchanged rules work on years and markets that
                     played no part in choosing them

The configuration count comes from a trial registry: every distinct set of
parameters a user backtests is remembered, so trying fifty variants and
keeping the best one lowers the score, as it should.

Each check is pass / warn / fail with its evidence; the grade is the
weighted share of points, capped when a check makes the rest meaningless.
"""

from __future__ import annotations

import hashlib
import json
import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()
EULER_GAMMA = 0.5772156649015329
TRADING_DAYS = 252

PASS, WARN, FAIL, SKIP = "pass", "warn", "fail", "not_tested"
_POINTS = {PASS: 1.0, WARN: 0.5, FAIL: 0.0}
GRADES = ((85, "A"), (70, "B"), (55, "C"), (40, "D"), (0, "F"))


# ─────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────

def _moments(returns: np.ndarray) -> tuple:
    """Per-period Sharpe, skewness and (non-excess) kurtosis."""
    r = returns[np.isfinite(returns)]
    if len(r) < 3 or r.std(ddof=1) == 0:
        return 0.0, 0.0, 3.0
    mu, sd = r.mean(), r.std(ddof=1)
    z = (r - mu) / r.std(ddof=0)
    return float(mu / sd), float((z ** 3).mean()), float((z ** 4).mean())


def probabilistic_sharpe(returns, benchmark_sr: float = 0.0) -> float:
    """P(true per-period Sharpe > benchmark_sr) given the sample's length, skew and fat tails."""
    r = np.asarray(returns, dtype=float)
    sr, skew, kurt = _moments(r)
    t = int(np.isfinite(r).sum())
    if t < 3:
        return 0.0
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if denom <= 0:
        return 0.0
    return float(_N.cdf((sr - benchmark_sr) * math.sqrt(t - 1) / math.sqrt(denom)))


def expected_max_sharpe(trials: float, sharpe_variance: float) -> float:
    """Expected best per-period Sharpe among `trials` skill-less configurations."""
    if trials < 2 or sharpe_variance <= 0:
        return 0.0
    return math.sqrt(sharpe_variance) * (
        (1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / trials)
        + EULER_GAMMA * _N.inv_cdf(1 - 1 / (trials * math.e)))


def effective_trials(trials: int, avg_correlation: float) -> float:
    """Independent trials implied by `trials` configurations whose returns correlate on average.

    Near-identical configurations are one test, not many (Lopez de Prado):
    N_eff = rho + (1 - rho) * N.
    """
    rho = min(max(avg_correlation, 0.0), 1.0)
    return max(1.0, rho + (1 - rho) * trials)


def deflated_sharpe(returns, trials: float, annual_sharpe_variance: float) -> dict:
    """Deflated Sharpe ratio: the PSR against the best Sharpe luck alone would find."""
    per_period_var = annual_sharpe_variance / TRADING_DAYS
    hurdle = expected_max_sharpe(trials, per_period_var)
    return {"dsr": round(probabilistic_sharpe(returns, hurdle), 4),
            "psr": round(probabilistic_sharpe(returns, 0.0), 4),
            "hurdle_annual_sharpe": round(hurdle * math.sqrt(TRADING_DAYS), 3),
            "trials": round(float(trials), 1)}


# ─────────────────────────────────────────────────────────
# Trial registry
# ─────────────────────────────────────────────────────────

def config_hash(config: dict) -> str:
    material = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(material.encode()).hexdigest()[:32]


def record_trial(strategy: str, config: dict, sharpe=None, observations=None, total_trades=None) -> None:
    """Remember one backtested configuration; reruns of the same one count once."""
    record_trials(strategy, [(config, sharpe, observations, total_trades)])


def record_trials(strategy: str, runs: list) -> None:
    """Remember many configurations at once: [(config, sharpe, observations, total trades)]."""
    from database import get_connection
    rows = [(strategy, config_hash(config), json.dumps(config, sort_keys=True, default=str),
             float(sharpe) if sharpe is not None and math.isfinite(float(sharpe)) else None, observations, trades)
            for config, sharpe, observations, trades in runs]
    with get_connection() as conn:
        conn.executemany(
            """INSERT INTO research_trials
               (strategy, config_hash, config_json, sharpe, observations, total_trades)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(strategy, config_hash) DO UPDATE SET
                   sharpe=excluded.sharpe, observations=excluded.observations,
                   total_trades=excluded.total_trades, runs=runs + 1,
                   last_seen_at=datetime('now')""", rows)


def trial_stats(strategy: str) -> dict:
    """Distinct configurations tried for a strategy and the spread of their Sharpe ratios."""
    from database import get_connection
    with get_connection() as conn:
        rows = conn.execute("SELECT sharpe FROM research_trials WHERE strategy = ?", (strategy,)).fetchall()
    sharpes = [r["sharpe"] for r in rows if r["sharpe"] is not None]
    return {"configs": len(rows),
            "sharpe_variance": float(np.var(sharpes, ddof=1)) if len(sharpes) > 2 else None}


# ─────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────

def _check(key, label, status, weight, value, evidence, explanation):
    return {"key": key, "label": label, "status": status, "weight": weight,
            "value": value, "evidence": evidence, "explanation": explanation}


def _grade(checks: list, caps: list) -> dict:
    scored = [c for c in checks if c["status"] in _POINTS]
    total = sum(c["weight"] for c in scored)
    score = round(100 * sum(c["weight"] * _POINTS[c["status"]] for c in scored) / total) if total else 0
    if any(c.get("key") == "multiple_testing" and c["status"] == FAIL for c in checks):
        caps = [*caps, (84, "No A while luck from the search could explain the Sharpe ratio")]
    cap_reasons = []
    for limit, reason in caps:
        if score > limit:
            score = limit
            cap_reasons.append(reason)
    grade = next(letter for floor, letter in GRADES if score >= floor)
    return {"score": score, "grade": grade, "capped_by": cap_reasons}


def _status(value, good, ok, higher_is_better=True):
    if value is None:
        return SKIP
    if not higher_is_better:
        value, good, ok = -value, -good, -ok
    return PASS if value >= good else WARN if value >= ok else FAIL


def breakeven_cost_multiplier(run, high: float = 10.0, steps: int = 7) -> float | None:
    """Smallest charge multiple at which net P&L reaches zero; `run(m)` returns total P&L.

    None when the strategy loses money even at today's charges; `high` when
    it stays profitable at ten times them.
    """
    if run(1.0) <= 0:
        return None
    if run(high) > 0:
        return high
    lo, hi = 1.0, high
    for _ in range(steps):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if run(mid) > 0 else (lo, mid)
    return round((lo + hi) / 2, 2)


def _neighbour_correlation(history, params, capital, base_equity) -> float:
    """Average correlation of daily returns between the configuration and its nearest neighbours."""
    import sj_swing
    from dataclasses import replace
    neighbours = [replace(params, dip_threshold=params.dip_threshold + d) for d in (-0.01, 0.01)]
    neighbours += [replace(params, dip_lookback=params.dip_lookback + d) for d in (-1, 1)
                   if params.dip_lookback + d >= 1]
    base = np.diff(base_equity) / base_equity[:-1]
    corrs = []
    for variant in neighbours:
        try:
            curve = sj_swing.measure(history, variant, capital=capital)["equity"]
        except ValueError:
            continue
        other = np.diff(curve) / curve[:-1]
        n = min(len(base), len(other))
        if n > 1 and base[-n:].std() > 0 and other[-n:].std() > 0:
            corrs.append(float(np.corrcoef(base[-n:], other[-n:])[0, 1]))
    return float(np.mean(corrs)) if corrs else 0.0


def score_sj_swing(history: dict, params=None, capital: float = None, result: dict = None,
                   variants: list = None, control: dict = None, research: dict = None) -> dict:
    """Honesty report for an SJ v2 configuration on the given history.

    `variants` (sj_swing.stress_tests) and `control` (random_entry_control)
    are reused when the caller already has them.
    """
    import config as cfg
    import sj_swing
    from dataclasses import asdict

    params = (params or sj_swing.SwingParams()).validate()
    capital = float(capital or cfg.SJ_SWING_CAPITAL)
    research = research or sj_swing.RESEARCH_SNAPSHOT
    stocks = sum(1 for s in history if s != sj_swing.INDEX)
    history = sj_swing.market(history)   # every run below shares its indicator tables
    result = result or sj_swing.backtest(history, params, capital=capital)
    variants = variants if variants is not None else sj_swing.stress_tests(history, params, capital)
    control = control or sj_swing.random_entry_control(history, params)
    checks = []

    # 1) Real data: Yahoo daily bars for real NSE symbols.
    checks.append(_check("real_data", "Real market data", PASS, 3, "Yahoo daily bars",
                         f"{stocks} NSE stocks plus NIFTY 50, {result['start']} to {result['end']}",
                         "Run on recorded prices, not generated ones."))

    # 2) Multiple testing, with correlated configurations counted once.
    eq = np.array(result["equity_curve"], dtype=float)
    daily = np.diff(eq) / eq[:-1]
    prior = sum(int(study.get("configs", 0)) for study in research.values() if isinstance(study, dict))
    registry = trial_stats("SJ_SWING")
    trials = max(1, prior + registry["configs"])
    rho = _neighbour_correlation(history, params, capital, eq)
    n_eff = effective_trials(trials, rho)
    param_sharpes = [v["sharpe"] for v in variants if v.get("sharpe") is not None]
    nearby = float(np.var(param_sharpes, ddof=1)) if len(param_sharpes) > 2 else 0.25
    # Trying many near-copies of the rules narrows the recorded spread, which on its
    # own would lower the bar. Exploring may only ever raise it.
    variance = max(nearby, registry["sharpe_variance"] or 0.0)
    variance_source = "your recorded trials" if variance > nearby else "the spread of nearby variants"
    dsr = deflated_sharpe(daily, n_eff, variance)
    dsr.update(configurations=trials, avg_correlation=round(rho, 3))
    checks.append(_check(
        "multiple_testing", "Survives multiple testing", _status(dsr["dsr"], 0.95, 0.80), 3, dsr["dsr"],
        f"Deflated Sharpe {dsr['dsr']:.2f}. {trials:,} configurations were tried ({prior} in the original "
        f"research, {registry['configs']} by you); their returns correlate {rho:.2f} on average, so they count "
        f"as about {n_eff:,.0f} independent tests. Luck alone would find an annual Sharpe near "
        f"{dsr['hurdle_annual_sharpe']:.2f}; this one is {result['sharpe']:.2f}. Sharpe spread from {variance_source}.",
        "Probability the true Sharpe beats the best one that pure luck would produce across every "
        "configuration tried. Below 0.95 the result may be the winner of a search, not an edge."))

    # 2b) Out of sample: parameters chosen on earlier years only, then tested later.
    wf = research.get("walk_forward") or {}
    wf_t = wf.get("t_stat")
    checks.append(_check(
        "out_of_sample", "Holds up out of sample", SKIP if wf_t is None else _status(wf_t, 3.0, 2.0), 3, wf_t,
        "No walk-forward test recorded" if wf_t is None else
        f"Walk-forward {wf.get('years', '')}: {wf.get('trades', 0):,} trades, {wf.get('avg_trade_pct', 0):.2f}% "
        f"per trade, t {wf_t:.2f} (from the research notes of {research.get('date', 'n/a')}, not re-run here)",
        "Rules picked using only earlier years and then traded on later ones are the direct test of "
        "whether a search found something real."))

    # 2c) Replication: the same rules where they were never tuned.
    rep = research.get("replication") or {}
    unseen, abroad = rep.get("unseen_years") or {}, rep.get("us_large_caps") or []
    rep_t = unseen.get("t_stat")
    beats = [r["avg_trade_pct"] > max(0, r["random_entry_pct"]) for r in [unseen, *abroad]] if rep_t is not None else []
    checks.append(_check(
        "replication", "Works where it was never tuned",
        SKIP if rep_t is None else _status(rep_t, 3.0, 2.0) if all(beats) else FAIL, 3, rep_t,
        "No replication recorded" if rep_t is None else
        f"{unseen['years']}, before the design years: {unseen['trades']:,} trades, {unseen['avg_trade_pct']:+.2f}% each, "
        f"t {rep_t:.2f} (random entries {unseen['random_entry_pct']:+.2f}%). US large caps: positive in "
        f"{sum(r['avg_trade_pct'] > 0 for r in abroad)} of {len(abroad)} periods (recorded {rep.get('date', 'n/a')}; "
        f"rerun with sj_research.py --replicate)",
        "Unchanged rules on years and markets that played no part in choosing them. Luck in one sample "
        "does not repeat in another."))

    # 3) Sample size and significance.
    n, t = result["total_trades"], result["t_stat"]
    status = FAIL if n < 50 else min(_status(t, 3.0, 2.0), WARN if n < 200 else PASS, key=lambda s: _POINTS[s])
    checks.append(_check("sample_size", "Enough trades", status, 2, t,
                         f"{n} trades, t-statistic {t:.2f}",
                         "At least 200 trades and t above 3 (the bar for strategies found by searching)."))

    # 4) Cost fragility.
    def net_pnl(m):
        return sj_swing.measure(history, params, capital=capital, cost_multiplier=m)["total_pnl"]
    breakeven = breakeven_cost_multiplier(net_pnl)
    checks.append(_check(
        "cost_fragility", "Survives higher costs",
        FAIL if breakeven is None else _status(breakeven, 3.0, 2.0), 2, breakeven,
        "Loses money at today's charges" if breakeven is None else
        f"Profitable up to {breakeven:g}x today's charges" + (" (or more)" if breakeven >= 10 else ""),
        "Real slippage is often worse than modelled; an edge that dies at 2x charges is fragile."))

    # 5) Parameter stability: variants that change the rules, not costs or window.
    base = next((v for v in variants if v["label"] == "Default rules"), None) or {"sharpe": result["sharpe"]}
    neighbours = [v for v in variants if v["label"].startswith(("Dip ", "Buy at", "No disaster", ))
                  or v["label"].endswith(" slots")]
    kept = [v for v in neighbours if v["sharpe"] >= 0.5 * base["sharpe"] and v["avg_trade_pct"] > 0]
    share = len(kept) / len(neighbours) if neighbours else None
    checks.append(_check(
        "stability", "Stable to nearby parameters", _status(share, 0.8, 0.6), 2,
        round(share, 2) if share is not None else None,
        f"{len(kept)} of {len(neighbours)} nearby rule changes keep half the Sharpe and a positive average trade",
        "A real effect sits on a plateau; a lone peak is usually fitted noise."))

    # 6) Edge over random entries under the same filters and exits.
    if control.get("n", 0) >= 30:
        edge = round(result["avg_trade_pct"] - control["avg_trade_pct"], 3)
        status = _status(edge, 0.25, 0.0)
        evidence = (f"{result['avg_trade_pct']:.2f}% per trade vs {control['avg_trade_pct']:.2f}% for "
                    f"{control['n']} random entries")
    else:
        edge, status, evidence = None, SKIP, "Too few random entries to compare"
    checks.append(_check("real_edge", "Beats random entries", status, 2, edge, evidence,
                         "If random days under the same filters earn as much, the entry signal is not the edge."))

    # 7) Consistency across calendar years.
    yearly = result.get("yearly_trade_avg_pct", {})
    years = list(yearly.values())
    share_pos = sum(v > 0 for v in years) / len(years) if years else None
    checks.append(_check(
        "consistency", "Works in most years", _status(share_pos, 0.75, 0.6), 1,
        round(share_pos, 2) if share_pos is not None else None,
        f"Average trade positive in {sum(v > 0 for v in years)} of {len(years)} years",
        "One great year can carry a backtest; most years should agree."))

    # 8) Benchmark.
    bench = result.get("benchmark", {})
    bsharpe = bench.get("sharpe")
    checks.append(_check(
        "benchmark", "Beats holding the index", SKIP if bsharpe is None else
        (PASS if result["sharpe"] >= bsharpe else WARN), 1, bsharpe,
        f"Sharpe {result['sharpe']:.2f} vs NIFTY 50 {bsharpe:.2f}" if bsharpe is not None else "No benchmark",
        "Risk-adjusted, the strategy should beat buy-and-hold; otherwise an index fund is simpler."))

    # 9) Survivorship: the universe is today's index members.
    checks.append(_check(
        "survivorship", "Free of survivorship bias", WARN, 1, False,
        "The universe is today's index members; stocks that fell out or were delisted are missing",
        "Survivorship bias flatters dip-buying most, because the dips that never recovered are gone."))

    caps = []
    if dsr["dsr"] < 0.5 and not (wf_t is not None and wf_t >= 3.0):
        caps.append((54, "Likely the winner of a parameter search (deflated Sharpe below 0.5, "
                         "no passing walk-forward test)"))
    if breakeven is None:
        caps.append((39, "Loses money at today's charges"))
    out = {"strategy": "SJ_SWING", "params": asdict(params), "checks": checks,
           "deflated_sharpe": dsr,
           "trials": {"prior_research": prior, "yours": registry["configs"], "total": trials,
                      "effective": round(n_eff, 1)},
           **_grade(checks, caps)}
    out["summary"] = _summary(out)
    return out


def score_generic_backtest(result: dict, strategy: str, real_data: bool, config: dict = None) -> dict:
    """Honesty report for the intraday strategy backtest (backtest.run_backtest)."""
    trades = result.get("trade_history") or result.get("trades") or []
    pnls = np.array([float(t.get("pnl", 0.0)) for t in trades], dtype=float)
    checks = [_check("real_data", "Real market data", PASS if real_data else FAIL, 3,
                     "real" if real_data else "generated",
                     "Fetched market history" if real_data else "Generated random-walk prices",
                     "Generated prices contain no market behaviour, so any edge found on them is an artefact.")]
    n = len(pnls)
    t = float(pnls.mean() / (pnls.std(ddof=1) / math.sqrt(n))) if n > 2 and pnls.std(ddof=1) > 0 else 0.0
    status = FAIL if n < 50 else min(_status(t, 3.0, 2.0), WARN if n < 200 else PASS, key=lambda s: _POINTS[s])
    checks.append(_check("sample_size", "Enough trades", status, 2, round(t, 2),
                         f"{n} trades, t-statistic {t:.2f}",
                         "At least 200 trades and t above 3 (the bar for strategies found by searching)."))
    registry = trial_stats(strategy)
    trials = max(1, registry["configs"])
    curve = np.array([float(x) for x in (result.get("equity_curve") or [])], dtype=float)
    rets = np.diff(curve) / curve[:-1] if len(curve) > 2 and (curve[:-1] > 0).all() else np.array([])
    if len(rets) > 10:
        dsr = deflated_sharpe(rets, trials, registry["sharpe_variance"] or 0.25)
        checks.append(_check("multiple_testing", "Survives multiple testing", _status(dsr["dsr"], 0.95, 0.80), 3,
                             dsr["dsr"], f"Deflated Sharpe {dsr['dsr']:.2f} after {trials} configuration"
                             f"{'s' if trials != 1 else ''} you ran",
                             "Probability the true Sharpe beats the best one luck alone would find."))
    else:
        dsr = None
        checks.append(_check("multiple_testing", "Survives multiple testing", SKIP, 3, None,
                             "Equity curve too short", ""))
    checks.append(_check("survivorship", "Free of survivorship bias", WARN if real_data else SKIP, 1, None,
                         "Symbols are today's listings", "Delisted stocks are missing from any current list."))
    caps = [] if real_data else [(20, "Ran on generated prices")]
    out = {"strategy": strategy, "params": config or {}, "checks": checks, "deflated_sharpe": dsr,
           "trials": {"yours": registry["configs"], "total": trials}, **_grade(checks, caps)}
    out["summary"] = _summary(out)
    return out


def _summary(report: dict) -> str:
    fails = [c["label"].lower() for c in report["checks"] if c["status"] == FAIL]
    warns = [c["label"].lower() for c in report["checks"] if c["status"] == WARN]
    head = f"Grade {report['grade']} ({report['score']}/100)."
    if report["capped_by"]:
        head += " Capped: " + "; ".join(report["capped_by"]) + "."
    if fails:
        return head + " Fails: " + ", ".join(fails) + "."
    if warns:
        return head + " Watch: " + ", ".join(warns) + "."
    return head + " Passes every check that could be run."
