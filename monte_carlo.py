"""
Monte Carlo Simulation Engine
==============================
Thousands of random reshuffles of past trade results, to show how far the
same trades could have spread the returns and drawdowns.
"""

import numpy as np

SAMPLE_PATHS = 50          # paths returned for the chart
PATH_POINTS = 200          # points of each, however many trades it holds
_BLOCK = 1_000_000         # trades simulated at once: bounds the memory of a long history


def _simulate(pnls, capital, runs, trades, rng):
    """(trade results, equity after each trade): one row per run."""
    draws = rng.choice(pnls, size=(runs, trades))
    paths = np.empty((runs, trades + 1))
    paths[:, 0] = capital
    paths[:, 1:] = draws
    np.cumsum(paths, axis=1, out=paths)
    broke = np.flatnonzero(paths.min(axis=1) < 0)
    if len(broke):           # an account cannot go below zero, so these runs need every step in turn
        level = paths[broke, 0]
        for i in range(trades):
            level = np.maximum(level + draws[broke, i], 0.0)
            paths[broke, i + 1] = level
    return draws, paths


def run_monte_carlo(trade_pnls: list, initial_capital: float = 1000,
                    num_simulations: int = 1000, num_trades: int = 0,
                    seed: int = 42) -> dict:
    """
    Run Monte Carlo simulation by resampling trade P&Ls.

    Args:
        trade_pnls: List of historical P&L values per trade
        initial_capital: Starting capital
        num_simulations: Number of random permutations
        num_trades: Trades per simulation (0 = same as historical)
        seed: Random seed for reproducibility

    Returns:
        Dict with simulation results, percentiles, and risk metrics
    """
    if not trade_pnls or len(trade_pnls) < 5:
        return {"error": "Need at least 5 trades for simulation"}

    pnls = np.array(trade_pnls, dtype=float)
    n_trades = num_trades if num_trades > 0 else len(pnls)
    rng = np.random.RandomState(seed)
    shown = np.unique(np.linspace(0, n_trades, min(n_trades + 1, PATH_POINTS)).round().astype(int))

    blocks = []
    step = max(1, _BLOCK // n_trades)
    for first in range(0, num_simulations, step):
        draws, paths = _simulate(pnls, initial_capital, min(step, num_simulations - first), n_trades, rng)
        peak = np.maximum.accumulate(paths, axis=1)
        falls = np.divide(peak - paths, peak, out=np.zeros_like(paths), where=peak > 0)
        blocks.append((paths[:, -1], falls.max(axis=1) * 100, paths.min(axis=1),
                       (draws > 0).sum(axis=1) / n_trades * 100, paths[:, shown]))
    final_capitals, max_drawdowns, lowest, win_rates, drawn = map(np.concatenate, zip(*blocks))

    returns = ((final_capitals - initial_capital) / initial_capital) * 100
    percentiles = [5, 10, 25, 50, 75, 90, 95]

    def at_percentiles(values):
        return {str(p): round(float(v), 2) for p, v in zip(percentiles, np.percentile(values, percentiles))}

    def histogram(values, bins):
        counts, edges = np.histogram(values, bins=bins)
        return {"counts": counts.tolist(), "edges": [round(float(e), 2) for e in edges]}

    expected_return, return_std = float(np.mean(returns)), float(np.std(returns))
    by_result = np.argsort(final_capitals, kind="stable")

    return {
        "num_simulations": num_simulations,
        "num_trades_per_sim": n_trades,
        "initial_capital": initial_capital,

        "return_percentiles": at_percentiles(returns),
        "capital_percentiles": at_percentiles(final_capitals),
        "drawdown_percentiles": at_percentiles(max_drawdowns),

        "expected_return_pct": round(expected_return, 2),
        "return_std_pct": round(return_std, 2),
        # Across runs, not across time: how large the average result is next to its spread.
        "return_to_spread": round(expected_return / return_std, 2) if return_std > 0 else 0,

        "prob_profit_pct": round(float(np.mean(final_capitals > initial_capital)) * 100, 1),
        "prob_double_pct": round(float(np.mean(final_capitals > initial_capital * 2)) * 100, 1),
        # Runs that were ever down by half, even if they recovered: few people would have kept going.
        "risk_of_ruin_pct": round(float(np.mean(lowest < initial_capital * 0.5)) * 100, 1),

        "best_case": round(float(np.max(returns)), 2),
        "worst_case": round(float(np.min(returns)), 2),
        "median_return": round(float(np.median(returns)), 2),
        "mean_max_drawdown": round(float(np.mean(max_drawdowns)), 2),

        "histogram": histogram(returns, 40),
        "dd_histogram": histogram(max_drawdowns, 30),

        # For the chart, in whole rupees: the first runs, and the middle and worst of all of them.
        "equity_curves": drawn[:SAMPLE_PATHS].round().astype(int).tolist(),
        "median_curve": drawn[by_result[len(by_result) // 2]].round().astype(int).tolist(),
        "worst_curve": drawn[by_result[0]].round().astype(int).tolist(),

        "win_rate_mean": round(float(np.mean(win_rates)), 1),
        "win_rate_std": round(float(np.std(win_rates)), 1),
    }


def run_walk_forward(trade_results: list, initial_capital: float = 1000,
                     in_sample_pct: float = 0.7, num_folds: int = 5) -> dict:
    """
    Walk-forward analysis: train on in-sample, validate on out-of-sample.

    Each fold's consistency is the out-of-sample profit per trade as a share
    of the in-sample profit per trade (100% = the edge held up exactly).
    `avg_consistency_pct` is the median across folds, so one fold with a
    near-zero in-sample average cannot dominate it.
    """
    if len(trade_results) < 20:
        return {"error": "Need at least 20 trades for walk-forward analysis"}

    n = len(trade_results)
    fold_size = n // num_folds
    results = []

    for fold in range(num_folds):
        start = fold * fold_size
        end = min(start + fold_size, n)
        fold_trades = trade_results[start:end]

        split = int(len(fold_trades) * in_sample_pct)
        in_sample = fold_trades[:split]
        out_sample = fold_trades[split:]

        if not out_sample:
            continue

        # In-sample stats
        is_pnls = [t.get("pnl", 0) for t in in_sample]
        is_total = sum(is_pnls)
        is_wins = sum(1 for p in is_pnls if p > 0)
        is_wr = (is_wins / len(is_pnls) * 100) if is_pnls else 0

        # Out-of-sample stats
        os_pnls = [t.get("pnl", 0) for t in out_sample]
        os_total = sum(os_pnls)
        os_wins = sum(1 for p in os_pnls if p > 0)
        os_wr = (os_wins / len(os_pnls) * 100) if os_pnls else 0
        # Compare per-trade averages: the halves hold different trade counts.
        is_avg = is_total / len(in_sample) if in_sample else 0.0
        os_avg = os_total / len(out_sample)

        results.append({
            "fold": fold + 1,
            "in_sample_trades": len(in_sample),
            "out_sample_trades": len(out_sample),
            "in_sample_pnl": round(is_total, 2),
            "out_sample_pnl": round(os_total, 2),
            "in_sample_wr": round(is_wr, 1),
            "out_sample_wr": round(os_wr, 1),
            "consistency": round(os_avg / is_avg * 100, 1) if is_avg > 0 else 0,
        })

    avg_consistency = np.median([r["consistency"] for r in results]) if results else 0

    return {
        "num_folds": num_folds,
        "in_sample_pct": in_sample_pct,
        "folds": results,
        "avg_consistency_pct": round(float(avg_consistency), 1),
        "robust": bool(avg_consistency > 50),
    }
