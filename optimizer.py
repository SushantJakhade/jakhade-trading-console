"""Jakhade Trading Console — Portfolio Optimizer. Markowitz efficient frontier, long only."""
import math
from itertools import combinations

import numpy as np
import pandas as pd

from indicators import round_price

MAX_SYMBOLS = 15          # the exact search looks at every subset of the symbols: 2^15 of them


def get_returns_data(symbols, period="2y"):
    """Daily returns of the symbols on the days all of them traded, and their last prices in rupees.

    Returns {symbols, missing, returns, prices, per_year, start, end}, or None with fewer than two usable symbols.
    """
    import yfinance as yf
    from market_data import _fetch_many, clean_history, exchange_rate, resolve_ticker

    def closes(symbol):
        ticker, market = resolve_ticker(symbol)
        try:
            hist = clean_history(yf.Ticker(ticker).history(period=period, interval="1d"))
        except Exception:
            return None
        if hist is None or len(hist) < 20:
            return None
        rate = exchange_rate("USD", "INR") if market in ("US", "CRYPTO") else 1.0
        if not rate:
            return None              # a dollar price must not be divided into rupee capital
        # Calendar days, so that a coin that trades on Sundays lines up with shares that do not.
        days = hist.index.tz_localize(None).normalize()
        return pd.Series(hist["Close"].to_numpy(dtype=float), index=days).groupby(level=0).last(), rate

    found = {s: r for s, r in zip(symbols, _fetch_many(closes, symbols)) if r is not None}
    if len(found) < 2:
        return None
    table = pd.concat({s: series for s, (series, _) in found.items()}, axis=1, join="inner").dropna()
    if len(table) < 20:
        return None
    years = (table.index[-1] - table.index[0]).days / 365.25
    return {
        "symbols": list(table.columns),
        "missing": [s for s in symbols if s not in found],
        "returns": table.pct_change().dropna().to_numpy(),
        "prices": {s: float(series.iloc[-1]) * rate for s, (series, rate) in found.items()},
        "per_year": (len(table) - 1) / years,
        "start": table.index[0].strftime("%Y-%m-%d"), "end": table.index[-1].strftime("%Y-%m-%d"),
    }


def _solve(mean, cov, risk_free_rate, points):
    """The exact long-only answers: least risk, best Sharpe, and the least risk for each of `points` returns.

    With no short sales the best mix is the unconstrained one of whichever assets end up in it, and that
    has a formula. So every subset is solved, and among those that need no short sale the best one wins.
    """
    n = len(mean)
    cov = cov + np.eye(n) * (np.trace(cov) / n * 1e-9 + 1e-15)        # two identical series would not invert
    subsets = []
    for size in range(1, n + 1):
        idx = np.array(list(combinations(range(n), size)))
        inverse = np.linalg.inv(cov[idx[:, :, None], idx[:, None, :]])
        subsets.append((idx, inverse.sum(axis=2), np.einsum("cij,cj->ci", inverse, mean[idx])))

    def widest(best, score, valid, weights, idx):
        """Keep the subset with the highest score, as weights over all assets."""
        score = np.where(valid, score, -np.inf)
        k = int(np.argmax(score))
        if score[k] <= best[0]:
            return best
        full = np.zeros(n)
        full[idx[k]] = np.clip(weights[k], 0, None)
        return score[k], full / full.sum()

    least, sharpest = (-np.inf, None), (-np.inf, None)
    for idx, ones, means in subsets:
        a, excess = ones.sum(axis=1), means - risk_free_rate * ones
        weights = ones / a[:, None]
        least = widest(least, -1 / a, (weights >= -1e-9).all(axis=1), weights, idx)
        total = excess.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = excess / total[:, None]
            score = np.sqrt(np.maximum(((mean[idx] - risk_free_rate) * excess).sum(axis=1), 0))
        sharpest = widest(sharpest, score, (total > 0) & (weights >= -1e-9).all(axis=1), weights, idx)

    top = np.zeros(n)
    top[int(np.argmax(mean))] = 1.0
    frontier = [least[1]]
    for target in np.linspace(least[1] @ mean, mean.max(), points)[1:-1]:
        best = (-np.inf, None)
        for idx, ones, means in subsets[1:]:
            a, b, c = ones.sum(axis=1), means.sum(axis=1), (mean[idx] * means).sum(axis=1)
            d = a * c - b * b
            with np.errstate(divide="ignore", invalid="ignore"):
                weights = ((c - b * target) / d)[:, None] * ones + ((a * target - b) / d)[:, None] * means
                variance = (a * target ** 2 - 2 * b * target + c) / d
            best = widest(best, -variance, (d > 1e-12 * a * c) & (weights >= -1e-9).all(axis=1), weights, idx)
        if best[1] is not None:
            frontier.append(best[1])
    frontier.append(top)
    if sharpest[1] is None:          # nothing beat the risk-free rate: the least bad point of the frontier
        sharpest = 0, max(frontier, key=lambda w: (w @ mean - risk_free_rate) / np.sqrt(w @ cov @ w))
    return least[1], sharpest[1], frontier


def efficient_frontier(returns, num_portfolios=1500, risk_free_rate=0.065, per_year=252, points=40):
    """Exact least-risk and best-Sharpe portfolios, the frontier between them, and a cloud of random mixes.

    Returns: {portfolios: [...], min_variance: {...}, balanced: {...}, max_sharpe: {...},
              frontier_points: [{return, volatility}]}. Weights follow the columns of `returns`.
    """
    returns = np.asarray(returns, dtype=float)
    mean, cov = returns.mean(axis=0) * per_year, np.cov(returns.T) * per_year

    def describe(w):
        gain, risk = float(w @ mean), float(np.sqrt(w @ cov @ w))
        return {"return": round(gain * 100, 2), "volatility": round(risk * 100, 2),
                "sharpe": round((gain - risk_free_rate) / risk, 3) if risk > 0 else 0.0}

    least, sharpest, frontier = _solve(mean, cov, risk_free_rate, points)
    # Same cloud every time: it only shows where ordinary mixes land.
    cloud = np.random.default_rng(0).dirichlet(np.ones(len(mean)), num_portfolios)
    gains, risks = cloud @ mean, np.sqrt(np.einsum("ij,jk,ik->i", cloud, cov, cloud))
    sharpes = np.divide(gains - risk_free_rate, risks, out=np.zeros_like(risks), where=risks > 0)
    return {
        "portfolios": [{"return": g, "volatility": v, "sharpe": s} for g, v, s in zip(
            np.round(gains * 100, 2).tolist(), np.round(risks * 100, 2).tolist(), np.round(sharpes, 3).tolist())],
        **{name: {**describe(w), "weights": [round(float(x), 4) for x in w]}
           for name, w in (("min_variance", least), ("balanced", (least + sharpest) / 2), ("max_sharpe", sharpest))},
        "frontier_points": [{key: value for key, value in describe(w).items() if key != "sharpe"} for w in frontier],
    }


def optimal_allocation(capital, weights, prices):
    """Convert portfolio weights to share counts and amounts.

    Returns: {allocations: [{symbol, weight_pct, amount, shares, price}],
              total_invested, cash_remaining}
    """
    allocations = []
    total_invested = 0.0

    for sym, weight in weights.items():
        weight = float(weight)
        price = float(prices.get(sym, 0))
        if price <= 0:
            continue
        amount = capital * weight
        # Coins are sold in fractions; six decimals is what exchanges accept.
        shares = math.floor(amount / price * 1e6) / 1e6 if sym.endswith("-USD") else int(amount / price)
        actual_amount = shares * price
        total_invested += actual_amount

        allocations.append({
            "symbol": sym,
            "weight_pct": round(weight * 100, 2),
            "amount": round(float(actual_amount), 2),
            "shares": shares,
            "price": round_price(price),
        })

    allocations.sort(key=lambda x: x["weight_pct"], reverse=True)

    return {
        "allocations": allocations,
        "total_invested": round(float(total_invested), 2),
        "cash_remaining": round(float(capital - total_invested), 2),
    }


def diversification_score(weights, corr_matrix):
    """Score portfolio diversification 0-100.

    Penalizes concentration and high average correlation.
    Returns: {score, rating, suggestions: []}
    """
    w_arr = np.array([float(v) for v in weights.values()])
    n = len(w_arr)

    # Concentration penalty (HHI-based, 0-100 where lower is more diverse)
    hhi = float(np.sum(w_arr ** 2))
    # Perfect diversification HHI = 1/n, worst = 1.0
    min_hhi = 1.0 / n if n > 0 else 1.0
    concentration_score = max(0, (1.0 - hhi) / (1.0 - min_hhi)) * 50 if min_hhi < 1.0 else 50

    # Correlation penalty
    if corr_matrix.shape[0] > 1 and corr_matrix.shape[0] == n:
        # Average off-diagonal correlation
        mask = ~np.eye(n, dtype=bool)
        avg_corr = float(np.mean(np.abs(corr_matrix[mask])))
        corr_score = (1.0 - avg_corr) * 50
    else:
        avg_corr = 0.0
        corr_score = 25.0  # neutral if we can't compute

    score = round(float(concentration_score + corr_score), 1)
    score = max(0, min(100, score))

    if score >= 80:
        rating = "EXCELLENT"
    elif score >= 60:
        rating = "GOOD"
    elif score >= 40:
        rating = "FAIR"
    else:
        rating = "POOR"

    suggestions = []
    if hhi > 0.3:
        top_sym = max(weights, key=lambda k: float(weights[k]))
        suggestions.append(f"Reduce concentration in {top_sym} (>{float(weights[top_sym])*100:.0f}%)")
    if n < 5:
        suggestions.append("Add more assets for better diversification")
    if corr_matrix.shape[0] > 1:
        if avg_corr > 0.6:
            suggestions.append("Assets are highly correlated — consider different sectors")

    return {
        "score": float(score),
        "rating": rating,
        "suggestions": suggestions,
    }
