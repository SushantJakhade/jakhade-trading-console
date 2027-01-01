"""Jakhade Trading Console — Advanced Risk Analytics"""
import math
from statistics import NormalDist

import numpy as np

MIN_DAYS_FOR_RATIOS = 20


def profit_factor(gains: float, losses: float, digits: int = 2):
    """Rupees won for each rupee lost; both arguments are positive totals.

    None when nothing was lost: the ratio then has no limit, and a 0 would
    read as the worst record there is.
    """
    if losses > 0:
        return round(float(gains / losses), digits)
    return None if gains > 0 else 0.0


def pf_number(value) -> float:
    """A profit factor that can be compared and printed: "no losing trade" is infinity."""
    return math.inf if value is None else value


def yearly_ratios(pnl_by_day: dict, capital: float) -> dict:
    """Sharpe and Sortino a year, from {"YYYY-MM-DD": closed P&L of that day}.

    A weekday on which nothing closed is a flat day. Counting each trade as a
    day of its own would turn ten trades in one afternoon into two weeks of
    results. None below MIN_DAYS_FOR_RATIOS days, too few to speak for a year.
    """
    none = {"sharpe": None, "sortino": None, "days": 0}
    if not pnl_by_day or capital <= 0:
        return none
    span = np.arange(np.datetime64(min(pnl_by_day)), np.datetime64(max(pnl_by_day)) + 1)
    pnl = np.array([pnl_by_day.get(str(day), 0.0) for day in span])
    pnl = pnl[np.is_busday(span) | (pnl != 0)]            # crypto also closes trades at weekends
    before = capital + np.concatenate([[0.0], np.cumsum(pnl)[:-1]])
    if len(pnl) < MIN_DAYS_FOR_RATIOS or before.min() <= 0:
        return {**none, "days": len(pnl)}
    rets = pnl / before
    falls = rets[rets < 0]

    def scaled(spread):
        return round(float(rets.mean() / spread * math.sqrt(252)), 2) if spread > 0 else None

    return {"sharpe": scaled(rets.std(ddof=1)), "days": len(pnl),
            "sortino": scaled(falls.std(ddof=1)) if len(falls) > 1 else None}


def calculate_var(pnls: list, confidence: float = 0.95, method: str = "historical", capital: float = 0) -> dict:
    """
    Calculate Value at Risk: the loss only (1 - confidence) of trades go beyond.

    Args:
        pnls: List of profit/loss values.
        confidence: Confidence level (e.g. 0.95 for 95%).
        method: 'historical' (percentile) or 'parametric' (normal dist).
        capital: Account size that var_pct is a share of.

    Returns:
        dict with var_amount (0 when even those trades made money), var_pct, confidence, method.
    """
    if not pnls or len(pnls) < 2:
        return {"var_amount": 0, "var_pct": 0, "confidence": confidence, "method": method}

    arr = np.array(pnls, dtype=float)

    if method == "parametric":
        # stdlib inverse normal CDF: scipy is not a declared dependency.
        mu = np.mean(arr)
        sigma = np.std(arr, ddof=1)
        z = NormalDist().inv_cdf(1 - confidence)
        var_amount = -(mu + z * sigma)
    else:
        # Historical: percentile-based
        var_amount = -np.percentile(arr, (1 - confidence) * 100)

    var_amount = max(0.0, float(var_amount))
    var_pct = var_amount / capital * 100 if capital > 0 else 0

    return {
        "var_amount": round(var_amount, 2),
        "var_pct": round(var_pct, 2),
        "confidence": confidence,
        "method": method,
    }


def calculate_cvar(pnls: list, confidence: float = 0.95) -> float:
    """
    Conditional VaR (Expected Shortfall) — mean of losses beyond VaR.

    Args:
        pnls: List of profit/loss values.
        confidence: Confidence level.

    Returns:
        CVaR as a float.
    """
    if not pnls or len(pnls) < 2:
        return 0.0

    arr = np.array(pnls, dtype=float)
    var_threshold = np.percentile(arr, (1 - confidence) * 100)
    tail_losses = arr[arr <= var_threshold]

    if len(tail_losses) == 0:
        return 0.0

    return round(max(0.0, float(-np.mean(tail_losses))), 2)


def kelly_criterion(win_rate: float, avg_win: float, avg_loss: float) -> dict:
    """
    Calculate Kelly Criterion for optimal position sizing.

    Args:
        win_rate: Probability of winning (0-1).
        avg_win: Average winning trade amount.
        avg_loss: Average losing trade amount (positive number).

    Returns:
        dict with full_kelly, half_kelly, quarter_kelly, optimal_risk_pct.
    """
    if avg_loss <= 0 or win_rate <= 0 or win_rate >= 1:
        return {
            "full_kelly": 0,
            "half_kelly": 0,
            "quarter_kelly": 0,
            "optimal_risk_pct": 0,
        }

    b = avg_win / avg_loss  # Win/loss ratio
    q = 1 - win_rate

    full_kelly = (win_rate * b - q) / b
    full_kelly = max(0, full_kelly)  # Don't go negative

    return {
        "full_kelly": round(float(full_kelly), 4),
        "half_kelly": round(float(full_kelly / 2), 4),
        "quarter_kelly": round(float(full_kelly / 4), 4),
        "optimal_risk_pct": round(float(full_kelly / 2 * 100), 2),  # Half Kelly as recommended
    }


def position_size_calculator(capital: float, risk_pct: float, entry_price: float, stop_loss_price: float) -> dict:
    """
    Calculate position size based on risk parameters.

    Args:
        capital: Available trading capital.
        risk_pct: Percentage of capital to risk (e.g. 2.0 for 2%).
        entry_price: Entry price per unit.
        stop_loss_price: Stop loss price per unit.

    Returns:
        dict with position_size, quantity, risk_amount, risk_reward_at_target.
    """
    if entry_price <= 0 or stop_loss_price <= 0 or capital <= 0 or risk_pct <= 0:
        return {"position_size": 0, "quantity": 0, "risk_amount": 0, "risk_reward_at_target": 0}

    risk_amount = capital * (risk_pct / 100)
    risk_per_unit = abs(entry_price - stop_loss_price)

    if risk_per_unit <= 0:
        return {"position_size": 0, "quantity": 0, "risk_amount": round(risk_amount, 2), "risk_reward_at_target": 0}

    quantity = int(risk_amount / risk_per_unit)
    position_size = round(quantity * entry_price, 2)

    risk_reward = 2.0  # assumes a target two risk units away

    return {
        "position_size": position_size,
        "quantity": quantity,
        "risk_amount": round(risk_amount, 2),
        "risk_reward_at_target": risk_reward,
    }


def correlation_matrix(price_data: dict) -> dict:
    """
    Calculate correlation matrix for multiple symbols.

    Args:
        price_data: Dict of {symbol: [prices]}.

    Returns:
        dict with symbols, matrix, and highly_correlated pairs.
    """
    if not price_data or len(price_data) < 2:
        symbols = list(price_data.keys()) if price_data else []
        n = len(symbols)
        return {
            "symbols": symbols,
            "matrix": [[1.0] * n for _ in range(n)] if n > 0 else [],
            "highly_correlated": [],
        }

    symbols = list(price_data.keys())
    # Trim all to same length
    min_len = min(len(v) for v in price_data.values())
    if min_len < 5:
        return {"symbols": symbols, "matrix": [], "highly_correlated": []}

    # Build returns matrix
    returns = []
    for sym in symbols:
        prices = np.array(price_data[sym][-min_len:], dtype=float)
        rets = np.diff(prices) / prices[:-1]
        returns.append(rets)

    returns = np.array(returns)
    n = len(symbols)
    # A flat price series has zero variance, so corrcoef yields NaN for it.
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.nan_to_num(np.corrcoef(returns), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    matrix = corr.tolist()

    # Round matrix values
    matrix = [[round(matrix[i][j], 3) for j in range(n)] for i in range(n)]

    # Find highly correlated pairs (abs > 0.7, excluding diagonal)
    highly_correlated = []
    for i in range(n):
        for j in range(i + 1, n):
            corr = matrix[i][j]
            if abs(corr) > 0.7:
                highly_correlated.append((symbols[i], symbols[j], corr))

    # Sort by absolute correlation descending
    highly_correlated.sort(key=lambda x: abs(x[2]), reverse=True)

    return {
        "symbols": symbols,
        "matrix": matrix,
        "highly_correlated": [(s1, s2, round(c, 3)) for s1, s2, c in highly_correlated],
    }


def drawdown_analysis(equity_curve: list) -> dict:
    """
    Analyze drawdowns from an equity curve.

    Args:
        equity_curve: List of equity values over time.

    Returns:
        dict with max_drawdown, avg_drawdown, max_dd_duration, recovery_time (steps from
        the lowest point back to the old high, None while below it), current_drawdown,
        underwater_curve.
    """
    if not equity_curve or len(equity_curve) < 2:
        return {
            "max_drawdown": 0,
            "avg_drawdown": 0,
            "max_dd_duration": 0,
            "recovery_time": 0,
            "current_drawdown": 0,
            "underwater_curve": [],
        }

    eq = np.array(equity_curve, dtype=float)
    peak = np.maximum.accumulate(eq)
    drawdowns = (peak - eq) / peak * 100  # as percentage

    underwater = [round(float(d), 2) for d in drawdowns]

    # Steps at a new high; the gaps between them are the drawdowns.
    highs = np.append(np.flatnonzero(drawdowns == 0), len(eq))
    max_dd_duration = int(np.max(np.diff(highs))) - 1
    bottom = int(np.argmax(drawdowns))
    back = int(highs[np.searchsorted(highs, bottom)])
    recovery_time = back - bottom if back < len(eq) else None

    max_dd = round(float(np.max(drawdowns)), 2)
    nonzero_dd = drawdowns[drawdowns > 0]
    avg_dd = round(float(np.mean(nonzero_dd)), 2) if len(nonzero_dd) > 0 else 0
    current_dd = round(float(drawdowns[-1]), 2)

    return {
        "max_drawdown": max_dd,
        "avg_drawdown": avg_dd,
        "max_dd_duration": max_dd_duration,
        "recovery_time": recovery_time,
        "current_drawdown": current_dd,
        "underwater_curve": underwater,
    }


def risk_score(trades: list, capital: float) -> dict:
    """
    Calculate overall risk score from 0-100.

    Args:
        trades: List of trade dicts with at least 'pnl' and optionally 'symbol'.
        capital: Current trading capital.

    Returns:
        dict with score, rating, and component breakdown.
    """
    if not trades or capital <= 0:
        return {
            "score": 0,
            "rating": "LOW",
            "components": {
                "concentration_risk": 0,
                "drawdown_risk": 0,
                "volatility_risk": 0,
                "streak_risk": 0,
            },
        }

    pnls = [t.get("pnl", 0) for t in trades]

    # --- Concentration Risk (0-25) ---
    symbols = {}
    for t in trades:
        sym = t.get("symbol", "UNKNOWN")
        symbols[sym] = symbols.get(sym, 0) + abs(t.get("pnl", 0))
    total_volume = sum(symbols.values())
    if total_volume > 0:
        max_concentration = max(symbols.values()) / total_volume
    else:
        max_concentration = 0
    concentration_risk = min(25, max_concentration * 25 / 0.5)  # 50%+ = max risk

    # --- Drawdown Risk (0-25) ---
    running = peak = capital
    max_dd_pct = 0.0
    for p in pnls:
        running += p
        peak = max(peak, running)
        if peak > 0:
            max_dd_pct = max(max_dd_pct, (peak - running) / peak * 100)
    drawdown_risk = min(25, max_dd_pct / 20 * 25)  # 20%+ DD = max risk

    # --- Volatility Risk (0-25) ---
    if len(pnls) > 1:
        pnl_std = float(np.std(pnls))
        vol_ratio = pnl_std / capital * 100 if capital > 0 else 0
        volatility_risk = min(25, vol_ratio / 5 * 25)  # 5%+ vol = max risk
    else:
        volatility_risk = 0

    # --- Streak Risk (0-25) ---
    max_losing_streak = 0
    current_streak = 0
    for p in pnls:
        if p < 0:
            current_streak += 1
            max_losing_streak = max(max_losing_streak, current_streak)
        else:
            current_streak = 0
    streak_risk = min(25, max_losing_streak / 6 * 25)  # 6+ losses = max risk

    # Total score
    score = round(concentration_risk + drawdown_risk + volatility_risk + streak_risk)
    score = min(100, max(0, score))

    if score <= 25:
        rating = "LOW"
    elif score <= 50:
        rating = "MODERATE"
    elif score <= 75:
        rating = "HIGH"
    else:
        rating = "EXTREME"

    return {
        "score": score,
        "rating": rating,
        "components": {
            "concentration_risk": round(concentration_risk, 1),
            "drawdown_risk": round(drawdown_risk, 1),
            "volatility_risk": round(volatility_risk, 1),
            "streak_risk": round(streak_risk, 1),
        },
    }
