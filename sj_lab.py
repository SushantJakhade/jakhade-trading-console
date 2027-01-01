"""SJ Lab: the strategy's results over a grid of two rules.

One backtest is a single point; it cannot show whether the point sits on a
plateau or on a lucky spike. The lab runs the whole neighbourhood (about a
hundred variants in half a second) and splits every variant's history in two,
which answers the question a search usually hides: do the settings that won
the first half still win the second? If they do not, picking the best cell of
the map is picking noise.

Every variant run here is recorded as a configuration tried, so exploring
raises the bar the honesty score sets for whatever is picked afterwards. That
is the intent.
"""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

import sj_swing

# Rules that can be an axis, with the values worth looking at.
AXES = {
    "dip_threshold": ("Dip trigger", (-0.04, -0.05, -0.06, -0.07, -0.08, -0.09, -0.10, -0.11, -0.12, -0.15)),
    "dip_lookback": ("Days the dip is measured over", (2, 3, 4, 5, 6, 7, 8, 10)),
    "exit_sma": ("Exit average, days", (3, 4, 5, 6, 8, 10, 15)),
    "max_hold_days": ("Longest hold, days", (3, 5, 7, 10, 15, 20)),
    "stop_atr": ("Stop, ATRs (0 = none)", (0.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)),
    "slots": ("Slots", (5, 8, 10, 12, 15, 20, 25)),
    "min_breadth": ("Stocks that must qualify together", (1, 2, 3, 4, 5, 6, 8, 10)),
    "panic_breadth": ("Stocks that make a sell-off day (0 = off)", (0, 4, 6, 8, 10, 12, 15)),
    "panic_slots": ("Sell-off position, 1/n of equity", (3, 4, 5, 6, 8, 10, 15)),
    "trend_sma": ("Stock's trend average, days", (50, 100, 150, 200, 250)),
    "market_sma": ("NIFTY's trend average, days", (50, 100, 150, 200, 250)),
}
METRICS = ("sharpe", "cagr_pct", "max_drawdown_pct", "avg_trade_pct", "trades")
MIN_TRADES = 15      # per half, for a cell to say anything about persistence


def axes() -> list:
    """The axis choices for the page's selectors."""
    base = sj_swing.SwingParams()
    return [{"key": key, "label": label, "values": _values(key, base)} for key, (label, _) in AXES.items()]


def _values(key: str, base) -> list:
    """The axis steps, with the rule's current value among them."""
    now = getattr(base, key)
    return sorted({*AXES[key][1], now}, reverse=key == "dip_threshold")


def _cell(mkt, params, capital, start, cash_yield, cost_multiplier) -> dict:
    sim = sj_swing._simulate(mkt, params, capital, start, cash_yield, cost_multiplier)
    trades = sj_swing._closed_trades(sim)
    middle = len(sim.equity) // 2
    split = sim.k0 + middle
    out = {}
    for name, equity, mine in (("all", sim.equity, slice(None)),
                               ("first", sim.equity[:middle + 1], trades["exit_k"] <= split),
                               ("second", sim.equity[middle:], trades["exit_k"] > split)):
        stats, returns = sj_swing._equity_stats(equity), trades["return_pct"][mine]
        out[name] = {"sharpe": stats["sharpe"], "cagr_pct": stats["cagr_pct"], "max_drawdown_pct": stats["max_drawdown_pct"],
                     "avg_trade_pct": round(float(returns.mean()), 2) if len(returns) else None, "trades": len(returns)}
    return {**out, "split": mkt.date_strings[split], "observations": len(sim.equity)}


def explore(history, x: str, y: str, base=None, capital: float = None, cash_yield: float = 0.0,
            cost_multiplier: float = 1.0) -> dict:
    """Backtest every combination of two rules around `base`, over the same days."""
    if x not in AXES or y not in AXES:
        raise ValueError("x and y must be among: " + ", ".join(AXES))
    if x == y:
        raise ValueError("Pick two different rules")
    base = (base or sj_swing.SwingParams()).validate()
    capital = float(capital or sj_swing.cfg.SJ_SWING_CAPITAL)
    mkt = sj_swing.market(history)
    xs, ys = _values(x, base), _values(y, base)
    grid = [[replace(base, **{x: vx, y: vy}).validate() for vx in xs] for vy in ys]
    # Longer averages need a longer run-up; start every cell on the same day.
    warm = max(max(p.trend_sma, p.market_sma) for row in grid for p in row) + 1
    start = mkt.date_strings[warm] if warm < mkt.n - 1 else None
    cells = [[_cell(mkt, p, capital, start, cash_yield, cost_multiplier) for p in row] for row in grid]
    now = (ys.index(getattr(base, y)), xs.index(getattr(base, x)))
    usual_start = max(base.trend_sma, base.market_sma) + 1 == warm
    return {
        "x": {"key": x, "label": AXES[x][0], "values": xs}, "y": {"key": y, "label": AXES[y][0], "values": ys},
        "cells": [[{part: cell[part] for part in ("all", "first", "second")} for cell in row] for row in cells],
        "now": {"row": now[0], "col": now[1]},
        "window": {"start": start, "split": cells[0][0]["split"], "end": mkt.date_strings[-1]},
        "base": asdict(base), "configurations": len(xs) * len(ys),
        "reading": _reading(cells, now, xs, ys, x, y),
        # What to remember in the trial registry: (configuration, sharpe, days, trades).
        "tried": [({**asdict(p), "start": None if usual_start else start}, cell["all"]["sharpe"], cell["observations"],
                   cell["all"]["trades"]) for row, results in zip(grid, cells) for p, cell in zip(row, results)
                  if p != sj_swing.SwingParams()],   # the research already counts SJ's own rules
    }


def _ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared."""
    _, where, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[where]


def _reading(cells, now, xs, ys, x, y) -> dict:
    """What the map says about the current rule and about searching for a better one."""
    table = {part: np.array([[c[part]["sharpe"] for c in row] for row in cells], dtype=float) for part in ("all", "first", "second")}
    r, c = now
    here = float(table["all"][r, c])
    around = table["all"][max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
    neighbours = (around.sum() - here) / max(around.size - 1, 1)
    enough = np.array([[min(c[p]["trades"] for p in ("first", "second")) >= MIN_TRADES for c in row] for row in cells])
    out = {
        "sharpe": here, "rank": int((table["all"] > here).sum()) + 1, "of": table["all"].size,
        "neighbours_sharpe": round(float(neighbours), 2),
        "neighbours_keep_pct": round(float(neighbours / here * 100)) if here > 0 else None,
        "profitable_pct": round(float(np.mean([[c["all"]["cagr_pct"] > 0 for c in row] for row in cells]) * 100)),
        "persistence": None, "winner": None,
    }
    if enough.sum() >= 8:
        first, second = table["first"][enough], table["second"][enough]
        if first.std() > 0 and second.std() > 0:
            out["persistence"] = round(float(np.corrcoef(_ranks(first), _ranks(second))[0, 1]), 2)
        rows, cols = np.nonzero(enough)
        best = int(np.argmax(first))
        out["winner"] = {x: xs[cols[best]], y: ys[rows[best]], "first_sharpe": float(first[best]),
                         "second_sharpe": float(second[best]), "second_rank": int((second > second[best]).sum()) + 1,
                         "of": int(enough.sum()), "typical_second_sharpe": round(float(np.median(second)), 2)}
    return out
