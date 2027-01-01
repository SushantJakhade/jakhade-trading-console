"""Market internals: what the stocks underneath NIFTY are doing.

An index is an average, and a few heavyweights can hold it up while most of
the market falls. Everything here comes from the daily bars SJ already keeps
for its universe of NIFTY 50 and midcap stocks, so the page needs no download
of its own.

These numbers describe the market; they do not time it. Over 2008-2026 NIFTY's
next 20 sessions averaged between +0.1% and +2.9% whatever share of the stocks
stood above their 200-day average, all within noise of its usual +1.0%. In the
last ten years alone, readings below 20% were followed by a rise 93% of the
time, which looks like a signal until you see it was one event, March 2020.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg
import sj_engine
import sj_swing
from indicators import round_price

YEAR = 252
RANGES = {"6m": 126, "1y": YEAR, "3y": 3 * YEAR, "all": None}
SPANS = {"d1": 1, "w1": 5, "m1": 21, "m6": 126}      # sessions behind each return column
# Before this share of the universe has a 200-day average, "% above it" says little.
MIN_COVERAGE = 0.5


def _sector_of() -> dict:
    return {symbol: name for name, symbols in cfg.SECTORS.items() for symbol in symbols}


def _share(condition: np.ndarray, counted: np.ndarray) -> np.ndarray:
    """Percentage of counted stocks meeting a condition, per day (NaN on days with none)."""
    total = counted.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, (condition & counted).sum(axis=1) / total * 100, np.nan)


def daily(mkt: sj_engine.Market, params=None) -> dict:
    """One value per session for every series on the page."""
    params = params or sj_swing.SwingParams()
    close, traded = mkt.C, np.isfinite(mkt.C)
    closes = pd.DataFrame(close)
    highest = closes.rolling(YEAR, min_periods=200).max().to_numpy()
    lowest = closes.rolling(YEAR, min_periods=200).min().to_numpy()
    before = np.vstack([np.full((1, mkt.m), np.nan), mkt.C_ff[:-1]])
    with np.errstate(invalid="ignore"):
        long_ok, short_ok = traded & np.isfinite(mkt.sma(200)), traded & np.isfinite(mkt.sma(50))
        above200, above50 = _share(close > mkt.sma(200), long_ok), _share(close > mkt.sma(50), short_ok)
        up, down = (close > before).sum(axis=1), (close < before).sum(axis=1)
        highs, lows = (close >= highest).sum(axis=1), (close <= lowest).sum(axis=1)
    thin = long_ok.sum(axis=1) < MIN_COVERAGE * mkt.m
    index = pd.Series(mkt.index_close)
    return {
        "nifty": mkt.index_close, "nifty_sma200": index.rolling(200).mean().to_numpy(),
        "above200": np.where(thin, np.nan, above200), "above50": np.where(thin, np.nan, above50),
        "up": up, "down": down, "highs": highs, "lows": lows,
        "qualifying": sj_engine.find_signals(mkt, params, 0, mkt.n).breadth,
    }


def _returns(mkt: sj_engine.Market, k: int) -> dict:
    """Return to bar k over each span, per stock and for NIFTY. No price that day: no day change."""
    out = {}
    for name, span in SPANS.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            stocks = mkt.C_ff[k] / mkt.C_ff[k - span] - 1 if k >= span else np.full(mkt.m, np.nan)
            index = mkt.index_close[k] / mkt.index_close[k - span] - 1 if k >= span else np.nan
        if span == 1:
            stocks = np.where(np.isfinite(mkt.C[k]), stocks, np.nan)
        out[name] = (stocks * 100, float(index * 100))
    return out


def stocks(mkt: sj_engine.Market, k: int, params=None) -> list:
    """Every stock at bar k: returns, distance from its average and its high, relative strength."""
    params = params or sj_swing.SwingParams()
    returns, sector = _returns(mkt, k), _sector_of()
    signals = sj_engine.find_signals(mkt, params, k, k + 1)
    qualifies = {int(c) for c in signals.col}
    lo = max(0, k - YEAR + 1)
    window = mkt.C[lo:k + 1]
    high = np.where(np.isfinite(window).any(axis=0), np.nanmax(np.where(np.isfinite(window), window, -np.inf), axis=0), np.nan)
    average = pd.DataFrame(mkt.sma(200)[max(0, k - 9):k + 1]).ffill().iloc[-1].to_numpy()     # of its last traded day
    with np.errstate(invalid="ignore", divide="ignore"):
        vs_average = (mkt.C_ff[k] / average - 1) * 100
        off_high = (mkt.C_ff[k] / high - 1) * 100
    half_year = pd.Series(returns["m6"][0])
    strength = half_year.rank(pct=True) * 99          # 0 weakest, 99 strongest of the universe
    return [{"symbol": symbol, "sector": sector.get(symbol, "Other"), "price": mkt.C_ff[k, j],
             **{name: values[j] for name, (values, _) in returns.items()},
             "vs200": vs_average[j], "off_high": off_high[j], "strength": strength.iloc[j], "qualifies": j in qualifies}
            for j, symbol in enumerate(mkt.symbols) if np.isfinite(mkt.C_ff[k, j])]


def moves(history) -> list:
    """Price and change over a day, a week and a month for every stock, for the heatmap."""
    from symbol_search import NAMES
    mkt = sj_swing.market(history)
    k, sector = mkt.n - 1, _sector_of()
    changes = {name: values for name, (values, _) in _returns(mkt, k).items() if name in ("d1", "w1", "m1")}
    return [{"symbol": symbol, "ticker": symbol, "name": NAMES.get(symbol, symbol), "sector": sector.get(symbol, "Other"),
             "price": round_price(mkt.C_ff[k, j]), "as_of": mkt.date_strings[k],
             **{name: round(float(v[j]), 2) if np.isfinite(v[j]) else None for name, v in changes.items()}}
            for j, symbol in enumerate(mkt.symbols) if np.isfinite(mkt.C_ff[k, j])]


def _state(month: float, half_year: float):
    """Where a sector stands against NIFTY, or None while it has no six-month history."""
    if not (np.isfinite(month) and np.isfinite(half_year)):
        return None
    if half_year > 0:
        return "Leading" if month > 0 else "Weakening"
    return "Improving" if month > 0 else "Lagging"


def sectors(rows: list, index_returns: dict) -> list:
    """Equal-weighted sector averages, measured against NIFTY over one and six months."""
    out = []
    for name, group in pd.DataFrame(rows).groupby("sector", sort=False):
        month, half_year = (float(group[span].mean() - index_returns[span]) for span in ("m1", "m6"))
        known = group["vs200"].dropna()
        out.append({
            "sector": name, "stocks": len(group), "above200": float((known > 0).mean() * 100) if len(known) else None,
            **{span: float(group[span].mean()) for span in SPANS},
            "vs_nifty_m1": month, "vs_nifty_m6": half_year, "qualifies": int(group["qualifies"].sum()),
            "state": _state(month, half_year),
        })
    return sorted(out, key=lambda s: (np.isnan(s["vs_nifty_m1"]), -s["vs_nifty_m1"]))


def snapshot(mkt: sj_engine.Market, series: dict, k: int) -> dict:
    """The headline numbers at bar k, with where they stood a week and a month before."""
    def at(name, back=0):
        value = series[name][k - back] if k >= back else np.nan
        return float(value) if np.isfinite(value) else None

    seen = series["above200"][:k + 1]
    seen = seen[np.isfinite(seen)]
    average = at("nifty_sma200")
    return {
        "nifty": at("nifty"), "nifty_change": (at("nifty") / at("nifty", 1) - 1) * 100 if at("nifty", 1) else None,
        "nifty_vs200": (at("nifty") / average - 1) * 100 if average else None,
        **{name: {"now": at(name), "week_ago": at(name, 5), "month_ago": at(name, 21)} for name in ("above200", "above50")},
        "above200_lower_than_pct": float((seen > seen[-1]).mean() * 100) if len(seen) else None,
        "up": int(series["up"][k]), "down": int(series["down"][k]),
        "highs": int(series["highs"][k]), "lows": int(series["lows"][k]),
    }


def _rounded(rows: list) -> list:
    return [{name: round(float(v), 2) if isinstance(v, float) else v for name, v in row.items()} for row in rows]


def report(history, span: str = "1y", params=None) -> dict:
    """Everything the Market Internals page shows. `history` may end in a bar that is still forming."""
    if span not in RANGES:
        raise ValueError("range must be one of " + ", ".join(RANGES))
    params = (params or sj_swing.SwingParams()).validate()
    mkt = sj_swing.market(history)
    k = mkt.n - 1
    series = daily(mkt, params)
    rows = stocks(mkt, k, params)
    usable = np.flatnonzero(np.isfinite(series["above200"]))
    first = int(usable[0]) if len(usable) else 0
    if RANGES[span]:
        first = max(first, mkt.n - RANGES[span])
    digits = {"nifty": 2, "nifty_sma200": 2, "above200": 1, "above50": 1}
    return {
        "as_of": mkt.date_strings[k], "provisional": not sj_swing.bar_is_final(mkt.dates[k]),
        "days_old": (sj_swing.now_ist().date() - mkt.dates[k].date()).days,
        "missing": sj_swing.without_price(mkt.C, k),
        "universe": len(rows), "range": span, "since": mkt.date_strings[int(usable[0])] if len(usable) else None,
        "today": snapshot(mkt, series, k),
        "sell_off": {"qualifying": int(series["qualifying"][k]), "threshold": params.panic_breadth or None,
                     "regime_ok": bool(mkt.market_ok(params.market_sma)[k])},
        "series": {"dates": mkt.date_strings[first:],
                   **{name: (np.round(values[first:].astype(float), digits[name]) if name in digits else values[first:]).tolist()
                      for name, values in series.items() if name not in ("up", "down")}},
        "sectors": _rounded(sectors(rows, {name: index for name, (_, index) in _returns(mkt, k).items()})),
        "stocks": _rounded(rows),
    }
