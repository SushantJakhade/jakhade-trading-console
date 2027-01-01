"""The day-by-day SJ v2 engine, kept as the referee for sj_engine.py.

This is the engine that produced every result up to November 2026 (plus the
`rank_by` setting added since): it walks each session, asks each stock the
entry and exit questions in order, and is easy to check against the rules by
reading it. test_sj_engine.py runs
it beside the vectorised engine and requires identical output, field by field.

Change a rule here only together with sj_engine.py, and only when the rule
itself is meant to change.
"""

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

import config as cfg
from costs import delivery_side_charges
from sj_swing import INDEX, MIN_FILL, TRADING_DAYS, SwingParams


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    symbols: list
    O: np.ndarray  # noqa: E741  (OHLC arrays: dates x symbols)
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    sma_trend: np.ndarray
    sma_exit: np.ndarray
    dip: np.ndarray
    atr: np.ndarray
    market_ok: np.ndarray
    index_close: np.ndarray = field(default=None)


def build_panel(history: dict, params: SwingParams) -> Panel:
    """Align every symbol on the NIFTY 50 trading calendar.

    Indicators are computed on each stock's own bars first: Yahoo sometimes
    adds a flat bar on an exchange holiday or skips a day for one ticker, and
    a single gap inside a wide frame would blank that stock's 200-day
    average for the next 200 sessions.
    """
    if INDEX not in history:
        raise ValueError("NIFTY 50 history is required")
    symbols = sorted(s for s in history if s != INDEX)
    dates = history[INDEX].index
    latest = max((history[s].index[-1] for s in symbols if len(history[s])), default=dates[-1])
    if latest > dates[-1]:
        # The index can lag the stocks by a session in a fresh download.
        tail = set().union(*[set(history[s].index[history[s].index > dates[-1]]) for s in symbols])
        dates = dates.append(pd.DatetimeIndex(sorted(tail)))
    cols = {name: {} for name in ("O", "H", "L", "C", "sma_trend", "sma_exit", "dip", "atr")}
    for s in symbols:
        f = history[s]
        f = f[~f.index.duplicated(keep="last")]
        f = f[f.index.isin(dates) & f["Close"].notna()]
        c, hi, lo = f["Close"], f["High"], f["Low"]
        prev = c.shift(1)
        tr = np.fmax(hi - lo, np.fmax((hi - prev).abs(), (lo - prev).abs()))
        cols["O"][s], cols["H"][s], cols["L"][s], cols["C"][s] = f["Open"], hi, lo, c
        cols["sma_trend"][s] = c.rolling(params.trend_sma, min_periods=params.trend_sma).mean()
        cols["sma_exit"][s] = c.rolling(params.exit_sma, min_periods=params.exit_sma).mean()
        cols["dip"][s] = c / c.shift(params.dip_lookback) - 1
        cols["atr"][s] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    def wide(name):
        return pd.DataFrame(cols[name], columns=symbols).reindex(dates).to_numpy(float)

    idx = history[INDEX]["Close"].reindex(dates).ffill()
    market_ok = (idx > idx.rolling(params.market_sma, min_periods=params.market_sma).mean()).to_numpy()
    return Panel(
        dates=dates, symbols=symbols,
        O=wide("O"), H=wide("H"), L=wide("L"), C=wide("C"),
        sma_trend=wide("sma_trend"), sma_exit=wide("sma_exit"), dip=wide("dip"), atr=wide("atr"),
        market_ok=market_ok, index_close=idx.to_numpy(float),
    )


def breadth(panel: Panel, k: int, params: SwingParams) -> int:
    """How many stocks pass every entry rule at bar k, held or not."""
    if not panel.market_ok[k]:
        return 0
    c = panel.C[k]
    with np.errstate(invalid="ignore"):
        ok = (panel.dip[k] <= params.dip_threshold) & (c > panel.sma_trend[k]) & np.isfinite(panel.atr[k]) & (panel.atr[k] > 0)
        if params.confirm_upper_half:
            ok &= (c - panel.L[k]) > 0.5 * (panel.H[k] - panel.L[k])
    return int(ok.sum())


def size_slots(panel: Panel, k: int, params: SwingParams) -> int:
    """Position size divisor for signals at bar k: equity / this per position."""
    if params.panic_breadth and breadth(panel, k, params) >= params.panic_breadth:
        return min(params.panic_slots, params.slots)   # never smaller than a normal position
    return params.slots


def candidates(panel: Panel, k: int, params: SwingParams, exclude=()) -> list:
    """Signals at bar k, biggest fall (in percent, or in ATR units) first: [(col, dip, depth)]."""
    if not panel.market_ok[k]:
        return []
    c, dip = panel.C[k], panel.dip[k]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (dip <= params.dip_threshold) & (c > panel.sma_trend[k]) & np.isfinite(panel.atr[k]) & (panel.atr[k] > 0)
        if params.confirm_upper_half:
            ok &= (c - panel.L[k]) > 0.5 * (panel.H[k] - panel.L[k])
        depth = dip / (panel.atr[k] / c)
    # Breadth counts every qualifying stock, held or not: it measures the
    # sell-off, not how many slots are free.
    if int(ok.sum()) < params.min_breadth:
        return []
    cols = [j for j in np.flatnonzero(ok) if panel.symbols[j] not in exclude]
    cols.sort(key=lambda j: (dip if params.rank_by == "fall" else depth)[j])
    return [(j, float(dip[j]), float(depth[j])) for j in cols]


def blocked_candidates(panel: Panel, k: int, params: SwingParams, exclude=()) -> list:
    """Dip setups at bar k that exactly one filter rule rejected: [(col, gate)].

    Setups that passed every rule are not returned; the caller decides which
    of those the slot limit turned away.
    """
    c, dip, atr = panel.C[k], panel.dip[k], panel.atr[k]
    with np.errstate(invalid="ignore"):
        core = (dip <= params.dip_threshold) & np.isfinite(atr) & (atr > 0) & np.isfinite(c)
        checks = {"market_regime": np.full(len(c), bool(panel.market_ok[k])),
                  "trend_filter": c > panel.sma_trend[k]}
        if params.confirm_upper_half:
            checks["close_confirmation"] = (c - panel.L[k]) > 0.5 * (panel.H[k] - panel.L[k])
    failed = np.zeros(len(c), dtype=int)
    for ok in checks.values():
        failed += ~ok
    out = []
    for col in np.flatnonzero(core & (failed == 1)):
        if panel.symbols[col] in exclude:
            continue
        out.append((int(col), next(g for g, ok in checks.items() if not ok[col])))
    return out


def ghost_trade(panel: Panel, col: int, k: int, params: SwingParams) -> dict | None:
    """Follow a setup signalled at bar k's close to its exit, by the backtest's rules.

    Entry is the next open (or this close), the disaster stop is checked on
    each later bar's low, and an exit decided at a close fills at the next
    open. Returns None when there is no fill or the trade is still open at
    the end of the data.
    """
    n = len(panel.dates)
    if params.entry == "open":
        e = k + 1
        if e >= n:
            return None
        px = panel.O[e, col]
    else:
        e, px = k, panel.C[k, col]
    if not math.isfinite(px) or px <= 0:
        return None
    stop = px - params.stop_atr * panel.atr[k, col] if params.stop_atr else -math.inf
    first_stop_bar = e if params.entry == "open" else e + 1
    last_close = px
    for j in range(e, n):
        o, lo, c = panel.O[j, col], panel.L[j, col], panel.C[j, col]
        if j >= first_stop_bar and math.isfinite(lo) and lo <= stop:
            return {"entry_k": e, "exit_k": j, "entry": px, "reason": "STOP",
                    "exit": min(o, stop) if math.isfinite(o) else stop}
        if math.isfinite(c):
            last_close = c
        if j == n - 1:
            return None
        if params.entry == "close" and j == e:
            continue
        reason = "BOUNCE" if math.isfinite(c) and c > panel.sma_exit[j, col] else \
            "TIME" if j - e >= params.max_hold_days else None
        if reason:
            nxt = panel.O[j + 1, col]
            return {"entry_k": e, "exit_k": j + 1, "entry": px, "reason": reason,
                    "exit": nxt if math.isfinite(nxt) else last_close}
    return None


class _GhostLog:
    """Collects gate-blocked setups during a backtest, one open ghost per stock and gate.

    A dip that stays blocked for a week is one missed trade, not five, so a
    new ghost for the same stock and gate starts only after the last one exits.
    Each ghost is sized at the strategy's per-slot notional with full charges.
    """

    def __init__(self, panel, params, capital, cost_multiplier, sink):
        self.p, self.params, self.sink = panel, params, sink
        self.notional = capital / params.slots
        self.cost_multiplier = cost_multiplier
        self.busy_until = {}

    def add(self, col, k, gate):
        if k <= self.busy_until.get((col, gate), -1):
            return
        trade = ghost_trade(self.p, col, k, self.params)
        if trade is None:
            return
        self.busy_until[(col, gate)] = trade["exit_k"]
        px, x = trade["entry"], trade["exit"]
        qty = int(self.notional / (px * 1.002))
        if qty <= 0:
            return
        fees = (delivery_side_charges(qty * px, "BUY") + delivery_side_charges(qty * x, "SELL")) * self.cost_multiplier
        pnl = (x - px) * qty - fees
        self.sink.append({
            "gate": gate, "symbol": self.p.symbols[col],
            "signal_date": self.p.dates[k].strftime("%Y-%m-%d"),
            "entry_time": self.p.dates[trade["entry_k"]].strftime("%Y-%m-%d"),
            "exit_time": self.p.dates[trade["exit_k"]].strftime("%Y-%m-%d"),
            "entry": round(px, 4), "exit": round(x, 4), "quantity": qty,
            "reason": trade["reason"], "hold_days": trade["exit_k"] - trade["entry_k"],
            "pnl": round(pnl, 2), "return_pct": round(pnl / (px * qty) * 100, 3),
        })


@dataclass
class _Pos:
    col: int
    qty: int
    entry: float
    k: int
    stop: float
    dip: float
    depth: float
    buy_charges: float


def backtest(history: dict, params: SwingParams = None, capital: float = None,
             start: str = None, cash_yield: float = 0.0, cost_multiplier: float = 1.0,
             ghosts: list = None) -> dict:
    """Simulate the strategy day by day: decide at the close, fill at the next open.

    `cash_yield` credits idle cash at an annual rate (a liquid fund);
    `cost_multiplier` scales every charge for cost stress tests. Pass a list
    as `ghosts` to collect every candidate a single gate blocked, followed to
    its exit by the same rules (see ghost_trade); the backtest is unchanged.
    """
    params = (params or SwingParams()).validate()

    def charges(value, side):
        return delivery_side_charges(value, side) * cost_multiplier

    capital = float(capital or cfg.SJ_SWING_CAPITAL)
    p = build_panel(history, params)
    warm = max(params.trend_sma, params.market_sma) + 1
    k0 = warm if start is None else max(warm, int(p.dates.searchsorted(pd.Timestamp(start))))
    if k0 >= len(p.dates) - 1:
        raise ValueError("Not enough history for the backtest window")
    daily_yield = cash_yield / TRADING_DAYS
    # Last finite close per symbol, so a held stock with missing sessions is
    # marked at its last traded price instead of turning equity into NaN.
    c_ff = pd.DataFrame(p.C).ffill().to_numpy()

    def last_close(k, col, fallback):
        px = c_ff[k, col]
        return px if math.isfinite(px) else fallback

    cash = capital
    pos = {}
    pend_in, pend_out = [], {}
    ghost_log = _GhostLog(p, params, capital, cost_multiplier, ghosts) if ghosts is not None else None
    trades, equity, exposure = [], [], []

    def close_pos(sym, px, k, reason):
        nonlocal cash
        q = pos.pop(sym)
        sell_charges = charges(q.qty * px, "SELL")
        cash += q.qty * px - sell_charges
        pnl = (px - q.entry) * q.qty - q.buy_charges - sell_charges
        trades.append({
            "symbol": sym, "side": "LONG", "strategy": "SJ_SWING", "quantity": q.qty,
            "entry": round(q.entry, 4), "exit": round(px, 4),
            "entry_time": p.dates[q.k].strftime("%Y-%m-%d"), "exit_time": p.dates[k].strftime("%Y-%m-%d"),
            "hold_days": k - q.k, "reason": reason, "pnl": round(pnl, 2),
            "return_pct": round(pnl / (q.entry * q.qty) * 100, 3),
            "charges": round(q.buy_charges + sell_charges, 2),
            "dip_pct": round(q.dip * 100, 2), "depth_atr": round(q.depth, 2),
            "confidence": round(min(1.0, abs(q.depth) / 6), 3),
        })

    def open_pos(col, px, k, dip, depth, eq_now, divisor):
        nonlocal cash
        if not math.isfinite(px) or px <= 0:
            return
        target = eq_now / divisor
        if cash < MIN_FILL * target:
            return
        budget = min(cash, target)
        qty = int(budget / (px * 1.002))
        if qty <= 0:
            return
        buy_charges = charges(qty * px, "BUY")
        if qty * px + buy_charges > cash:
            return
        cash -= qty * px + buy_charges
        stop = px - params.stop_atr * p.atr[k - 1 if params.entry == "open" else k, col] if params.stop_atr else -math.inf
        pos[p.symbols[col]] = _Pos(col, qty, px, k, stop, dip, depth, buy_charges)

    for k in range(k0, len(p.dates)):
        if k > k0:
            cash *= 1 + daily_yield
        O, L, C = p.O[k], p.L[k], p.C[k]  # noqa: E741
        # 1) next-open executions decided at the previous close
        for sym, reason in list(pend_out.items()):
            if sym in pos:
                px = O[pos[sym].col]
                close_pos(sym, px if math.isfinite(px) else last_close(k - 1, pos[sym].col, pos[sym].entry), k, reason)
        pend_out = {}
        if pend_in:
            eq_open = cash + sum(q.qty * (O[q.col] if math.isfinite(O[q.col]) else last_close(k - 1, q.col, q.entry))
                                 for q in pos.values())
            for col, dip, depth in pend_in:
                if len(pos) >= params.slots:
                    break
                if p.symbols[col] not in pos:
                    open_pos(col, O[col], k, dip, depth, eq_open, size_slots(p, k - 1, params))
            if ghost_log is not None:
                for col, _, _ in pend_in:
                    if p.symbols[col] not in pos:
                        ghost_log.add(col, k - 1, "slots_full")
            pend_in = []
        # 2) disaster stops (intraday low)
        for sym, q in list(pos.items()):
            if math.isfinite(L[q.col]) and L[q.col] <= q.stop:
                close_pos(sym, min(O[q.col], q.stop) if math.isfinite(O[q.col]) else q.stop, k, "STOP")
        # 3) mark to market
        invested = sum(q.qty * last_close(k, q.col, q.entry) for q in pos.values())
        eq = cash + invested
        equity.append(eq)
        exposure.append(invested / eq if eq > 0 else 0.0)
        if k == len(p.dates) - 1:
            break
        # 4) exits for tomorrow's open
        for sym, q in pos.items():
            if k == q.k and params.entry == "close":
                continue
            if math.isfinite(C[q.col]) and C[q.col] > p.sma_exit[k, q.col]:
                pend_out[sym] = "BOUNCE"
            elif k - q.k >= params.max_hold_days:
                pend_out[sym] = "TIME"
        # 5) new signals
        free = params.slots - len(pos) + len(pend_out)
        if ghost_log is not None:
            ranked = candidates(p, k, params, exclude=set(pos))
            for col, _, _ in ranked[max(free, 0):]:
                ghost_log.add(col, k, "slots_full")
            for col, gate in blocked_candidates(p, k, params, exclude=set(pos)):
                ghost_log.add(col, k, gate)
        if free > 0:
            cands = (ranked if ghost_log is not None else candidates(p, k, params, exclude=set(pos)))[:free]
            if params.entry == "close":
                for col, dip, depth in cands:
                    if len(pos) - len(pend_out) < params.slots:
                        open_pos(col, C[col], k, dip, depth, eq, size_slots(p, k, params))
            else:
                pend_in = cands

    eq_series = pd.Series(equity, index=p.dates[k0:k0 + len(equity)])
    open_positions = [{"symbol": s, "entry": q.entry, "quantity": q.qty,
                       "entry_time": p.dates[q.k].strftime("%Y-%m-%d")} for s, q in pos.items()]
    index_series = pd.Series(p.index_close[k0:k0 + len(equity)], index=eq_series.index)
    result = summarize(eq_series, trades, capital, float(np.mean(exposure)), index_series,
                       params, open_positions, cash_yield)
    result["cost_multiplier"] = cost_multiplier
    return result


def _equity_stats(eq: pd.Series) -> dict:
    ret = eq.pct_change().dropna()
    years = max(len(ret) / TRADING_DAYS, 1e-9)
    total = float(eq.iloc[-1] / eq.iloc[0] - 1)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) if eq.iloc[-1] > 0 else -1.0
    vol = ret.std()
    downside = ret[ret < 0].std()
    dd = eq / eq.cummax() - 1
    return {
        "total_return_pct": round(total * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "sharpe": round(float(ret.mean() / vol * math.sqrt(TRADING_DAYS)), 2) if vol > 0 else 0.0,
        "sortino": round(float(ret.mean() / downside * math.sqrt(TRADING_DAYS)), 2) if downside > 0 else 0.0,
        "max_drawdown_pct": round(float(-dd.min() * 100), 2),
        "calmar": round(float(cagr / -dd.min()), 2) if dd.min() < 0 else 0.0,
    }


def _yearly(eq: pd.Series) -> dict:
    yearly = eq.groupby(eq.index.year).last()
    base = [eq.iloc[0]] + list(yearly.iloc[:-1])
    return {int(y): round(float(v / b - 1) * 100, 2) for y, v, b in zip(yearly.index, yearly, base)}


def summarize(eq: pd.Series, trades: list, capital: float, exposure: float, index_close: pd.Series,
              params: SwingParams, open_positions=None, cash_yield=0.0) -> dict:
    rets = np.array([t["return_pct"] for t in trades]) if trades else np.array([])
    pnls = np.array([t["pnl"] for t in trades]) if trades else np.array([])
    gains, losses = pnls[pnls > 0].sum(), -pnls[pnls < 0].sum()
    years = max(len(eq) / TRADING_DAYS, 1e-9)
    by_year = {}
    for t in trades:
        by_year.setdefault(t["exit_time"][:4], []).append(t["return_pct"])
    stats = _equity_stats(eq)
    bench = _equity_stats(index_close.dropna()) if index_close.notna().sum() > 2 else {}
    t_stat = float(rets.mean() / (rets.std(ddof=1) / math.sqrt(len(rets)))) if len(rets) > 2 and rets.std() > 0 else 0.0
    return {
        "strategy": "SJ_SWING",
        "params": asdict(params),
        "cash_yield_pct": round(cash_yield * 100, 2),
        "start": eq.index[0].strftime("%Y-%m-%d"),
        "end": eq.index[-1].strftime("%Y-%m-%d"),
        "initial_capital": capital,
        "current_capital": round(float(eq.iloc[-1]), 2),
        "total_pnl": round(float(eq.iloc[-1] - capital), 2),
        **stats,
        "exposure_pct": round(exposure * 100, 1),
        "total_trades": len(trades),
        "trades_per_year": round(len(trades) / years, 1),
        "wins": int((pnls > 0).sum()),
        "losses": int((pnls <= 0).sum()),
        "win_rate_pct": round(float((pnls > 0).mean() * 100), 1) if len(pnls) else 0.0,
        "avg_trade_pct": round(float(rets.mean()), 3) if len(rets) else 0.0,
        "median_trade_pct": round(float(np.median(rets)), 3) if len(rets) else 0.0,
        "t_stat": round(t_stat, 2),
        # None, not 0, without a losing trade: changed on purpose in both engines.
        "profit_factor": round(float(gains / losses), 2) if losses > 0 else (None if gains > 0 else 0.0),
        "avg_win": round(float(pnls[pnls > 0].mean()), 2) if (pnls > 0).any() else 0.0,
        "avg_loss": round(float(pnls[pnls < 0].mean()), 2) if (pnls < 0).any() else 0.0,
        "best_trade": round(float(pnls.max()), 2) if len(pnls) else 0.0,
        "worst_trade": round(float(pnls.min()), 2) if len(pnls) else 0.0,
        "avg_hold_days": round(float(np.mean([t["hold_days"] for t in trades])), 1) if trades else 0.0,
        "total_charges": round(float(sum(t["charges"] for t in trades)), 2),
        "exit_reasons": {r: sum(1 for t in trades if t["reason"] == r) for r in ("BOUNCE", "TIME", "STOP")},
        "yearly_returns_pct": _yearly(eq),
        "yearly_trade_avg_pct": {y: round(float(np.mean(v)), 3) for y, v in sorted(by_year.items())},
        "benchmark": {"name": "NIFTY 50 buy & hold (price index, excludes ~1.3%/yr dividends)", **bench,
                      "yearly_returns_pct": _yearly(index_close.dropna()) if bench else {}},
        "equity_dates": [d.strftime("%Y-%m-%d") for d in eq.index],
        "equity_curve": [round(float(v), 2) for v in eq],
        "benchmark_curve": [round(float(v), 2) for v in
                            index_close.ffill().bfill() / index_close.ffill().bfill().iloc[0] * capital],
        "trade_history": trades,
        "open_positions": open_positions or [],
    }


def random_entry_control(history: dict, params: SwingParams = None, samples_per_symbol=40, seed=0) -> dict:
    """Same filters and exits, random entry days and no dip condition.

    Answers "is this just market drift?": if random entries earn as much
    per trade as the dip entries, the dip is not the edge.
    """
    params = (params or SwingParams()).validate()
    p = build_panel(history, params)
    rng = np.random.default_rng(seed)
    warm = max(params.trend_sma, params.market_sma) + 1
    notional = cfg.SJ_SWING_CAPITAL / params.slots
    rets = []
    for col in range(len(p.symbols)):
        hi = len(p.dates) - params.max_hold_days - 3
        if hi <= warm:
            continue
        for k in rng.choice(np.arange(warm, hi), size=min(samples_per_symbol, hi - warm), replace=False):
            if not (p.market_ok[k] and p.C[k, col] > p.sma_trend[k, col]):
                continue
            e = k + 1
            px = p.O[e, col]
            if not math.isfinite(px):
                continue
            j = e
            while j < len(p.dates) - 1:
                if p.C[j, col] > p.sma_exit[j, col] or j - e >= params.max_hold_days:
                    break
                j += 1
            x = p.O[j + 1, col] if j + 1 < len(p.dates) else p.C[j, col]
            if math.isfinite(x):
                cost = (delivery_side_charges(notional, "BUY") + delivery_side_charges(notional * x / px, "SELL")) / notional
                rets.append((x / px - 1 - cost) * 100)
    rets = np.array(rets)
    return {"n": len(rets), "avg_trade_pct": round(float(rets.mean()), 3) if len(rets) else 0.0,
            "win_rate_pct": round(float((rets > 0).mean() * 100), 1) if len(rets) else 0.0}
