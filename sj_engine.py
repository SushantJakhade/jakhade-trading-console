"""Vectorised core of the SJ v2 engine.

The obvious simulation walks every day and asks every stock the same
questions, then does it all again for the next variant. Two facts make almost
all of that work reusable:

1. An indicator depends on prices and one setting. A 200-day average does not
   care what the dip threshold is, so a `Market` computes each table once and
   every variant shares it.
2. Once a position is open, its exit depends only on that stock's own prices,
   never on the rest of the book. So the exit of every possible signal is
   worked out up front, all at once (`follow`), and the walk through time
   (`walk`) only decides which signals got a slot and how large they were.

The numbers are the ones the day-by-day engine gives, to the last bit. That
engine lives on in tests/trading/reference_sj_engine.py as the referee.

This module knows nothing about configuration: sj_swing.py passes the rules in.
"""

from __future__ import annotations

import math
import threading
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OPEN, BOUNCE, TIME, STOP = 0, 1, 2, 3
REASONS = ("OPEN", "BOUNCE", "TIME", "STOP")
_FIELDS = ("Open", "High", "Low", "Close")

# Derived tables kept per market (about 2.4 MB each for 120 stocks x 10 years).
_MAX_TABLES = 16
_MAX_MARKETS = 3


def _frozen(arr: np.ndarray) -> np.ndarray:
    arr.flags.writeable = False
    return arr


# ─────────────────────────────────────────────────────────
# Market: one calendar, every indicator once
# ─────────────────────────────────────────────────────────

class Market:
    """Daily bars of a whole universe on one calendar, with indicators computed on demand.

    Indicators run on each stock's own bars and are placed on the calendar
    afterwards: Yahoo sometimes adds a flat bar on an exchange holiday or
    skips a day for one ticker, and a single gap inside an aligned table
    would blank that stock's 200-day average for the next 200 sessions.

    All tables are dates x symbols and read-only, because every caller shares them.
    """

    def __init__(self, history: dict, index_symbol: str):
        if index_symbol not in history:
            raise ValueError("NIFTY 50 history is required")
        self.index_symbol = index_symbol
        self.symbols = sorted(s for s in history if s != index_symbol)
        self.dates = self._calendar(history, index_symbol)
        self.n, self.m = len(self.dates), len(self.symbols)
        self.date_strings = np.datetime_as_string(self.dates.to_numpy().astype("datetime64[D]")).tolist()
        self.years = self.dates.year.to_numpy()
        self._tables = OrderedDict()
        self._lock = threading.Lock()

        calendar = self.dates.as_unit("ns").asi8
        rows, columns = [], []
        for sym in self.symbols:
            frame = history[sym]
            stamps = frame.index.as_unit("ns").asi8
            spot = np.searchsorted(calendar, stamps)
            close = frame["Close"].to_numpy(dtype=float)
            # Last bar of a duplicated day, on the calendar, with a price.
            keep = np.append(stamps[1:] != stamps[:-1], True) if len(stamps) else np.zeros(0, dtype=bool)
            keep &= (spot < self.n) & ~np.isnan(close)
            keep[keep] = calendar[spot[keep]] == stamps[keep]
            rows.append(spot[keep])
            columns.append([frame[name].to_numpy(dtype=float)[keep] for name in _FIELDS])

        # `_own` tables hold each stock's own bars packed to the top; `_src` and
        # `_dst` move their cells onto the calendar.
        self._depth = max((len(r) for r in rows), default=0)
        own = {name: np.full((self._depth, self.m), np.nan) for name in _FIELDS}
        src, dst = [], []
        for j, (spots, fields) in enumerate(zip(rows, columns)):
            count = len(spots)
            for name, values in zip(_FIELDS, fields):
                own[name][:count, j] = values
            src.append(np.arange(count) * self.m + j)
            dst.append(spots * self.m + j)
        self._src = np.concatenate(src) if src else np.zeros(0, dtype=np.int64)
        self._dst = np.concatenate(dst) if dst else np.zeros(0, dtype=np.int64)

        self.O, self.H, self.L, self.C = (self._place(own[name]) for name in _FIELDS)
        self._own_close = own["Close"]
        self._own_range = self._true_range(own["High"], own["Low"], own["Close"])
        # Last finite close, so a held stock with missing sessions is marked at
        # its last traded price instead of turning equity into NaN.
        self.C_ff = _frozen(pd.DataFrame(self.C).ffill().to_numpy(copy=True))
        self._index = history[index_symbol]["Close"].reindex(self.dates).ffill()
        self.index_close = _frozen(self._index.to_numpy(dtype=float, copy=True))

    @staticmethod
    def _calendar(history: dict, index_symbol: str) -> pd.DatetimeIndex:
        dates = history[index_symbol].index
        stocks = [f for s, f in history.items() if s != index_symbol]
        latest = max((f.index[-1] for f in stocks if len(f)), default=dates[-1])
        if latest > dates[-1]:
            # The index can lag the stocks by a session in a fresh download.
            tail = set().union(*[set(f.index[f.index > dates[-1]]) for f in stocks])
            dates = dates.append(pd.DatetimeIndex(sorted(tail)))
        return dates

    @staticmethod
    def _true_range(high, low, close):
        prev = np.full_like(close, np.nan)
        prev[1:] = close[:-1]
        return np.fmax(high - low, np.fmax(np.abs(high - prev), np.abs(low - prev)))

    def _place(self, own: np.ndarray) -> np.ndarray:
        out = np.full((self.n, self.m), np.nan)
        out.reshape(-1)[self._dst] = own.reshape(-1)[self._src]
        return _frozen(out)

    def _table(self, key: tuple, build):
        hit = self._tables.get(key)
        if hit is None:
            hit = build()
            with self._lock:
                self._tables[key] = hit
                while len(self._tables) > _MAX_TABLES:
                    self._tables.popitem(last=False)
        else:
            with self._lock:
                if key in self._tables:
                    self._tables.move_to_end(key)
        return hit

    # The batched pandas calls below run the same compiled loops, column by
    # column, as one call per stock would.

    def sma(self, window: int) -> np.ndarray:
        return self._table(("sma", window), lambda: self._place(
            pd.DataFrame(self._own_close).rolling(window, min_periods=window).mean().to_numpy()))

    def dip(self, lookback: int) -> np.ndarray:
        """Return over the last `lookback` of the stock's own bars."""
        def build():
            own = np.full_like(self._own_close, np.nan)
            if lookback < self._depth:
                with np.errstate(invalid="ignore", divide="ignore"):
                    own[lookback:] = self._own_close[lookback:] / self._own_close[:-lookback] - 1
            return self._place(own)
        return self._table(("dip", lookback), build)

    @property
    def atr(self) -> np.ndarray:
        """14-day average true range (Wilder)."""
        return self._table(("atr",), lambda: self._place(
            pd.DataFrame(self._own_range).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()))

    def market_ok(self, window: int) -> np.ndarray:
        """True on days the index closed above its `window`-day average."""
        return self._table(("market_ok", window), lambda: _frozen(
            (self._index > self._index.rolling(window, min_periods=window).mean()).to_numpy(copy=True)))

    def next_bounce(self, window: int) -> np.ndarray:
        """First bar at or after each bar that closes above the exit average; `n` when none does."""
        def build():
            with np.errstate(invalid="ignore"):
                above = self.C > self.sma(window)
            bars = np.where(above, np.arange(self.n)[:, None], self.n)
            return _frozen(np.minimum.accumulate(bars[::-1], axis=0)[::-1].astype(np.int32))
        return self._table(("next_bounce", window), build)


_markets = OrderedDict()
_markets_lock = threading.Lock()


def content_key(history: dict) -> tuple:
    """Checksum of every bar. Frames are ordinary mutable objects, so their identity is not enough."""
    return tuple((sym, frame.shape, tuple(frame.columns), zlib.crc32(frame.index.asi8),
                  zlib.crc32(np.ascontiguousarray(frame.to_numpy())))
                 for sym, frame in history.items())


def market_for(history, index_symbol: str) -> Market:
    """The `Market` for this history, reused while the prices are the same. A Market passes through."""
    if isinstance(history, Market):
        return history
    key = (index_symbol, content_key(history))
    with _markets_lock:
        hit = _markets.get(key)
        if hit is not None:
            _markets.move_to_end(key)
            return hit
    market = Market(history, index_symbol)
    with _markets_lock:
        _markets[key] = market
        while len(_markets) > _MAX_MARKETS:
            _markets.popitem(last=False)
    return market


# ─────────────────────────────────────────────────────────
# Signals and what becomes of them
# ─────────────────────────────────────────────────────────

@dataclass
class Signals:
    """Every setup that passed the entry rules, by day and then in buying order."""
    k: np.ndarray        # bar whose close gave the signal
    col: np.ndarray
    dip: np.ndarray
    depth: np.ndarray    # dip in ATR units
    breadth: np.ndarray  # per bar: how many stocks qualified that day


def find_signals(mkt: Market, rules, k0: int, k1: int) -> Signals:
    """Setups at the closes of bars k0..k1-1 under `rules` (a SwingParams)."""
    dip = mkt.dip(rules.dip_lookback)
    with np.errstate(invalid="ignore"):
        flat = np.flatnonzero(dip[k0:k1] <= rules.dip_threshold) + k0 * mkt.m
    k, col = np.divmod(flat, mkt.m)
    close, atr = mkt.C.reshape(-1)[flat], mkt.atr.reshape(-1)[flat]
    with np.errstate(invalid="ignore"):
        keep = mkt.market_ok(rules.market_sma)[k] & (close > mkt.sma(rules.trend_sma).reshape(-1)[flat]) \
            & np.isfinite(atr) & (atr > 0)
        if rules.confirm_upper_half:
            high, low = mkt.H.reshape(-1)[flat], mkt.L.reshape(-1)[flat]
            keep &= (close - low) > 0.5 * (high - low)
    k, col, flat, close, atr = k[keep], col[keep], flat[keep], close[keep], atr[keep]
    breadth = np.bincount(k, minlength=mkt.n)
    if rules.min_breadth > 1:
        enough = breadth[k] >= rules.min_breadth
        k, col, flat, close, atr = k[enough], col[enough], flat[enough], close[enough], atr[enough]
    fall = dip.reshape(-1)[flat]
    depth = fall / (atr / close)
    order = np.lexsort((fall if rules.rank_by == "fall" else depth, k))
    return Signals(k[order], col[order], fall[order], depth[order], breadth)


@dataclass
class Paths:
    """The life of each signal if it were bought, whatever the rest of the book does."""
    entry_k: np.ndarray
    entry_px: np.ndarray
    filled: np.ndarray   # there was a price to buy at
    exit_k: np.ndarray   # `n` while still open at the end of the data
    exit_px: np.ndarray
    reason: np.ndarray   # OPEN, BOUNCE, TIME or STOP


def follow(mkt: Market, k: np.ndarray, col: np.ndarray, rules) -> Paths:
    """Exit bar, price and reason for positions signalled at the close of bars `k` in stocks `col`.

    Bought at the next open (or that close). On each later bar the disaster
    stop is checked against the low first; then a close above the exit average,
    or too many days held, sells at the next open.
    """
    n, last = mkt.n, mkt.n - 1
    at_open = rules.entry == "open"
    entry_k = k + 1 if at_open else k.copy()
    first = k + 1                                   # first bar whose low and close can end the trade
    entry_px = np.full(len(k), np.nan)
    exists = entry_k <= last
    entry_px[exists] = (mkt.O if at_open else mkt.C)[entry_k[exists], col[exists]]
    with np.errstate(invalid="ignore"):
        filled = np.isfinite(entry_px) & (entry_px > 0)

    bounce = np.full(len(k), n, dtype=np.int64)
    ahead = first <= last
    bounce[ahead] = mkt.next_bounce(rules.exit_sma)[first[ahead], col[ahead]]
    timeout = entry_k + rules.max_hold_days
    decide = np.minimum(bounce, timeout)            # the close that orders the sale

    stop = np.full(len(k), -math.inf)
    stop_k = np.full(len(k), n, dtype=np.int64)
    if rules.stop_atr:
        stop = entry_px - rules.stop_atr * mkt.atr[k, col]
        until = np.minimum(decide, last)
        live, bar = np.flatnonzero(filled & (first <= until)), first
        offset = 0
        while len(live):
            at = bar[live] + offset
            hit = mkt.L[at, col[live]] <= stop[live]    # a missing low is never a touch
            stop_k[live[hit]] = at[hit]
            live = live[~hit]
            offset += 1
            live = live[bar[live] + offset <= until[live]]

    stopped = stop_k < n
    sold = ~stopped & (decide <= last - 1)
    exit_k = np.where(stopped, stop_k, np.where(sold, decide + 1, n))
    reason = np.where(stopped, STOP, np.where(sold, np.where(bounce <= timeout, BOUNCE, TIME), OPEN))
    exit_px = np.full(len(k), np.nan)
    if stopped.any():
        opened = mkt.O[stop_k[stopped], col[stopped]]
        exit_px[stopped] = np.where(np.isfinite(opened), np.minimum(opened, stop[stopped]), stop[stopped])
    if sold.any():
        opened = mkt.O[decide[sold] + 1, col[sold]]
        marked = mkt.C_ff[decide[sold], col[sold]]
        fallback = np.where(np.isfinite(marked), marked, entry_px[sold])
        exit_px[sold] = np.where(np.isfinite(opened), opened, fallback)
    return Paths(entry_k, entry_px, filled, exit_k, exit_px, reason)


# ─────────────────────────────────────────────────────────
# Walk: which signals got a slot, and how large
# ─────────────────────────────────────────────────────────

@dataclass
class Sim:
    """One simulated book. Position arrays are in the order the positions were bought."""
    k0: int
    signal: np.ndarray       # index into Signals / Paths
    qty: np.ndarray
    buy_fee: np.ndarray
    sell_fee: np.ndarray
    closed: list             # position numbers in the order they were sold
    equity: np.ndarray
    exposure: np.ndarray
    since: np.ndarray        # first close each position is counted at
    signals: Signals = field(repr=False, default=None)
    paths: Paths = field(repr=False, default=None)
    skipped: list = field(repr=False, default=None)   # (bar, phase, signal) turned away by a full book


def walk(mkt: Market, sig: Signals, paths: Paths, rules, k0: int, capital: float, growth: float,
         buy_fee, sell_fee, min_fill: float, log_skipped: bool = False) -> Sim:
    """Run the book through time.

    `growth` is the daily factor idle cash grows by; `buy_fee(value)` and
    `sell_fee(value)` price each side. A position is skipped when cash covers
    less than `min_fill` of its intended size.
    """
    n, at_open, slots = mkt.n, rules.entry == "open", rules.slots
    days, starts = np.unique(sig.k, return_index=True)
    ends = np.append(starts[1:], len(sig.k))
    signal_days = {int(d): (int(a), int(b)) for d, a, b in zip(days, starts, ends)}
    col, entry_px = sig.col.tolist(), paths.entry_px.tolist()
    filled, exit_k = paths.filled.tolist(), paths.exit_k.tolist()
    exit_px, by_stop = paths.exit_px.tolist(), (paths.reason == STOP).tolist()
    breadth, O, C_ff = sig.breadth, mkt.O, mkt.C_ff

    cash = capital
    held = {}                       # stock -> position number, oldest first
    signal, qty, bought, sold_fee, closed = [], [], [], [], []
    skipped = [] if log_skipped else None
    exit_days, queue, queued_on = set(), None, -1
    cash_at_close = []

    def divisor(k):
        # Never smaller than a normal position.
        crowded = rules.panic_breadth and breadth[k] >= rules.panic_breadth
        return min(rules.panic_slots, slots) if crowded else slots

    def value_of(prices, k):
        """Book value at one bar's prices; a missing price uses the last close before it."""
        total = 0
        for c, p in held.items():
            px = float(prices[k, c])
            if not math.isfinite(px):
                px = float(C_ff[k - 1 if prices is O else k, c])
                if not math.isfinite(px):
                    px = entry_px[signal[p]]
            total += qty[p] * px
        return total

    def buy(s, target):
        nonlocal cash
        px = entry_px[s]
        if not filled[s] or cash < min_fill * target:
            return
        shares = int(min(cash, target) / (px * 1.002))
        if shares <= 0:
            return
        value = shares * px
        fee = buy_fee(value)
        if value + fee > cash:
            return
        cash -= value + fee
        held[col[s]] = len(signal)
        signal.append(s)
        qty.append(shares)
        bought.append(fee)
        sold_fee.append(0.0)
        exit_days.add(exit_k[s])

    def sell(k, stops):
        nonlocal cash
        for c, p in list(held.items()):
            s = signal[p]
            if exit_k[s] == k and by_stop[s] is stops:
                value = qty[p] * exit_px[s]
                fee = sell_fee(value)
                cash += value - fee
                sold_fee[p] = fee
                closed.append(p)
                del held[c]

    for k in range(k0, n):
        if k > k0:
            cash *= growth
        if k in exit_days:
            sell(k, False)                              # orders placed at yesterday's close
        if queue:
            target = (cash + value_of(O, k)) / divisor(queued_on)
            for s in queue:
                if len(held) >= slots:
                    break
                buy(s, target)
            if skipped is not None:
                skipped.extend((k, 0, s) for s in queue if col[s] not in held)
            queue = None
        if k in exit_days:
            sell(k, True)                               # disaster stops, today's purchases included
        cash_at_close.append(cash)
        today = signal_days.get(k)
        if today is None or k == n - 1:
            continue
        leaving = sum(exit_k[signal[p]] == k + 1 and not by_stop[signal[p]] for p in held.values())
        free = slots - len(held) + leaving
        ranked = [s for s in range(*today) if col[s] not in held]
        if skipped is not None:
            skipped.extend((k, 1, s) for s in ranked[max(free, 0):])
        if free <= 0:
            continue
        if at_open:
            queue, queued_on = ranked[:free], k
        else:
            target = (cash + value_of(C_ff, k)) / divisor(k)
            for s in ranked[:free]:
                if len(held) - leaving < slots:
                    buy(s, target)

    signal = np.array(signal, dtype=np.int64)
    qty = np.array(qty, dtype=np.int64)
    # Bought at the close: the position counts from the next bar.
    since = paths.entry_k[signal] + (0 if at_open else 1)
    invested = _mark(mkt, k0, sig.col[signal], qty, since, paths.exit_k[signal], paths.entry_px[signal])
    equity = np.array(cash_at_close) + invested
    with np.errstate(invalid="ignore", divide="ignore"):
        exposure = np.where(equity > 0, invested / equity, 0.0)
    return Sim(k0=k0, signal=signal, qty=qty, buy_fee=np.array(bought), sell_fee=np.array(sold_fee),
               closed=closed, equity=equity, exposure=exposure, since=since, signals=sig, paths=paths,
               skipped=skipped)


def _mark(mkt, k0, col, qty, since, until, entry_px) -> np.ndarray:
    """Market value of the positions at each close from k0 on.

    bincount adds in array order, so each day sums its positions oldest first,
    the order the day-by-day engine adds them in.
    """
    span = np.maximum(until - since, 0)
    total = int(span.sum())
    if not total:
        return np.zeros(mkt.n - k0)
    row = np.repeat(np.arange(len(span)), span)
    bar = np.arange(total) - np.repeat(np.cumsum(span) - span, span) + since[row]
    px = mkt.C_ff[bar, col[row]]
    px = np.where(np.isfinite(px), px, entry_px[row])
    return np.bincount(bar - k0, weights=qty[row] * px, minlength=mkt.n - k0)


def simulate(mkt: Market, rules, k0: int, capital: float, growth: float, buy_fee, sell_fee,
             min_fill: float, log_skipped: bool = False) -> Sim:
    """Find the signals, follow each to its exit, and walk the book through them."""
    sig = find_signals(mkt, rules, k0, mkt.n - 1)   # a signal on the last bar has no fill
    return walk(mkt, sig, follow(mkt, sig.k, sig.col, rules), rules, k0, capital, growth,
                buy_fee, sell_fee, min_fill, log_skipped)


def find_blocked(mkt: Market, rules, k0: int, k1: int) -> tuple:
    """Dips that exactly one filter rejected: (bars, stocks, gates), by day and then stock.

    gate 0 is the market filter, 1 the stock's own trend, 2 the close confirmation.
    """
    dip = mkt.dip(rules.dip_lookback)
    with np.errstate(invalid="ignore"):
        flat = np.flatnonzero(dip[k0:k1] <= rules.dip_threshold) + k0 * mkt.m
    k, col = np.divmod(flat, mkt.m)
    close, atr = mkt.C.reshape(-1)[flat], mkt.atr.reshape(-1)[flat]
    with np.errstate(invalid="ignore"):
        core = np.isfinite(atr) & (atr > 0) & np.isfinite(close)
        passed = [mkt.market_ok(rules.market_sma)[k], close > mkt.sma(rules.trend_sma).reshape(-1)[flat]]
        if rules.confirm_upper_half:
            high, low = mkt.H.reshape(-1)[flat], mkt.L.reshape(-1)[flat]
            passed.append((close - low) > 0.5 * (high - low))
    failed = ~np.array(passed)
    alone = core & (failed.sum(axis=0) == 1)
    return k[alone], col[alone], failed[:, alone].argmax(axis=0)


def held_on(mkt: Market, sim: Sim) -> np.ndarray:
    """dates x symbols: True where the book held the stock when that day's signals were read."""
    held = np.zeros((mkt.n, mkt.m), dtype=bool)
    col, until = sim.signals.col[sim.signal], sim.paths.exit_k[sim.signal]
    for c, a, b in zip(col.tolist(), sim.since.tolist(), until.tolist()):
        held[a:b, c] = True
    return held
