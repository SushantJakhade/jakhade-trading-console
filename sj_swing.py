"""
SJ Algo v2 — Quality Dip Reversal
=================================
A swing strategy on daily bars, built from what survived testing on real
data (sj_research.py reproduces the daily-bar results):

  Buy  a stock whose 5-day return is at or below -8% while it is still
       above its 200-day average and NIFTY 50 is above its own 200-day
       average (a sharp dip inside a healthy trend, in a healthy market).
  Sell at the next open after the first close back above the 5-day
       average, after 10 sessions at the latest, or on a 3-ATR disaster stop.

When signals outnumber the free slots, the biggest percentage falls are bought
first. A normal position gets 1/slots of equity. On a sell-off day, when 8 or
more stocks qualify together, each new position gets 1/6 instead: those days
carry most of the edge (RESEARCH_SNAPSHOT has the studies behind each rule).

Backtest Oct 2017 - Dec 2026 on 119 NIFTY 50 and midcap stocks, Rs 1 lakh,
full delivery costs: ~85 trades a year, 67% winners, +0.74% per trade
(t = 4.2), CAGR 8.3% with a 7.0% max drawdown while invested only ~10% of
the time. Counting a 6% liquid-fund yield on idle cash: CAGR 14.7%,
Sharpe 1.7, every calendar year positive. NIFTY 50 (price index) did 10.4%
with a 38% drawdown. The same filters with random entry days lose 0.4% per
trade, so the edge comes from the dip, not market drift.

The rules were chosen on data from October 2016. Before that, on 2008-2017
data they had never seen, they made +0.65% per trade (t = 3.4), and they were
also profitable on US large caps in all three periods tried since 1998. The
universe is today's index members (survivorship bias), so treat every level
of return as an upper bound. Paper-trading research only.

The simulation itself is sj_engine.py; this module holds the rules, the
prices, the research record, the live scan and the paper book.

SJ v1 (sj_algo.py, intraday) lost money after costs on real 15m/5m data
and is kept only for reference.
"""

import json
import math
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from functools import partial

import numpy as np
import pandas as pd

import config as cfg
import market_calendar
import sj_engine
from costs import delivery_fees, delivery_side_charges
from paths import data_path
from risk_analytics import profit_factor

_IST = timezone(timedelta(hours=5, minutes=30))
CACHE_DIR = data_path(".cache", "sj_swing")
BOOK_FILE = data_path("sj_swing_state.json")
INDEX = "^NSEI"
TRADING_DAYS = 248
# Minutes after midnight IST when the day's bar counts as final. NSE closes at
# 15:30; Yahoo's daily bar settles to the official close a little later.
SETTLED_MIN = 16 * 60
# A position is opened only when cash covers at least this share of its
# intended size: leftovers are too small to carry the fixed depository charge.
MIN_FILL = 0.5
EXIT_REASONS = {"BOUNCE": "it bounced above its short average", "TIME": "the holding period is over", "STOP": "the stop was hit"}


# Findings of the study that produced v2 (reproduce with sj_research.py).
RESEARCH_SNAPSHOT = {
    "date": "2026-10-06",
    "v1_intraday": {
        "data": "real 15m bars, 50 NIFTY stocks, 57 sessions; next-bar fills, intrabar stops, intraday costs",
        "trades": 347, "win_rate_pct": 35.7, "avg_net_r": -0.24, "avg_gross_r": 0.07, "cost_r": 0.30, "t_stat": -3.8,
        "verdict": "Loses after costs; 98% of trades came from breakout mode and the reversal mode never fired.",
    },
    "intraday_families": {
        "tested": "in-play momentum (64 variants) and oversold intraday reversal (16) on 3 years of hourly bars, 119 stocks",
        "best": "+9 bp/trade before 2026, negative in 2026; every momentum variant lost 15-24 bp/trade",
        "verdict": "Intraday moves in liquid Indian stocks are too small for retail costs (~19 bp round trip).",
    },
    "swing_plateau": {
        "configs": 576, "profitable_share_pct": 88.9, "t_above_3_share_pct": 64.6,
        "verdict": "A broad plateau at flat 0.15%/side costs: dip size -5% to -10%, 3-5 day lookback, both 200-day filters. "
                   "With full delivery costs on a small book only dips of -7% or deeper stay profitable.",
    },
    "walk_forward": {
        "years": "2019-2026", "trades": 2588, "avg_trade_pct": 0.647, "win_rate_pct": 63.8, "t_stat": 9.13,
        "verdict": "Signal-level test with flat 0.15%/side costs: parameters chosen only on earlier years kept their edge out of sample.",
    },
    "cost_aware_threshold": {
        "costs": "Full delivery costs on a ₹1 lakh book are ~0.55% per round trip at 15 slots; the ₹15.93 depository charge alone is ~0.24%.",
        "per_threshold": {"-7%": {"avg_trade_pct": 0.51, "sharpe": 0.68, "max_dd_pct": 10.0, "trades": 1330},
                          "-8%": {"avg_trade_pct": 0.94, "sharpe": 0.98, "max_dd_pct": 6.5, "trades": 943},
                          "-10%": {"avg_trade_pct": 1.61, "sharpe": 1.02, "max_dd_pct": 4.8, "trades": 425}},
        "walk_forward_pick": "Choosing the threshold each year from earlier years only picked -12% almost every year: out-of-sample Sharpe 1.43 vs 0.83 for a fixed -7%.",
        "verdict": "Deeper dips pay for fixed costs better. -8% beats -7% on return, Sharpe, drawdown and survives doubled costs; it keeps ~100 trades a year.",
    },
    "universe_split": {"basis": "portfolio backtest of the default rules on each half, ₹1 lakh, full costs",
                       "large_caps_avg_pct": 1.151, "large_caps_t": 4.40, "large_caps_trades": 268,
                       "midcaps_avg_pct": 1.202, "midcaps_t": 6.68, "midcaps_trades": 751},
    "sizing_study": {
        "date": "2026-11-13", "configs": 85, "split": "tuned on 2017-2022, checked on 2023-2026",
        "by_breadth": "Dips bought when 9+ stocks qualified on the same day made +2.1% to +3.0% each after costs "
                      "(t 7 to 9, both periods). Dips with 1-4 stocks qualifying made about nothing in 2017-2022 "
                      "and +0.8% in 2023-2026.",
        "equal_slots": {"cagr_pct": 6.13, "sharpe": 0.97, "max_dd_pct": 6.59, "oos_cagr_pct": 7.12, "oos_sharpe": 1.51},
        "sell_off_sizing": {"cagr_pct": 7.81, "sharpe": 1.07, "max_dd_pct": 6.79, "oos_cagr_pct": 8.81, "oos_sharpe": 1.48},
        "rejected": "Trading only sell-off days (higher per-trade edge, lower return out of sample), fewer equal slots "
                    "(return and drawdown rise together), longer exits, no market filter (sell-off days below the "
                    "200-day average lost up to 10% a trade).",
        "verdict": "1/6 positions when 8+ stocks qualify together: more return in both periods for about the same "
                   "drawdown. Out of sample the Sharpe ratio is unchanged, so this is better use of capital, not a new edge.",
    },
    "replication": {
        "date": "2026-12-24",
        "unseen_years": {"years": "2008-2017", "stocks": 104, "trades": 765, "win_rate_pct": 63.7, "avg_trade_pct": 0.651,
                         "t_stat": 3.37, "cagr_pct": 6.33, "sharpe": 0.81, "max_dd_pct": 11.88, "random_entry_pct": -0.205},
        "us_large_caps": [
            {"years": "1998-2007", "trades": 737, "avg_trade_pct": 1.332, "t_stat": 5.68, "random_entry_pct": -0.324},
            {"years": "2007-2017", "trades": 378, "avg_trade_pct": 0.512, "t_stat": 2.21, "random_entry_pct": -0.350},
            {"years": "2017-2026", "trades": 655, "avg_trade_pct": 0.430, "t_stat": 2.29, "random_entry_pct": -0.418}],
        "by_breadth": "2008-2017, before costs: +0.4% a trade with 1-2 stocks qualifying together, +1.1% with 3-7, "
                      "+2.1% with 8-15 and +3.3% with 16 or more: the sell-off effect was there before anyone looked for it.",
        "verdict": "The November 2026 rules, unchanged, on nine earlier years that played no part in choosing them: the same "
                   "average trade as in the design years. They also made money on US large caps in all three periods tried.",
    },
    "ranking_study": {
        "date": "2026-12-24", "configs": 56,
        "finding": "On sell-off days the 5-day percentage fall predicted the rebound in three separate samples (India "
                   "2008-2017, India 2017-2026, US 1998-2026: t -3.6, -4.1, -3.2). The same fall measured in ATR units, "
                   "the old ranking, predicted nothing in any of them (t -0.2, -0.4, -0.3).",
        "atr_rank": {"cagr_pct": 7.14, "sharpe": 0.94, "max_dd_pct": 11.9},
        "fall_rank": {"cagr_pct": 8.23, "sharpe": 0.99, "max_dd_pct": 13.0},
        "by_window": "CAGR by ATR rank and by percentage fall: 2008-12 9.0% and 10.3%, 2013-17 3.8% and 4.2%, "
                     "2017-22 6.7% and 7.8%, 2023-26 9.5% and 10.4%.",
        "against_chance": "Over 18 years it beat every one of 1,000 random rankings; the ATR ranking beat 63% of them.",
        "verdict": "Buy the biggest percentage falls first. About one more point of return a year, in every window, for a "
                   "slightly deeper drawdown.",
    },
    "sell_offs_only": {
        "date": "2026-12-24", "years": "2008-2026",
        "every_dip": {"cagr_pct": 8.23, "sharpe": 0.99, "max_dd_pct": 13.0, "trades_per_year": 85, "cagr_double_costs_pct": 4.45},
        "sell_offs": {"cagr_pct": 8.5, "sharpe": 1.06, "max_dd_pct": 9.4, "trades_per_year": 20, "cagr_double_costs_pct": 7.08},
        "verdict": "Buying only when 8 or more stocks qualify together made the same return with a quarter of the trades, a "
                   "smaller drawdown and far less to lose if costs are worse than modelled. It won in two of four windows, so "
                   "it is sturdier rather than stronger. Available as a setting; every dip is still the default.",
    },
    "idle_cash_study": {
        "date": "2026-12-24", "configs": 9,
        "liquid_fund": {"cagr_pct": 13.46, "sharpe": 1.78, "max_dd_pct": 6.2},
        "best_trend_core": {"holds": "NIFTY 50, Next 50 and gold ETFs, each above its 200-day average",
                            "cagr_pct": 14.34, "sharpe": 1.28, "max_dd_pct": 14.3},
        "index_always": {"cagr_pct": 15.91, "sharpe": 1.06, "max_dd_pct": 33.6},
        "verdict": "SJ holds cash about 90% of the time. Parking it in index or gold ETFs, with or without a trend filter, "
                   "added little return for two to five times the drawdown. A plain liquid fund is the better home for it.",
    },
    "caveats": [
        "The universe is today's index members, so delisted losers are missing (survivorship bias).",
        "Daily bars hide intraday paths; stops assume fills at the stop price or the open.",
        "Small accounts pay proportionally more in fixed depository charges.",
    ],
}


@dataclass(frozen=True)
class SwingParams:
    dip_lookback: int = cfg.SJ_SWING_DIP_LOOKBACK
    dip_threshold: float = cfg.SJ_SWING_DIP_THRESHOLD
    trend_sma: int = cfg.SJ_SWING_TREND_SMA
    market_sma: int = cfg.SJ_SWING_MARKET_SMA
    exit_sma: int = cfg.SJ_SWING_EXIT_SMA
    max_hold_days: int = cfg.SJ_SWING_MAX_HOLD_DAYS
    stop_atr: float = cfg.SJ_SWING_STOP_ATR
    slots: int = cfg.SJ_SWING_SLOTS
    entry: str = cfg.SJ_SWING_ENTRY
    confirm_upper_half: bool = cfg.SJ_SWING_CONFIRM_UPPER_HALF
    rank_by: str = cfg.SJ_SWING_RANK_BY
    min_breadth: int = cfg.SJ_SWING_MIN_BREADTH
    panic_breadth: int = cfg.SJ_SWING_PANIC_BREADTH
    panic_slots: int = cfg.SJ_SWING_PANIC_SLOTS

    def validate(self):
        if not (1 <= self.dip_lookback <= 30):
            raise ValueError("dip_lookback must be 1-30")
        if not (-0.5 <= self.dip_threshold < 0):
            raise ValueError("dip_threshold must be between -0.5 and 0")
        if not (1 <= self.slots <= 50):
            raise ValueError("slots must be 1-50")
        if not (1 <= self.max_hold_days <= 60):
            raise ValueError("max_hold_days must be 1-60")
        if not (2 <= self.exit_sma <= 60):
            raise ValueError("exit_sma must be 2-60")
        if not (5 <= self.trend_sma <= 400 and 5 <= self.market_sma <= 400):
            raise ValueError("trend_sma and market_sma must be 5-400")
        if self.entry not in ("open", "close"):
            raise ValueError("entry must be 'open' or 'close'")
        if self.rank_by not in ("fall", "atr"):
            raise ValueError("rank_by must be 'fall' or 'atr'")
        if self.stop_atr < 0:
            raise ValueError("stop_atr must be >= 0")
        if not (1 <= self.min_breadth <= 100):
            raise ValueError("min_breadth must be 1-100")
        if not (0 <= self.panic_breadth <= 100):
            raise ValueError("panic_breadth must be 0-100")
        if not (1 <= self.panic_slots <= 50):
            raise ValueError("panic_slots must be 1-50")
        return self


def yahoo_ticker(symbol: str) -> str:
    return symbol if symbol.startswith("^") else symbol + ".NS"


def now_ist() -> datetime:
    return datetime.now(_IST)


# ─────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────

# Two clocks: the last few sessions are topped up often, the full ten years only
# weekly. Yahoo rescales a stock's whole past on every dividend and split, so a
# top-up also rescales the older bars (see _splice); the weekly download is the
# backstop for revisions a top-up cannot see.
FULL_REFRESH_SEC = 7 * 24 * 3600
TOP_UP_SEC = 24 * 3600
# Yahoo sometimes sends a settled day without prices for part of the list, even a
# day it had sent complete before (24 Dec 2026: 30 of 119 stocks). While more
# than this share is missing, the bars are fetched again this soon.
MISSING_SHARE = 0.05
MISSING_RETRY_SEC = 15 * 60
# Past this many days without a new bar, pages wait for fresh prices instead of
# showing old ones while a refresh runs.
MAX_DAYS_BEHIND = 5


class History(dict):
    """Daily bars by symbol, and when they were last brought up to date (a timestamp)."""
    saved_at = None

    def __init__(self, data=(), saved_at: float = None):
        super().__init__(data)
        self.saved_at = saved_at


_hist_lock = threading.Lock()    # guards _hist_mem; never held during a download
_fetch_lock = threading.Lock()   # one download at a time
_hist_mem = {"data": None, "fetched_at": 0.0, "recent_at": 0.0, "asked": ()}
_recent_refresh = {"running": False, "attempt_at": 0.0}
_PRICES = ["Open", "High", "Low", "Close"]


def _download(symbols: list, period: str) -> dict:
    import yfinance as yf
    from market_data import clean_history
    tickers = [yahoo_ticker(s) for s in symbols]
    raw = yf.download(tickers, period=period, interval="1d", group_by="ticker",
                      auto_adjust=True, threads=True, progress=False)
    out = {}
    for sym, tk in zip(symbols, tickers):
        try:
            frame = raw[tk] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        frame = clean_history(frame[[*_PRICES, "Volume"]].copy())
        if frame is None or frame.empty:
            continue
        frame.index = pd.to_datetime(frame.index.strftime("%Y-%m-%d"))
        out[sym] = frame[~frame.index.duplicated(keep="last")]
    return out


def _splice(base: pd.DataFrame, recent: pd.DataFrame, final_through: pd.Timestamp) -> tuple:
    """(`base` continued by `recent`, True when the join could be checked).

    After an ex-dividend date or a split Yahoo serves every earlier price
    multiplied by one factor. If the oldest day both frames hold shows such a
    factor (all four prices moved by the same ratio), the older bars get it
    too; otherwise the join would look like a price drop, which is what this
    strategy buys. `final_through` is the last day whose bar was complete when
    `base` was saved: a bar saved mid-session differs for ordinary reasons.

    A settled session `base` has and `recent` lacks is kept: Yahoo left it out.
    """
    older = base[base.index < recent.index[0]]
    settled = base.index[base.index <= final_through]
    shared = settled.intersection(recent.index)
    left_out = [d for d in settled[settled > recent.index[0]].difference(recent.index)
                if market_calendar.is_trading_day("NSE", d.date(), cfg.NSE_EXTRA_HOLIDAYS)]
    if left_out and len(shared):
        older = pd.concat([older, base.loc[left_out]])
    if not len(older) or not len(shared):
        return pd.concat([older, recent]), not len(older)
    was = base.loc[shared[0], _PRICES].to_numpy(dtype=float)
    now = recent.loc[shared[0], _PRICES].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = now / was
    factor = float(ratios[3])
    if np.isfinite(ratios).all() and factor > 0 and abs(factor - 1) > 1e-4 \
            and np.abs(ratios / factor - 1).max() < 1e-3:
        older = older.copy()
        older[_PRICES] = older[_PRICES] * factor
    joined = pd.concat([older, recent])
    return (joined.sort_index() if left_out else joined), True


def _final_through(then) -> pd.Timestamp:
    """The last calendar day whose daily bar was complete at `then` (a datetime or a timestamp)."""
    if not isinstance(then, datetime):
        then = datetime.fromtimestamp(then, _IST)
    day = pd.Timestamp(then.strftime("%Y-%m-%d"))
    return day if then.hour * 60 + then.minute >= SETTLED_MIN else day - pd.Timedelta(days=1)


def _session_ended_since(saved_at: float) -> bool:
    """True when a trading day has settled after the prices were saved.

    Its bar is then missing or, worse, half finished: a file saved at 14:00
    holds that day's price at 14:00, which must not pass for its close.
    """
    saved, now = _final_through(saved_at), _final_through(now_ist())
    return any(market_calendar.is_trading_day("NSE", d.date(), cfg.NSE_EXTRA_HOLIDAYS)
               for d in pd.date_range(saved + pd.Timedelta(days=1), now))


def _last_session(then) -> pd.Timestamp:
    """The last NSE session whose daily bar was complete at `then`."""
    day = _final_through(then)
    while not market_calendar.is_trading_day("NSE", day.date(), cfg.NSE_EXTRA_HOLIDAYS):
        day -= pd.Timedelta(days=1)
    return day


def missing_closes(history: dict, then=None) -> list:
    """Symbols that traded lately but have no bar for the last settled session."""
    day = _last_session(then or getattr(history, "saved_at", None) or now_ist())
    lately = day - pd.Timedelta(days=10)
    out = []
    for sym, frame in history.items():
        k = int(frame.index.searchsorted(day, side="right")) - 1      # the last bar up to that day
        if k >= 0 and lately <= frame.index[k] < day:
            out.append(sym)
    return out


def _has_gaps(history: dict, then) -> bool:
    return len(missing_closes(history, then)) > MISSING_SHARE * len(history)


def close_on_hold(history: dict, now) -> pd.Timestamp | None:
    """The last settled session while many stocks still lack its bar, else None.

    Deciding on a half-delivered close would skip the missing stocks for good,
    so the paper book waits for them, at the latest until 08:30 before the next open.
    """
    if not _has_gaps(history, now):
        return None
    day = _last_session(now)
    following = day + pd.Timedelta(days=1)
    while not market_calendar.is_trading_day("NSE", following.date(), cfg.NSE_EXTRA_HOLIDAYS):
        following += pd.Timedelta(days=1)
    return day if pd.Timestamp(now.strftime("%Y-%m-%d %H:%M")) < following + pd.Timedelta(hours=8.5) else None


def _days_behind(data: dict) -> int:
    index = data.get(INDEX)
    if index is None or not len(index):
        return 10_000
    return (now_ist().date() - index.index[-1].date()).days


def _recent_period(data: dict) -> str:
    """Download window that reaches back to the last cached bar.

    Five days is enough when the history is current. A cache file restored
    from a backup or copied between machines ends weeks ago; merging only
    five days onto it would leave a hole in the middle and distort every dip
    and average across it.
    """
    gap = _days_behind(data)
    if gap >= 10_000:
        return "1mo"
    return "5d" if gap <= 5 else "1mo" if gap <= 25 else "3mo" if gap <= 80 else "1y"


def _history_path(years) -> str:
    return os.path.join(CACHE_DIR, f"daily_{years}y.npz")


def _write_history_cache(path: str, data: dict, fetched_at: float = None, recent_at: float = None, asked=()) -> None:
    """Daily bars for every symbol in one file of plain arrays (never pickled, so
    a tampered cache cannot run code). Reads in ~15 ms, where parsing CSV took 200."""
    now = time.time()
    columns = list(next(iter(data.values())).columns)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.savez(f, symbols=np.array(list(data)), lengths=np.array([len(frame) for frame in data.values()]),
                 columns=np.array(columns), dates=np.concatenate([frame.index.to_numpy() for frame in data.values()]),
                 values=np.concatenate([frame[columns].to_numpy(dtype=float) for frame in data.values()]),
                 asked=np.array(sorted(asked or data)),
                 saved=np.array([now if fetched_at is None else fetched_at, now if recent_at is None else recent_at]))
    os.replace(tmp, path)


def _read_history_cache(path: str) -> dict:
    return _read_history_file(path)[0]


def _read_history_file(path: str) -> tuple:
    """(history, time of the last full download, time of the last top-up, symbols asked for)."""
    with np.load(path, allow_pickle=False) as f:
        ends = np.cumsum(f["lengths"])
        columns, dates, values = f["columns"].tolist(), f["dates"], f["values"]
        data = {sym: pd.DataFrame(values[end - n:end].copy(), columns=columns,
                                  index=pd.DatetimeIndex(dates[end - n:end].copy()))
                for sym, n, end in zip(f["symbols"].tolist(), f["lengths"].tolist(), ends.tolist())}
        fetched_at, recent_at = f["saved"].tolist()
        asked = tuple(f["asked"].tolist())
    return data, fetched_at, recent_at, asked


def _adopt_file(path: str, want: list) -> None:
    """Load the cache file when it is newer than memory: another worker may have refreshed it. Lock held."""
    try:
        stamp = os.path.getmtime(path)
        if stamp <= _hist_mem.get("stamp", 0.0):
            return
        data, fetched_at, recent_at, asked = _read_history_file(path)
        if set(want) <= {*data, *asked} and recent_at > _hist_mem["recent_at"]:
            _hist_mem.update(data=data, fetched_at=fetched_at, recent_at=recent_at, asked=asked,
                             gaps=_has_gaps(data, recent_at))
        _hist_mem["stamp"] = stamp
    except Exception:
        pass  # missing or unreadable: download instead


def _store(path: str, data: dict, fetched_at: float, recent_at: float, asked) -> None:
    """Swap in new history and share it with the other workers through the cache file."""
    with _hist_lock:
        _hist_mem.update(data=data, fetched_at=fetched_at, recent_at=recent_at, asked=tuple(asked),
                         gaps=_has_gaps(data, recent_at))
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        _write_history_cache(path, data, fetched_at, recent_at, asked)
        with _hist_lock:
            _hist_mem["stamp"] = os.path.getmtime(path)
        old_format = path.removesuffix(".npz") + ".csv.gz"
        if os.path.exists(old_format):
            os.unlink(old_format)
    except OSError:
        pass  # a read-only or full disk only costs the next start a download


def _refresh_all(path: str, want: list, years) -> History:
    """The full history. Symbols Yahoo did not return keep the bars already held.

    What was asked for is remembered with the data: a renamed or delisted
    ticker never comes back, and must not make every request download again.
    """
    now = time.time()
    data = _download(want, f"{years}y")
    held, held_through = _hist_mem["data"] or {}, _final_through(_hist_mem["recent_at"])
    if INDEX not in data or len(data) < 2 or (held and len(data) < len(want) / 2):
        raise RuntimeError("Could not download daily history")
    for s in held.keys() & data.keys():          # recent sessions Yahoo left out this time
        recent = held[s][held[s].index > data[s].index[-1] - pd.Timedelta(days=14)]
        if len(recent):
            data[s], _ = _splice(recent, data[s], held_through)
    data = {**{s: held[s] for s in want if s in held}, **data}
    _store(path, data, now, now, want)
    return History(data, now)


def _top_up(path: str, want: list) -> History:
    """Fresh bars for the last few sessions, joined onto the history in memory."""
    with _hist_lock:
        base, fetched_at, saved_at = _hist_mem["data"], _hist_mem["fetched_at"], _hist_mem["recent_at"]
        asked = _hist_mem.get("asked", ())
    now = time.time()
    recent = _download(want, _recent_period(base))
    data, final_through = dict(base), _final_through(saved_at)
    for sym, frame in recent.items():
        if sym not in base:
            data[sym] = frame
            continue
        data[sym], checked = _splice(base[sym], frame, final_through)
        if not checked:
            fetched_at = 0.0    # no common day to compare: let the full download settle it
    _store(path, data, fetched_at, now, {*asked, *want})
    return History(data, now)


def _in_background(job) -> None:
    """Run one refresh on a thread; a failed one is retried no sooner than a minute later."""
    with _hist_lock:
        if _recent_refresh["running"] or time.time() - _recent_refresh["attempt_at"] < 60:
            return
        _recent_refresh.update(running=True, attempt_at=time.time())

    def work():
        try:
            with _fetch_lock:
                job()
        except Exception:
            pass  # the history already in memory keeps serving
        finally:
            _recent_refresh["running"] = False

    threading.Thread(target=work, daemon=True, name="sj-history").start()


def load_history(symbols=None, years=None, max_age_sec=FULL_REFRESH_SEC, recent_max_age_sec=None,
                 force=False, background_recent=False) -> dict:
    """Daily OHLCV for the universe plus NIFTY 50, cached in memory and on disk.

    The last few sessions are topped up when a trading day has settled since
    they were saved, or once they are older than `recent_max_age_sec` (a day
    by default; the paper book asks for less while the market is open), or
    after 15 minutes while many stocks lack the last session.
    Everything downloads again after `max_age_sec`, on a thread. With
    `background_recent` the top-up runs on a thread too and this call returns
    what is in memory: pages use it, the paper book does not.
    """
    want = sorted(set(symbols or cfg.SJ_SWING_UNIVERSE) | {INDEX})
    years = years or cfg.SJ_SWING_HISTORY_YEARS
    path = _history_path(years)
    recent_age = TOP_UP_SEC if recent_max_age_sec is None else recent_max_age_sec

    def look():
        """(history or None, needs a top-up, needs a full download)"""
        with _hist_lock:
            _adopt_file(path, want)
            data, fetched_at, saved_at = _hist_mem["data"], _hist_mem["fetched_at"], _hist_mem["recent_at"]
            known = {*(data or ()), *_hist_mem.get("asked", ())}
            retry = MISSING_RETRY_SEC if _hist_mem.get("gaps") else float("inf")
        if force or not data or not set(want) <= known:
            return None, False, False
        now = time.time()
        return (History(data, saved_at), now - saved_at > min(recent_age, retry) or _session_ended_since(saved_at),
                now - fetched_at > max_age_sec)

    data, due, old = look()
    if data is None:
        with _fetch_lock:
            data, due, old = look()             # another thread may have fetched it while this one waited
            if data is None:
                return _pick(_refresh_all(path, want, years), want)
    if due:
        if background_recent and _days_behind(data) <= MAX_DAYS_BEHIND:
            _in_background(lambda: _top_up(path, want))
        else:
            try:
                with _fetch_lock:
                    data, due, old = look()
                    if due:
                        data = _top_up(path, want)
            except Exception:
                if not background_recent:
                    raise                       # the paper book must not act on old bars
    if old:
        _in_background(lambda: _refresh_all(path, want, years))
    return _pick(data, want)


def _pick(data: History, want: list) -> History:
    return History(((s, data[s]) for s in want if s in data), data.saved_at)


def cached_history():
    """The in-memory history if it is loaded, without downloading anything."""
    data = _hist_mem["data"]
    return dict(data) if data else None


def bar_is_final(day: pd.Timestamp, now=None) -> bool:
    """True once the daily bar for `day` can no longer change."""
    now = now or now_ist()
    today = pd.Timestamp(now.strftime("%Y-%m-%d"))
    return day < today or now.hour * 60 + now.minute >= SETTLED_MIN


def completed_only(history: dict, now=None) -> dict:
    """Drop bars that were not final yet (backtests and signals use final bars).

    That is today's until the session settles, and any bar that was still
    forming when a loaded History was last brought up to date.
    """
    through = _final_through(now or now_ist())
    saved_at = getattr(history, "saved_at", None)
    if saved_at is not None:
        through = min(through, _final_through(saved_at))
    if all(not len(df) or df.index[-1] <= through for df in history.values()):
        return history
    return History(((s, df[df.index <= through]) for s, df in history.items()), saved_at)


def market(history) -> sj_engine.Market:
    """The shared indicator tables for this history; rebuilt only when a price changes."""
    return sj_engine.market_for(history, INDEX)


@dataclass
class Panel:
    """The tables one rule set reads, dates x symbols. Shared and read-only."""
    dates: pd.DatetimeIndex
    symbols: list
    O: np.ndarray  # noqa: E741
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    sma_trend: np.ndarray
    sma_exit: np.ndarray
    dip: np.ndarray
    atr: np.ndarray
    market_ok: np.ndarray
    index_close: np.ndarray
    market: sj_engine.Market = field(repr=False)


def build_panel(history: dict, params: SwingParams) -> Panel:
    """Every symbol on the NIFTY 50 trading calendar, with the indicators `params` asks for."""
    m = market(history)
    return Panel(dates=m.dates, symbols=m.symbols, O=m.O, H=m.H, L=m.L, C=m.C,
                 sma_trend=m.sma(params.trend_sma), sma_exit=m.sma(params.exit_sma),
                 dip=m.dip(params.dip_lookback), atr=m.atr, market_ok=m.market_ok(params.market_sma),
                 index_close=m.index_close, market=m)


# One day's signals, for the live scan and the paper book. The entry rule itself
# is sj_engine.find_signals, the same one the backtest uses.

def breadth(panel: Panel, k: int, params: SwingParams) -> int:
    """How many stocks pass every entry rule at bar k, held or not."""
    return int(sj_engine.find_signals(panel.market, params, k, k + 1).breadth[k])


def size_slots(panel: Panel, k: int, params: SwingParams) -> int:
    """Position size divisor for signals at bar k: equity / this per position."""
    if params.panic_breadth and breadth(panel, k, params) >= params.panic_breadth:
        return min(params.panic_slots, params.slots)   # never smaller than a normal position
    return params.slots


def candidates(panel: Panel, k: int, params: SwingParams, exclude=()) -> list:
    """Signals at bar k in buying order: [(col, dip, depth in ATRs)]."""
    sig = sj_engine.find_signals(panel.market, params, k, k + 1)
    return [(j, dip, depth) for j, dip, depth in zip(sig.col.tolist(), sig.dip.tolist(), sig.depth.tolist())
            if panel.symbols[j] not in exclude]


# ─────────────────────────────────────────────────────────
# Backtest
# ─────────────────────────────────────────────────────────

# Gates a dip setup must pass, in rule order. A candidate counts against a
# gate only when that gate alone stopped it, so removing the gate would have
# produced exactly that trade.
GATES = {
    "market_regime": "NIFTY 50 below its long average",
    "trend_filter": "stock below its own long average",
    "close_confirmation": "close in the lower half of the day's range",
    "slots_full": "book already full: no free slot or cash",
}


_FILTER_GATES = ("market_regime", "trend_filter", "close_confirmation")   # sj_engine.find_blocked's gate numbers


def _collect_ghosts(mkt, sim, params, capital, cost_multiplier, k0, sink):
    """Follow every setup a single gate turned away to its exit, as if it had been bought.

    A dip that stays blocked for a week is one missed trade, not five, so a
    new ghost for the same stock and gate starts only after the last one exits.
    Each ghost is sized at the strategy's per-slot notional with full charges.
    """
    bars, cols, gates = sj_engine.find_blocked(mkt, params, k0, mkt.n - 1)
    free = ~sj_engine.held_on(mkt, sim)[bars, cols]
    bars, cols, gates = bars[free], cols[free], gates[free]
    # In the order the day-by-day engine meets them: yesterday's orders that got
    # no slot or cash, today's setups beyond the free slots, then filtered dips.
    calls = [(day, phase, n, int(sim.signals.k[sig]), int(sim.signals.col[sig]), "slots_full", sim.paths, sig)
             for n, (day, phase, sig) in enumerate(sim.skipped)]
    blocked = sj_engine.follow(mkt, bars, cols, params)
    calls += [(day, 2, n, day, col, _FILTER_GATES[gate], blocked, n)
              for n, (day, col, gate) in enumerate(zip(bars.tolist(), cols.tolist(), gates.tolist()))]
    calls.sort(key=lambda c: c[:3])

    notional = capital / params.slots
    buy_fee, sell_fee = delivery_fees()
    busy_until = {}
    for _, _, _, k, col, gate, paths, at in calls:
        if k <= busy_until.get((col, gate), -1):
            continue
        reason = int(paths.reason[at])
        if not paths.filled[at] or reason == sj_engine.OPEN:
            continue
        exit_k, entry_k = int(paths.exit_k[at]), int(paths.entry_k[at])
        busy_until[(col, gate)] = exit_k
        px, x = float(paths.entry_px[at]), float(paths.exit_px[at])
        qty = int(notional / (px * 1.002))
        if qty <= 0:
            continue
        pnl = (x - px) * qty - (buy_fee(qty * px) + sell_fee(qty * x)) * cost_multiplier
        sink.append({
            "gate": gate, "symbol": mkt.symbols[col],
            "signal_date": mkt.date_strings[k],
            "entry_time": mkt.date_strings[entry_k], "exit_time": mkt.date_strings[exit_k],
            "entry": round(px, 4), "exit": round(x, 4), "quantity": qty,
            "reason": sj_engine.REASONS[reason], "hold_days": exit_k - entry_k,
            "pnl": round(pnl, 2), "return_pct": round(pnl / (px * qty) * 100, 3),
        })


def _simulate(mkt, params, capital, start, cash_yield, cost_multiplier, log_skipped=False):
    warm = max(params.trend_sma, params.market_sma) + 1
    k0 = warm if start is None else max(warm, int(mkt.dates.searchsorted(pd.Timestamp(start))))
    if k0 >= mkt.n - 1:
        raise ValueError("Not enough history for the backtest window")
    return sj_engine.simulate(mkt, params, k0, capital, 1 + cash_yield / TRADING_DAYS,
                              *delivery_fees(cost_multiplier), MIN_FILL, log_skipped)


def measure(history, params: SwingParams = None, capital: float = None, start: str = None,
            cash_yield: float = 0.0, cost_multiplier: float = 1.0) -> dict:
    """The backtest's headline numbers without its trade list and curves, for running many variants.

    `history` may be a `market(...)`, which saves checking the prices each time.
    """
    params = (params or SwingParams()).validate()
    capital = float(capital or cfg.SJ_SWING_CAPITAL)
    mkt = market(history)
    sim = _simulate(mkt, params, capital, start, cash_yield, cost_multiplier)
    return {**_headline(mkt, sim, _closed_trades(sim), capital), "equity": sim.equity, "k0": sim.k0}


def backtest(history, params: SwingParams = None, capital: float = None,
             start: str = None, cash_yield: float = 0.0, cost_multiplier: float = 1.0,
             ghosts: list = None) -> dict:
    """Simulate the strategy: decide at the close, fill at the next open.

    `cash_yield` credits idle cash at an annual rate (a liquid fund);
    `cost_multiplier` scales every charge for cost stress tests. Pass a list
    as `ghosts` to collect every candidate a single gate blocked, followed to
    its exit by the same rules; the backtest is unchanged.
    """
    params = (params or SwingParams()).validate()
    capital = float(capital or cfg.SJ_SWING_CAPITAL)
    mkt = market(history)
    sim = _simulate(mkt, params, capital, start, cash_yield, cost_multiplier, ghosts is not None)
    if ghosts is not None:
        _collect_ghosts(mkt, sim, params, capital, cost_multiplier, sim.k0, ghosts)
    trades = _closed_trades(sim)
    k0, dates, years = sim.k0, mkt.date_strings, mkt.years[sim.k0:]
    headline = _headline(mkt, sim, trades, capital)
    by_year = {}
    for day, ret in zip(trades["exit_k"].tolist(), trades["return_pct"].tolist()):
        by_year.setdefault(dates[day][:4], []).append(ret)
    index_close = mkt.index_close[k0:]
    priced = ~np.isnan(index_close)
    bench = _equity_stats(index_close[priced]) if priced.sum() > 2 else {}
    filled = pd.Series(index_close).ffill().bfill().to_numpy()
    return {
        "strategy": "SJ_SWING",
        "params": asdict(params),
        "cash_yield_pct": round(cash_yield * 100, 2),
        "start": dates[k0],
        "end": dates[-1],
        "initial_capital": capital,
        **headline,
        "exit_reasons": {r: int((trades["reason"] == sj_engine.REASONS.index(r)).sum())
                         for r in ("BOUNCE", "TIME", "STOP")},
        "yearly_returns_pct": _yearly(years, sim.equity),
        "yearly_trade_avg_pct": {y: round(float(np.mean(v)), 3) for y, v in sorted(by_year.items())},
        "benchmark": {"name": "NIFTY 50 buy & hold (price index, excludes ~1.3%/yr dividends)", **bench,
                      "yearly_returns_pct": _yearly(years[priced], index_close[priced]) if bench else {}},
        "equity_dates": dates[k0:],
        "equity_curve": [round(v, 2) for v in sim.equity.tolist()],
        "benchmark_curve": [round(v, 2) for v in (filled / filled[0] * capital).tolist()],
        "trade_history": _trade_rows(mkt, sim, trades),
        "open_positions": _open_rows(mkt, sim),
        "cost_multiplier": cost_multiplier,
    }


def _closed_trades(sim) -> dict:
    """Columns of the finished trades, in the order they were sold."""
    at = np.array(sim.closed, dtype=np.int64)
    s, qty = sim.signal[at], sim.qty[at]
    entry, exit_ = sim.paths.entry_px[s], sim.paths.exit_px[s]
    pnl = (exit_ - entry) * qty - sim.buy_fee[at] - sim.sell_fee[at]
    return {"signal": s, "qty": qty, "entry": entry, "exit": exit_,
            "entry_k": sim.paths.entry_k[s], "exit_k": sim.paths.exit_k[s], "reason": sim.paths.reason[s],
            "pnl": np.round(pnl, 2), "return_pct": np.round(pnl / (entry * qty) * 100, 3),
            "charges": np.round(sim.buy_fee[at] + sim.sell_fee[at], 2)}


def _trade_rows(mkt, sim, trades) -> list:
    dates, symbols, s = mkt.date_strings, mkt.symbols, trades["signal"]
    columns = zip(sim.signals.col[s].tolist(), trades["qty"].tolist(),
                  np.round(trades["entry"], 4).tolist(), np.round(trades["exit"], 4).tolist(),
                  trades["entry_k"].tolist(), trades["exit_k"].tolist(), trades["reason"].tolist(),
                  trades["pnl"].tolist(), trades["return_pct"].tolist(), trades["charges"].tolist(),
                  sim.signals.dip[s].tolist(), sim.signals.depth[s].tolist())
    return [{
        "symbol": symbols[col], "side": "LONG", "strategy": "SJ_SWING", "quantity": qty,
        "entry": entry, "exit": exit_, "entry_time": dates[since], "exit_time": dates[until],
        "hold_days": until - since, "reason": sj_engine.REASONS[reason], "pnl": pnl, "return_pct": ret,
        "charges": charges, "dip_pct": round(dip * 100, 2), "depth_atr": round(depth, 2),
        "confidence": round(min(1.0, abs(depth) / 6), 3),
    } for col, qty, entry, exit_, since, until, reason, pnl, ret, charges, dip, depth in columns]


def _open_rows(mkt, sim) -> list:
    """Positions still held after the last bar, oldest first."""
    done = set(sim.closed)
    rows = [(p, s) for p, s in enumerate(sim.signal.tolist()) if p not in done]
    return [{"symbol": mkt.symbols[int(sim.signals.col[s])], "entry": float(sim.paths.entry_px[s]),
             "quantity": int(sim.qty[p]), "entry_time": mkt.date_strings[int(sim.paths.entry_k[s])]} for p, s in rows]


def _equity_stats(eq: np.ndarray) -> dict:
    ret = eq[1:] / eq[:-1] - 1
    ret = ret[~np.isnan(ret)]
    years = max(len(ret) / TRADING_DAYS, 1e-9)
    total = float(eq[-1] / eq[0] - 1)
    cagr = float((eq[-1] / eq[0]) ** (1 / years) - 1) if eq[-1] > 0 else -1.0
    falls = ret[ret < 0]
    vol = ret.std(ddof=1) if len(ret) > 1 else 0.0
    downside = falls.std(ddof=1) if len(falls) > 1 else 0.0
    worst = (eq / np.maximum.accumulate(eq) - 1).min()
    return {
        "total_return_pct": round(total * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "sharpe": round(float(ret.mean() / vol * math.sqrt(TRADING_DAYS)), 2) if vol > 0 else 0.0,
        "sortino": round(float(ret.mean() / downside * math.sqrt(TRADING_DAYS)), 2) if downside > 0 else 0.0,
        "max_drawdown_pct": round(float(-worst * 100), 2),
        "calmar": round(float(cagr / -worst), 2) if worst < 0 else 0.0,
    }


def _yearly(years: np.ndarray, eq: np.ndarray) -> dict:
    ends = np.flatnonzero(np.append(years[1:] != years[:-1], True))
    last = eq[ends]
    base = np.concatenate([eq[:1], last[:-1]])
    return {int(y): round(float(v / b - 1) * 100, 2) for y, v, b in zip(years[ends], last, base)}


def _headline(mkt, sim, trades: dict, capital: float) -> dict:
    """Every single-number statistic of a run."""
    eq, rets, pnls, n = sim.equity, trades["return_pct"], trades["pnl"], len(trades["pnl"])
    won, lost = pnls[pnls > 0], pnls[pnls < 0]
    gains, losses = won.sum(), -lost.sum()
    spread = rets.std(ddof=1) if n > 2 else 0.0
    # In this order, a running total: the sum the trade list itself would give.
    charges = float(np.cumsum(trades["charges"])[-1]) if n else 0.0
    return {
        "current_capital": round(float(eq[-1]), 2),
        "total_pnl": round(float(eq[-1] - capital), 2),
        **_equity_stats(eq),
        "exposure_pct": round(float(np.mean(sim.exposure)) * 100, 1),
        "total_trades": n,
        "trades_per_year": round(n / max(len(eq) / TRADING_DAYS, 1e-9), 1),
        "wins": len(won),
        "losses": n - len(won),
        "win_rate_pct": round(float((pnls > 0).mean() * 100), 1) if n else 0.0,
        "avg_trade_pct": round(float(rets.mean()), 3) if n else 0.0,
        "median_trade_pct": round(float(np.median(rets)), 3) if n else 0.0,
        "t_stat": round(float(rets.mean() / (spread / math.sqrt(n))), 2) if spread > 0 else 0.0,
        "profit_factor": profit_factor(gains, losses),
        "avg_win": round(float(won.mean()), 2) if len(won) else 0.0,
        "avg_loss": round(float(lost.mean()), 2) if len(lost) else 0.0,
        "best_trade": round(float(pnls.max()), 2) if n else 0.0,
        "worst_trade": round(float(pnls.min()), 2) if n else 0.0,
        "avg_hold_days": round(float(np.mean(trades["exit_k"] - trades["entry_k"])), 1) if n else 0.0,
        "total_charges": round(charges, 2),
    }


def stress_tests(history: dict, params: SwingParams = None, capital: float = None) -> list:
    """The backtest rerun with one thing changed at a time.

    A real edge should bend rather than break under higher costs, a different
    fill, nearby thresholds and a shorter window.
    """
    from dataclasses import replace
    base = (params or SwingParams()).validate()
    capital = float(capital or cfg.SJ_SWING_CAPITAL)
    keys = ("cagr_pct", "sharpe", "max_drawdown_pct", "win_rate_pct", "avg_trade_pct", "total_trades", "t_stat")
    variants = [
        ("Default rules", {}),
        ("Costs doubled", {"cost_multiplier": 2.0}),
        ("Costs tripled", {"cost_multiplier": 3.0}),
        (f"Dip {(base.dip_threshold + 0.01) * 100:.0f}%", {"params": replace(base, dip_threshold=base.dip_threshold + 0.01)}),
        (f"Dip {(base.dip_threshold - 0.02) * 100:.0f}%", {"params": replace(base, dip_threshold=base.dip_threshold - 0.02)}),
        ("Buy at signal close" if base.entry == "open" else "Buy at next open",
         {"params": replace(base, entry="close" if base.entry == "open" else "open")}),
        ("No disaster stop", {"params": replace(base, stop_atr=0.0)}),
        (f"{max(1, base.slots - 5)} slots", {"params": replace(base, slots=max(1, base.slots - 5))}),
        ("Since 2022 only", {"start": "2022-01-01"}),
        (f"₹{capital * 10 / 1e5:,.0f} lakh book", {"capital": capital * 10}),
        (f"Idle cash at {cfg.SJ_SWING_CASH_YIELD * 100:.0f}%", {"cash_yield": cfg.SJ_SWING_CASH_YIELD}),
    ]
    mkt, out = market(history), []
    for label, kw in variants:
        r = measure(mkt, **{"params": base, "capital": capital, **kw})
        out.append({"label": label, **{k: r[k] for k in keys}})
    return out


def random_entry_control(history: dict, params: SwingParams = None, samples_per_symbol=40, seed=0) -> dict:
    """Same filters and exits, random entry days and no dip condition.

    Answers "is this just market drift?": if random entries earn as much
    per trade as the dip entries, the dip is not the edge.
    """
    params = (params or SwingParams()).validate()
    mkt = market(history)
    rng = np.random.default_rng(seed)
    warm = max(params.trend_sma, params.market_sma) + 1
    end = mkt.n - params.max_hold_days - 3
    if end <= warm or not mkt.m:
        return {"n": 0, "avg_trade_pct": 0.0, "win_rate_pct": 0.0}
    size = min(samples_per_symbol, end - warm)
    k = np.concatenate([rng.choice(np.arange(warm, end), size=size, replace=False) for _ in range(mkt.m)])
    col = np.repeat(np.arange(mkt.m), size)
    with np.errstate(invalid="ignore"):
        allowed = mkt.market_ok(params.market_sma)[k] & (mkt.C[k, col] > mkt.sma(params.trend_sma)[k, col])
    k, col = k[allowed], col[allowed]
    entry = mkt.O[k + 1, col]
    # The strategy's exits without its disaster stop.
    leave = np.minimum(np.minimum(mkt.next_bounce(params.exit_sma)[k + 1, col], k + 1 + params.max_hold_days), mkt.n - 1)
    exit_ = np.where(leave + 1 < mkt.n, mkt.O[np.minimum(leave + 1, mkt.n - 1), col], mkt.C[leave, col])
    priced = np.isfinite(entry) & np.isfinite(exit_)
    growth = exit_[priced] / entry[priced]
    notional = cfg.SJ_SWING_CAPITAL / params.slots
    buy_fee, sell_fee = delivery_fees()
    cost = np.array([(buy_fee(notional) + sell_fee(v)) / notional
                     for v in (notional * exit_[priced] / entry[priced]).tolist()])
    rets = (growth - 1 - cost) * 100
    return {"n": len(rets), "avg_trade_pct": round(float(rets.mean()), 3) if len(rets) else 0.0,
            "win_rate_pct": round(float((rets > 0).mean() * 100), 1) if len(rets) else 0.0}


def without_price(closes: np.ndarray, k: int) -> int:
    """Stocks that traded in the ten sessions before bar k and have no price on it."""
    return int((np.isnan(closes[k]) & np.isfinite(closes[max(0, k - 10):k]).any(axis=0)).sum())


def scan(history: dict, params: SwingParams = None, near_margin=0.02) -> dict:
    """Setups on the latest bar (provisional while the session is open) plus near misses."""
    params = (params or SwingParams()).validate()
    p = build_panel(history, params)
    k = len(p.dates) - 1
    idx_close = p.index_close[k]
    idx_sma = pd.Series(p.index_close).rolling(params.market_sma).mean().iloc[k]
    with np.errstate(invalid="ignore"):
        above = p.C[k] > p.sma_trend[k]
        above_pct = float(np.nanmean(above[np.isfinite(p.sma_trend[k])]) * 100) if np.isfinite(p.sma_trend[k]).any() else 0.0
    def row(col, depth=None):
        c = p.C[k, col]
        return {"symbol": p.symbols[col], "price": round(float(c), 2),
                "dip_pct": round(float(p.dip[k, col] * 100), 2),
                "depth_atr": round(float(depth if depth is not None else p.dip[k, col] / (p.atr[k, col] / c)), 2),
                "vs_trend_sma_pct": round(float((c / p.sma_trend[k, col] - 1) * 100), 2),
                "stop": round(float(c - params.stop_atr * p.atr[k, col]), 2) if params.stop_atr else None}
    setups = [row(col, depth) for col, _, depth in candidates(p, k, params)]
    qualifying, divisor = breadth(p, k, params), size_slots(p, k, params)
    near = []
    with np.errstate(invalid="ignore"):
        for col in np.flatnonzero((p.dip[k] > params.dip_threshold) & (p.dip[k] <= params.dip_threshold + near_margin)
                                  & (p.C[k] > p.sma_trend[k])):
            near.append(row(col))
    near.sort(key=lambda r: r["dip_pct"])
    return {
        "as_of": p.dates[k].strftime("%Y-%m-%d"),
        "days_old": (now_ist().date() - p.dates[k].date()).days,
        "provisional": not bar_is_final(p.dates[k]),
        "missing": without_price(p.C, k),
        "market": {"index": "NIFTY 50", "close": round(float(idx_close), 2),
                   "sma": round(float(idx_sma), 2) if np.isfinite(idx_sma) else None,
                   "regime_ok": bool(p.market_ok[k]), "breadth_above_trend_pct": round(above_pct, 1)},
        "sell_off": {"qualifying": qualifying, "threshold": params.panic_breadth,
                     "active": divisor != params.slots, "position_pct": round(100 / divisor, 1),
                     "needed": params.min_breadth},
        "rules": {"dip": f"{params.dip_lookback}-day return <= {params.dip_threshold * 100:.0f}%",
                  "trend": f"close > {params.trend_sma}-day average",
                  "market": f"NIFTY 50 > {params.market_sma}-day average",
                  "exit": f"next open after a close above the {params.exit_sma}-day average, "
                          f"or after {params.max_hold_days} sessions",
                  "size": f"1/{params.slots} of equity per position"
                          + (f"; 1/{params.panic_slots} when {params.panic_breadth}+ stocks qualify on one day"
                             if params.panic_breadth else "")},
        "setups": setups,
        "near": near[:12],
    }


# ─────────────────────────────────────────────────────────
# Paper book: same rules, run forward on live daily bars
# ─────────────────────────────────────────────────────────

class BookEvent(str):
    """A log line that also says what happened, for the alerts: kind is buy, sell, adjust or note."""
    kind, symbol, detail = "note", "", ""

    def __new__(cls, text, kind="note", symbol="", detail=""):
        event = super().__new__(cls, text)
        event.kind, event.symbol, event.detail = kind, symbol, detail
        return event


class SwingBook:
    """Isolated paper book for SJ v2. Decides at each completed close and
    fills at the next session's open, exactly as the backtest does."""

    def __init__(self, path=BOOK_FILE, params: SwingParams = None, capital: float = None):
        self.path = path
        self.params = (params or SwingParams()).validate()
        self._lock = threading.RLock()
        self.state = self._load(float(capital or cfg.SJ_SWING_CAPITAL))

    def _load(self, capital):
        if os.path.exists(self.path):
            # A corrupt book is never silently replaced: that would discard open
            # positions and the trade history. RiskManager refuses the same way.
            try:
                with open(self.path) as f:
                    state = json.load(f)
            except (OSError, ValueError) as e:
                raise RuntimeError(f"SJ v2 book {self.path} is unreadable ({e}); restore it from "
                                   "a backup or move it aside to start a new book") from e
            if not isinstance(state, dict) or not isinstance(state.get("positions"), dict):
                raise RuntimeError(f"SJ v2 book {self.path} has no positions table; refusing to reset it")
            return state
        return {"version": 1, "initial_capital": capital, "cash": capital, "positions": {},
                "pending_entries": [], "pending_exits": {}, "trades": [], "equity": [],
                "last_close_processed": None, "last_open_processed": None,
                "created_at": now_ist().isoformat(timespec="seconds")}

    def save(self):
        with self._lock:
            directory = os.path.dirname(os.path.abspath(self.path))
            fd, tmp = tempfile.mkstemp(prefix=".sj-swing-", dir=directory)
            try:
                with os.fdopen(fd, "w") as f:
                    json.dump(self.state, f, indent=2, allow_nan=False)
                os.replace(tmp, self.path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

    def step(self, history: dict, now=None, allow_new_entries=True) -> list:
        """Advance the book with the latest bars. Returns a list of event strings."""
        now = now or now_ist()
        on_hold = close_on_hold(history, now)
        saved_at = getattr(history, "saved_at", None)
        if saved_at is not None:
            # A bar is only as final as it was when it was downloaded.
            now = min(now, datetime.fromtimestamp(saved_at, _IST))
        events = []
        with self._lock:
            p = build_panel(history, self.params)
            s = self.state
            col_of = {sym: i for i, sym in enumerate(p.symbols)}
            if s["last_close_processed"] is None:
                # Start trading from the most recent completed close; no backfill.
                done = [k for k in range(len(p.dates)) if bar_is_final(p.dates[k], now)]
                if not done:
                    return events
                s["last_close_processed"] = p.dates[done[-1]].strftime("%Y-%m-%d")
                s["last_open_processed"] = s["last_close_processed"]
                self.save()
                return [BookEvent(f"SJ book initialised at {s['last_close_processed']}")]
            events += self._apply_corporate_actions(p, col_of)
            resume = min(s["last_open_processed"], s["last_close_processed"])
            for k in range(int(p.dates.searchsorted(pd.Timestamp(resume))), len(p.dates)):
                d = p.dates[k]
                ds = d.strftime("%Y-%m-%d")
                # Open of session d: fill orders decided at an earlier close. Bars can
                # arrive late, so what is still waiting is tried again until the close.
                if ds > min(s["last_open_processed"], s["last_close_processed"]):
                    events += self._fill_open(p, k, col_of)
                    s["last_open_processed"] = max(s["last_open_processed"], ds)
                # Intraday disaster stops on the (possibly forming) bar.
                events += self._check_stops(p, k, col_of, ds)
                if d == on_hold:
                    break
                # Close of session d: decide tomorrow's orders.
                if ds > s["last_close_processed"] and bar_is_final(d, now):
                    events += self._decide_close(p, k, col_of, ds, allow_new_entries)
                    s["last_close_processed"] = ds
            self.save()
        return events

    def _buy_size(self, order: dict, px: float, cash: float, equity: float) -> tuple:
        """(shares, charges) for an order at price px; no shares when the cash left is too small."""
        target = equity / order.get("size_slots", self.params.slots)
        if cash < MIN_FILL * target:
            return 0, 0.0
        qty = int(min(cash, target) / (px * 1.002))
        charges = delivery_side_charges(qty * px, "BUY") if qty > 0 else 0.0
        return (qty, charges) if qty > 0 and qty * px + charges <= cash else (0, 0.0)

    def orders(self, history: dict = None) -> dict:
        """What the book will do at the next open, sized at the last close.

        The open sets the real numbers: shares are counted again at that price.
        """
        with self._lock:
            s = json.loads(json.dumps(self.state))
        last = partial(_last_close, history)
        cash, sells, buys, no_cash = s["cash"], [], [], []
        for sym, reason in s["pending_exits"].items():
            pos = s["positions"].pop(sym, None)
            if pos is None:
                continue
            px = last(sym) or pos["entry_price"]
            cash += pos["qty"] * px - delivery_side_charges(pos["qty"] * px, "SELL")
            sells.append({"symbol": sym, "reason": reason, "qty": pos["qty"], "price": round(px, 2),
                          "pnl": round((px - pos["entry_price"]) * pos["qty"], 2)})
        equity = cash + sum(pos["qty"] * (last(sym) or pos["entry_price"]) for sym, pos in s["positions"].items())
        for order in s["pending_entries"]:
            px = last(order["symbol"])
            room = len(s["positions"]) + len(buys) < self.params.slots and order["symbol"] not in s["positions"]
            qty, charges = self._buy_size(order, px, cash, equity) if px and room else (0, 0.0)
            if not qty:
                no_cash.append(order["symbol"])
                continue
            cash -= qty * px + charges
            buys.append({"symbol": order["symbol"], "qty": qty, "price": round(px, 2), "amount": round(qty * px, 2),
                         "dip_pct": order["dip_pct"], "depth_atr": order["depth_atr"]})
        return {"sells": sells, "buys": buys, "no_cash": no_cash}

    def _fill_open(self, p, k, col_of):
        """Fill what has an opening price. A sale without one waits for the stock's next
        open; a purchase waits for a late bar, until this session's close."""
        s, ev, waiting = self.state, [], []
        for sym, reason in list(s["pending_exits"].items()):
            px = p.O[k, col_of[sym]] if sym in col_of else np.nan
            if sym in s["positions"] and math.isfinite(px):
                ev.append(self._close(sym, float(px), p.dates[k], reason))
        if s["pending_entries"]:
            def worth(sym, pos):
                """Its open, or the last close when it has none today: what the backtest does."""
                px = p.O[k, col_of[sym]] if sym in col_of else np.nan
                if not math.isfinite(px) and sym in col_of:
                    px = _last_finite(p.C, k - 1, col_of[sym])
                return float(px) if px and math.isfinite(px) else pos["entry_price"]
            eq = s["cash"] + sum(pos["qty"] * worth(sym, pos) for sym, pos in s["positions"].items())
            for order in s["pending_entries"]:
                sym = order["symbol"]
                if sym in s["positions"] or sym not in col_of:
                    continue
                px = float(p.O[k, col_of[sym]])
                if not math.isfinite(px) or px <= 0:
                    waiting.append(order)
                    continue
                room = len(s["positions"]) < self.params.slots
                qty, charges = self._buy_size(order, px, s["cash"], eq) if room else (0, 0.0)
                if not qty:
                    if s["pending_exits"]:
                        waiting.append(order)       # the sale that pays for it has no price yet
                    continue
                s["cash"] -= qty * px + charges
                atr_prev = p.atr[k - 1, col_of[sym]] if k > 0 else p.atr[k, col_of[sym]]
                s["positions"][sym] = {
                    "qty": qty, "entry_price": round(px, 4), "entry_date": p.dates[k].strftime("%Y-%m-%d"),
                    "stop": round(px - self.params.stop_atr * float(atr_prev), 4) if self.params.stop_atr else None,
                    "buy_charges": round(charges, 2), "dip_pct": order["dip_pct"], "depth_atr": order["depth_atr"],
                    "sessions_held": 0,
                    "mark": {"date": p.dates[k].strftime("%Y-%m-%d"), "field": "Open", "px": round(px, 4)},
                }
                stop = s["positions"][sym]["stop"]
                ev.append(BookEvent(f"BUY {qty} {sym} @ {px:.2f} (dip {order['dip_pct']}%)", "buy", sym,
                                    f"{qty} at ₹{px:,.2f} after a {abs(order['dip_pct']):.1f}% fall"
                                    + (f", stop ₹{stop:,.2f}" if stop else "")))
            s["pending_entries"] = waiting
        return ev

    def _check_stops(self, p, k, col_of, ds):
        ev = []
        for sym, pos in list(self.state["positions"].items()):
            if pos.get("stop") is None or sym not in col_of or pos["entry_date"] > ds:
                continue
            low, op = p.L[k, col_of[sym]], p.O[k, col_of[sym]]
            if math.isfinite(low) and low <= pos["stop"]:
                px = min(float(op), pos["stop"]) if math.isfinite(op) else pos["stop"]
                ev.append(self._close(sym, px, p.dates[k], "STOP"))
        return ev

    def _decide_close(self, p, k, col_of, ds, allow_new_entries):
        s, ev = self.state, []
        for sym, pos in s["positions"].items():
            if sym not in col_of:
                continue
            pos["sessions_held"] = pos.get("sessions_held", 0) + (1 if pos["entry_date"] <= ds else 0)
            if sym in s["pending_exits"]:
                continue                            # already on its way out, waiting for a price
            c = p.C[k, col_of[sym]]
            if math.isfinite(c) and c > p.sma_exit[k, col_of[sym]]:
                s["pending_exits"][sym] = "BOUNCE"
            elif pos["sessions_held"] > self.params.max_hold_days:
                s["pending_exits"][sym] = "TIME"
        marks = 0.0
        for sym, pos in s["positions"].items():
            px = _last_finite(p.C, k, col_of[sym]) if sym in col_of else None
            marks += pos["qty"] * (px if px is not None else pos["entry_price"])
            if sym in col_of and math.isfinite(p.C[k, col_of[sym]]):
                pos["mark"] = {"date": ds, "field": "Close", "px": round(float(p.C[k, col_of[sym]]), 4)}
        s["equity"].append({"date": ds, "equity": round(s["cash"] + marks, 2), "cash": round(s["cash"], 2)})
        s["equity"] = s["equity"][-2000:]
        free = self.params.slots - len(s["positions"]) + len(s["pending_exits"])
        s["pending_entries"] = []
        if allow_new_entries and free > 0:
            divisor = size_slots(p, k, self.params)
            for col, dip, depth in candidates(p, k, self.params, exclude=set(s["positions"]))[:free]:
                s["pending_entries"].append({"symbol": p.symbols[col], "signal_date": ds, "size_slots": divisor,
                                             "dip_pct": round(dip * 100, 2), "depth_atr": round(depth, 2)})
            if s["pending_entries"]:
                ev.append(BookEvent("Signals for next open: " + ", ".join(o["symbol"] for o in s["pending_entries"])))
        return ev

    def _apply_corporate_actions(self, p, col_of):
        """Rescale positions when Yahoo has re-adjusted their history.

        History comes from Yahoo with auto_adjust=True, so after a split or
        bonus every past price is divided by the ratio while the book still
        holds the raw entry price and quantity. Each position remembers one
        price it saw (its "mark"); if today's history shows that bar more than
        5% away, the ratio is applied to quantity, entry and stop, which keeps
        the cost basis unchanged. Dividend adjustments are far smaller and are
        left alone.
        """
        ev = []
        for sym, pos in self.state["positions"].items():
            col = col_of.get(sym)
            mark = pos.get("mark")
            if col is None:
                continue
            if not mark:
                k = int(p.dates.searchsorted(pd.Timestamp(self.state["last_close_processed"]), side="right")) - 1
                px = _last_finite(p.C, k, col) if k >= 0 else None
                if px is not None:
                    pos["mark"] = {"date": p.dates[k].strftime("%Y-%m-%d"), "field": "Close", "px": round(px, 4)}
                continue
            k = int(p.dates.searchsorted(pd.Timestamp(mark["date"])))
            if k >= len(p.dates) or p.dates[k].strftime("%Y-%m-%d") != mark["date"]:
                continue
            now_px = float((p.O if mark["field"] == "Open" else p.C)[k, col])
            if not math.isfinite(now_px) or now_px <= 0 or mark["px"] <= 0:
                continue
            ratio = mark["px"] / now_px
            if abs(ratio - 1) <= 0.05:
                continue
            new_qty = max(1, int(round(pos["qty"] * ratio)))
            cost = pos["entry_price"] * pos["qty"]
            ev.append(BookEvent(f"ADJUST {sym}: history re-based x{1 / ratio:.4f}; qty {pos['qty']} -> {new_qty}", "adjust", sym,
                                f"A split or bonus: {pos['qty']} shares are now {new_qty}, at the same total cost"))
            pos["qty"] = new_qty
            pos["entry_price"] = round(cost / new_qty, 4)
            if pos.get("stop") is not None:
                pos["stop"] = round(pos["stop"] / ratio, 4)
            pos["mark"] = {**mark, "px": round(now_px, 4)}
        return ev

    def _close(self, sym, px, when, reason):
        s = self.state
        pos = s["positions"].pop(sym)
        s["pending_exits"].pop(sym, None)
        sell = delivery_side_charges(pos["qty"] * px, "SELL")
        s["cash"] += pos["qty"] * px - sell
        pnl = (px - pos["entry_price"]) * pos["qty"] - pos["buy_charges"] - sell
        s["trades"].append({
            "symbol": sym, "side": "LONG", "strategy": "SJ_SWING", "quantity": pos["qty"],
            "entry": pos["entry_price"], "exit": round(px, 4), "entry_time": pos["entry_date"],
            "exit_time": when.strftime("%Y-%m-%d"), "reason": reason, "pnl": round(pnl, 2),
            "return_pct": round(pnl / (pos["entry_price"] * pos["qty"]) * 100, 3),
            "dip_pct": pos.get("dip_pct"), "hold_days": pos.get("sessions_held", 0),
        })
        return BookEvent(f"SELL {pos['qty']} {sym} @ {px:.2f} ({reason}, P&L {pnl:+.2f})", "sell", sym,
                         f"{pos['qty']} at ₹{px:,.2f}: {EXIT_REASONS.get(reason, reason)}. P&L {'+' if pnl >= 0 else '−'}₹{abs(pnl):,.2f}")

    def snapshot(self, history: dict = None) -> dict:
        with self._lock:
            s = json.loads(json.dumps(self.state))
        invested = 0.0
        for sym, pos in s["positions"].items():
            px = _last_close(history, sym) or pos["entry_price"]
            pos["last_price"] = round(px, 2)
            pos["unrealized_pnl"] = round((px - pos["entry_price"]) * pos["qty"], 2)
            invested += px * pos["qty"]
        pnls = [t["pnl"] for t in s["trades"]]
        s["summary"] = {
            "equity": round(s["cash"] + invested, 2), "cash": round(s["cash"], 2), "invested": round(invested, 2),
            "return_pct": round((s["cash"] + invested) / s["initial_capital"] * 100 - 100, 2),
            "closed_trades": len(pnls), "win_rate_pct": round(sum(1 for x in pnls if x > 0) / len(pnls) * 100, 1) if pnls else 0.0,
            "realized_pnl": round(sum(pnls), 2), "open_positions": len(s["positions"]),
        }
        return s


def _last_close(history, sym):
    """The latest close on record for one stock, or None."""
    frame = history.get(sym) if history else None
    closes = frame["Close"].to_numpy(dtype=float) if frame is not None else np.empty(0)
    closes = closes[np.isfinite(closes)]
    return float(closes[-1]) if len(closes) else None


def _last_finite(arr, k, col):
    """Most recent finite value of arr[:k+1, col], or None."""
    for i in range(min(k, len(arr) - 1), -1, -1):
        v = arr[i, col]
        if math.isfinite(v) and v > 0:
            return float(v)
    return None


_book = None
_book_lock = threading.Lock()


def get_book() -> SwingBook:
    global _book
    with _book_lock:
        if _book is None:
            _book = SwingBook()
        return _book
