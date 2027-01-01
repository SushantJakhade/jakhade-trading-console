"""
Professional Backtesting Engine
- Generates realistic NSE intraday data with trends, consolidation, reversals
- Runs all 3 strategies with proper risk management
- Produces detailed performance report
"""

from collections import Counter

import numpy as np
from datetime import datetime, timedelta

from indicators import prepare_windows, rsi, vwap, supertrend, atr
from strategies import SignalAggregator, Side
from sj_algo import SJAlgo
from risk_manager import RiskManager
from risk_analytics import pf_number
import config as cfg


# ═══════════════════════════════════════════════════════════
# REAL DATA FETCHER (yfinance)
# ═══════════════════════════════════════════════════════════
class SessionLayout:
    """Per-bar session position derived from real timestamps.

    Bar-count arithmetic (`i % cpd`, `i // cpd`) is only right when every
    day has exactly `cpd` bars. Real data has holidays, half-days, missing
    bars and a partial last day, and the old `len(closes) // days` estimate
    was a guess, so "days" split mid-session and EOD exits fired at random
    bars. Grouping by the date part of each timestamp is exact.
    """

    def __init__(self, timestamps, fallback_cpd: int):
        n = len(timestamps) if timestamps is not None else 0
        self.candle_in_day, self.day_index, self.last_of_day = [], [], []
        self.bar_minutes = 5
        if n and all(len(str(t)) >= 10 for t in timestamps):
            dates = [str(t)[:10] for t in timestamps]
            day, pos = 0, 0
            for i in range(n):
                if i > 0 and dates[i] != dates[i - 1]:
                    day, pos = day + 1, 0
                self.candle_in_day.append(pos)
                self.day_index.append(day)
                self.last_of_day.append(i == n - 1 or dates[i + 1] != dates[i])
                pos += 1
            self.candles_per_day = max(self.candle_in_day) + 1
            clock = [int(str(t)[11:13] or 0) * 60 + int(str(t)[14:16] or 0) for t in timestamps]
            gaps = Counter(clock[i] - clock[i - 1] for i in range(1, n) if self.candle_in_day[i])
            if gaps:   # the usual gap: a missing bar or a half-formed last one does not change it
                self.bar_minutes = max(1, gaps.most_common(1)[0][0])
        else:
            cpd = max(1, fallback_cpd)
            self.candles_per_day = cpd
            for i in range(n):
                self.candle_in_day.append(i % cpd)
                self.day_index.append(i // cpd)
                self.last_of_day.append(i % cpd == cpd - 1)


def fetch_real_data(symbol: str, days: int = 60, candles_per_day: int = 25) -> dict:
    """Fetch real historical data from yfinance for any symbol."""
    import yfinance as yf
    from market_data import resolve_ticker

    ticker_sym = resolve_ticker(symbol)[0]

    # Use intraday for shorter periods, daily for longer
    if days <= 7:
        period = f"{days}d"
        interval = "15m"
    elif days <= 60:
        period = f"{days}d"
        interval = "1h"
    else:
        period = f"{days}d"
        interval = "1d"

    from market_data import clean_history
    t = yf.Ticker(ticker_sym)
    hist = clean_history(t.history(period=period, interval=interval))

    if hist.empty or len(hist) < 30:
        raise ValueError(f"Not enough data for {symbol} ({ticker_sym}). Got {len(hist)} candles.")

    closes = hist["Close"].values.astype(float)
    highs = hist["High"].values.astype(float)
    lows = hist["Low"].values.astype(float)
    opens = hist["Open"].values.astype(float)
    volumes = hist["Volume"].values.astype(float)
    timestamps = [idx.strftime("%Y-%m-%d %H:%M") for idx in hist.index]

    # Estimate candles per day
    if interval in ["15m", "5m"]:
        cpd = max(1, len(closes) // max(1, days))
    elif interval == "1h":
        cpd = max(1, min(7, len(closes) // max(1, days)))
    else:
        cpd = 1

    return {
        "symbol": symbol,
        "closes": closes,
        "highs": highs,
        "lows": lows,
        "opens": opens,
        "volumes": volumes,
        "timestamps": timestamps,
        "candles_per_day": cpd,
        "total_candles": len(closes),
        "interval": interval,
        "source": "yfinance",
    }


def _align_on_common_timestamps(all_data: dict, min_bars: int) -> bool:
    """Keep only the bars every symbol has, so bar i is the same moment for all.

    Real feeds differ per symbol (missing bars, late listings, different
    sessions); the backtest walks every symbol with one index. Returns False
    when fewer than `min_bars` bars are shared.
    """
    common = set.intersection(*(set(d["timestamps"]) for d in all_data.values()))
    if len(common) < min_bars:
        return False
    for d in all_data.values():
        keep = [i for i, ts in enumerate(d["timestamps"]) if ts in common]
        for key in ("closes", "highs", "lows", "opens", "volumes"):
            d[key] = d[key][keep]
        d["timestamps"] = [d["timestamps"][i] for i in keep]
        d["total_candles"] = len(keep)
    return True


# ═══════════════════════════════════════════════════════════
# REALISTIC NSE DATA GENERATOR
# ═══════════════════════════════════════════════════════════
def generate_nse_data(symbol: str, base_price: float, days: int = 60,
                      candles_per_day: int = 75, seed: int = 0) -> dict:
    """
    Generate realistic NSE intraday data with:
    - Trending phases (up/down)
    - Consolidation / range-bound phases
    - Opening gaps
    - Volume patterns (high at open/close)
    - Mean reversion within 20% of base price
    """
    np.random.seed(seed)
    total = days * candles_per_day

    closes = np.zeros(total)
    highs = np.zeros(total)
    lows = np.zeros(total)
    opens = np.zeros(total)
    volumes = np.zeros(total)

    closes[0] = base_price
    opens[0] = base_price

    # Regime parameters
    regime = 1        # 1=uptrend, -1=downtrend, 0=consolidation
    regime_counter = 0
    regime_length = np.random.randint(150, 400)

    for i in range(1, total):
        candle_in_day = i % candles_per_day

        # ── Regime switching ──
        regime_counter += 1
        if regime_counter >= regime_length:
            regime_counter = 0
            regime_length = np.random.randint(100, 350)
            if regime == 0:
                regime = np.random.choice([-1, 1])
            elif np.random.random() < 0.3:
                regime = 0  # 30% chance to enter consolidation
            else:
                regime = -regime  # Reverse trend

        # ── Price movement ──
        # Trend component
        if regime == 1:
            trend = np.random.uniform(0.0005, 0.0015)
        elif regime == -1:
            trend = np.random.uniform(-0.0015, -0.0005)
        else:
            trend = np.random.uniform(-0.0003, 0.0003)

        # Noise (lower during trends, higher during consolidation)
        noise_scale = 0.002 if regime != 0 else 0.004
        noise = np.random.randn() * noise_scale

        # Mean reversion (keep within ±20% of base)
        deviation = (closes[i-1] - base_price) / base_price
        mean_revert = -0.02 * deviation

        # Opening gap
        gap = 0.0
        if candle_in_day == 0:
            gap = np.random.randn() * 0.004  # ~0.4% gap

        ret = trend + noise + mean_revert + gap
        closes[i] = closes[i-1] * (1 + ret)

        # Open (slight gap from prev close)
        opens[i] = closes[i-1] * (1 + np.random.randn() * 0.001)
        if candle_in_day == 0:
            opens[i] = closes[i-1] * (1 + gap * 0.8)

        # High / Low
        candle_range = abs(ret) + 0.001
        highs[i] = max(opens[i], closes[i]) * (1 + np.random.uniform(0, candle_range))
        lows[i] = min(opens[i], closes[i]) * (1 - np.random.uniform(0, candle_range))

        # Volume pattern: U-shape (high at open/close, low midday)
        hour_progress = candle_in_day / candles_per_day
        vol_base = 50000
        if hour_progress < 0.15 or hour_progress > 0.85:
            vol_base = 150000  # High volume at open/close
        elif 0.4 < hour_progress < 0.6:
            vol_base = 30000   # Low volume midday

        volumes[i] = max(1000, vol_base + np.random.randint(-20000, 40000))

    # Fill first candle
    highs[0] = closes[0] * 1.002
    lows[0] = closes[0] * 0.998
    volumes[0] = 100000

    # Timestamps
    timestamps = []
    current_date = datetime(2025, 1, 2, 9, 15)
    for i in range(total):
        cid = i % candles_per_day
        if cid == 0 and i > 0:
            current_date += timedelta(days=1)
            while current_date.weekday() >= 5:
                current_date += timedelta(days=1)
            current_date = current_date.replace(hour=9, minute=15)
        ts = current_date + timedelta(minutes=cid * 5)
        timestamps.append(ts.strftime("%Y-%m-%d %H:%M"))

    return {
        "symbol": symbol,
        "timestamps": timestamps,
        "opens": opens,
        "highs": highs,
        "lows": lows,
        "closes": closes,
        "volumes": volumes,
        "candles_per_day": candles_per_day,
    }


# ═══════════════════════════════════════════════════════════
# BACKTESTING ENGINE
# ═══════════════════════════════════════════════════════════

def _intrabar_stop_fill(pos, d, i):
    """Price at which bar i stopped `pos` out, or None if its range never
    reached the active stop (initial or trailing)."""
    if not pos:
        return None
    o, lo, hi = d["opens"][i], d["lows"][i], d["highs"][i]
    if pos["side"] == "LONG":
        stop = max(pos["stop_loss"], pos.get("trailing_stop", 0) if pos.get("trailing_active") else 0)
        return min(o, stop) if lo <= stop else None
    stop = pos["stop_loss"]
    if pos.get("trailing_active") and pos.get("trailing_stop", 0) > 0:
        stop = min(stop, pos["trailing_stop"])
    return max(o, stop) if hi >= stop else None

WINDOW = 101   # bars each strategy sees: the current one and the hundred before it


def _own_arrays(data: dict) -> dict:
    """The symbol's bars with price arrays that are plain, unshared floats (see prepare_windows)."""
    return {**data, **{name: np.array(data[name], dtype=float) for name in ("highs", "lows", "closes")}}


def run_backtest(initial_capital: float = 1000, days: int = 60,
                 symbols: list = None, verbose: bool = True,
                 use_real_data: bool = False,
                 strategy: str = "all") -> dict:
    """
    Run backtest.
    strategy: "all" = original 8 strategies, "sj" = SJ Algo only
    """

    if symbols is None:
        symbols = ["RELIANCE", "SBIN", "TMPV", "HDFCBANK", "INFY"]

    base_prices = {
        "RELIANCE": 2500, "TCS": 3800, "INFY": 1800,
        "HDFCBANK": 1700, "SBIN": 780, "TMPV": 290,
        "ITC": 450, "WIPRO": 480, "BAJFINANCE": 7200,
        "MARUTI": 11000, "LT": 3500,
    }

    # Generate or fetch data
    all_data = {}
    failed_symbols = []
    if use_real_data:
        for sym in symbols:
            try:
                all_data[sym] = fetch_real_data(sym, days=days)
            except Exception as e:
                failed_symbols.append({"symbol": sym, "error": str(e)})
        # Remove failed symbols
        symbols = [s for s in symbols if s in all_data]
        if not symbols:
            return {"error": "No valid data for any symbol", "failed_symbols": failed_symbols}
        if not _align_on_common_timestamps(all_data, min_bars=60):
            return {"error": "The selected symbols share too few common bars. Pick symbols "
                             "that trade in the same market hours (for example all NSE).",
                    "failed_symbols": failed_symbols}
    else:
        for idx, sym in enumerate(symbols):
            bp = base_prices.get(sym, 1000)
            all_data[sym] = generate_nse_data(sym, bp, days=days, seed=42 + idx * 7)

    layout = SessionLayout(all_data[symbols[0]]["timestamps"],
                           all_data[symbols[0]]["candles_per_day"])
    cpd = layout.candles_per_day
    total_candles = len(all_data[symbols[0]]["closes"])
    lookback = 50  # Min candles for indicators

    # Pre-compute indicators for each symbol
    indicators = {}
    for sym in symbols:
        d = _own_arrays(all_data[sym])
        all_data[sym] = d
        c = d["closes"]
        h = d["highs"]
        l = d["lows"]
        v = d["volumes"]
        prepare_windows(h, l, c, WINDOW)

        indicators[sym] = {
            "rsi": rsi(c, cfg.RSI_PERIOD),
            "vwap": vwap(h, l, c, v, cpd, timestamps=d.get("timestamps")),
            "supertrend": supertrend(h, l, c, cfg.SUPERTREND_PERIOD, cfg.SUPERTREND_MULTIPLIER),
            "atr": atr(h, l, c, 14),
        }

    # Initialize
    use_sj = strategy.lower() == "sj"
    # SJ v1 has its own limits; pass them to this run's risk manager instead
    # of changing the shared config the paper engine also reads.
    limits = {"MAX_OPEN_TRADES": cfg.SJ_MAX_OPEN_TRADES, "MAX_POSITION_PCT": cfg.SJ_MAX_POSITION_PCT,
              "RISK_PER_TRADE_PCT": cfg.SJ_RISK_PER_TRADE} if use_sj else None
    rm = RiskManager(initial_capital=initial_capital, state_file=None, limits=limits)
    agg = SignalAggregator(layout.bar_minutes)
    sj = SJAlgo() if use_sj else None

    if verbose:
        strat_label = "SJ ALGO (Smart Structure Confluence)" if use_sj else "ORB + VWAP/SuperTrend + RSI Divergence"
        risk_pct = cfg.SJ_RISK_PER_TRADE * 100 if use_sj else cfg.RISK_PER_TRADE_PCT * 100
        print(f"\n{'═'*70}")
        print(f"  {'SJ ALGO BACKTEST' if use_sj else 'PROFESSIONAL BACKTEST'}")
        print(f"  Strategy: {strat_label}")
        print(f"  Symbols: {', '.join(symbols)}")
        print(f"  Capital: INR {initial_capital:,.0f} | Days: {days}")
        print(f"  Risk/Trade: {risk_pct}% | Compounding: {'ON' if cfg.COMPOUNDING else 'OFF'}")
        if use_sj:
            print(f"  Min R:R Ratio: 1:{cfg.SJ_MIN_RR_RATIO} | Min Confidence: {cfg.SJ_MIN_CONFIDENCE}")
            print(f"  Max Daily Trades: {cfg.SJ_MAX_DAILY_TRADES} | Max Positions: {cfg.SJ_MAX_OPEN_TRADES}")
        print(f"{'═'*70}\n")

    trade_count = 0
    prev_day = -1

    for i in range(lookback, total_candles):
        candle_in_day = layout.candle_in_day[i]
        current_day = layout.day_index[i]

        # New day reset
        if current_day != prev_day:
            prev_day = current_day
            date_str = all_data[symbols[0]]["timestamps"][i][:10]
            rm.new_day(date_str)
            if use_sj:
                sj.reset_day(date_str)
            else:
                for sym in symbols:
                    agg.reset_day(sym)

        # A stopped day still manages open positions (stops, EOD exit);
        # rm.can_open() blocks new entries.
        for sym in symbols:
            d = all_data[sym]
            ind = indicators[sym]
            current_price = d["closes"][i]
            rm.bar_time = d["timestamps"][i]
            ts = d["timestamps"][i]

            # ── Check existing positions ──
            # A stop that the bar's range touched fills at the stop (or at the
            # open, if the bar gapped through it), not at the close: checking
            # only closes missed intrabar stops and understated losses.
            exit_result = None
            stop_fill = _intrabar_stop_fill(rm.state.positions.get(sym), d, i)
            if stop_fill is not None:
                exit_result = rm.update_position(sym, stop_fill)
            if not exit_result:
                exit_result = rm.update_position(sym, current_price)
            if exit_result:
                trade_count += 1
                if use_sj:
                    sj.record_trade_result(exit_result["pnl"])
                if verbose:
                    pnl = exit_result["pnl"]
                    marker = "+" if pnl > 0 else ""
                    strat = exit_result.get("strategy", "")
                    print(f"  [{ts}] EXIT  {sym:12s} @ {current_price:>8.2f}"
                          f" | PnL: {marker}INR {pnl:>8.2f} | {exit_result['reason']}"
                          f" [{strat}]")
                continue

            if exit_result and exit_result.get("action") == "PARTIAL_BOOK":
                if verbose:
                    print(f"  [{ts}] BOOK  {sym:12s} @ {current_price:>8.2f}"
                          f" | 50% booked, +INR {exit_result['pnl']:.2f}")
                continue

            # ── Generate new signals ──
            can_open, reason = rm.can_open()
            if not can_open:
                continue

            if sym in rm.state.positions:
                continue

            # Prepare data slices
            start = max(0, i + 1 - WINDOW)
            c_slice = d["closes"][start:i+1]
            h_slice = d["highs"][start:i+1]
            l_slice = d["lows"][start:i+1]
            v_slice = d["volumes"][start:i+1]
            o_slice = d["opens"][start:i+1] if "opens" in d else c_slice
            vwap_slice = ind["vwap"][start:i+1]
            st_dir_slice = ind["supertrend"].direction[start:i+1]
            rsi_slice = ind["rsi"][start:i+1]

            if use_sj:
                signal = sj.evaluate(
                    sym, i, candle_in_day, cpd, rm.state.capital,
                    o_slice, c_slice, h_slice, l_slice, v_slice,
                    vwap_slice, st_dir_slice, rsi_slice
                )
                min_conf = cfg.SJ_MIN_CONFIDENCE
            else:
                signal = agg.evaluate(
                    sym, i, candle_in_day,
                    c_slice, h_slice, l_slice, v_slice,
                    vwap_slice, st_dir_slice, rsi_slice
                )
                min_conf = 0.5

            if signal and signal.confidence >= min_conf:
                atr_val = ind["atr"][i]

                if use_sj:
                    qty = SJAlgo.calculate_quantity(
                        rm.state.capital, current_price, signal.stop_loss,
                        signal.confidence, rm.state.compound_level
                    )
                else:
                    qty = rm.calculate_quantity(current_price, signal.confidence, atr_val, stop_loss=signal.stop_loss)

                pos_value = qty * current_price
                max_pos = cfg.SJ_MAX_POSITION_PCT if use_sj else cfg.MAX_POSITION_PCT
                if pos_value > rm.state.capital * max_pos:
                    qty = max(0, int(rm.state.capital * max_pos / current_price))
                if qty <= 0:
                    continue

                rm.open_position(signal, qty)
                trade_count += 1

                if verbose:
                    side_str = "LONG " if signal.side == Side.LONG else "SHORT"
                    print(f"  [{ts}] {side_str} {sym:12s} @ {current_price:>8.2f}"
                          f" x{qty} | SL={signal.stop_loss:.0f} T1={signal.target_1:.0f}"
                          f" T2={signal.target_2:.0f} | conf={signal.confidence:.2f}")
                    print(f"          {signal.reason}")

        # EOD: Close all positions in last candle
        if layout.last_of_day[i]:
            prices = {sym: all_data[sym]["closes"][i] for sym in symbols}
            eod_results = rm.force_close_all(prices)
            for r in eod_results:
                trade_count += 1
                if use_sj:
                    sj.record_trade_result(r["pnl"])
                if verbose:
                    pnl = r["pnl"]
                    marker = "+" if pnl > 0 else ""
                    print(f"  [{all_data[symbols[0]]['timestamps'][i]}] EOD   "
                          f"{r['symbol']:12s} | PnL: {marker}INR {pnl:>8.2f}")

    # ── RESULTS ──
    stats = rm.get_stats()
    # The risk manager is in-memory (state_file=None), so callers get the
    # trade log here rather than from a state file on disk.
    stats["trade_history"] = list(rm.state.trade_history)
    stats["data_source"] = "yahoo" if use_real_data else "synthetic"
    if failed_symbols:
        stats["failed_symbols"] = failed_symbols

    if verbose:
        _print_report(stats, initial_capital, days)

    return stats


def _print_report(stats: dict, initial_capital: float, days: int):
    print(f"\n{'═'*70}")
    print("  PERFORMANCE REPORT")
    print(f"{'═'*70}")
    print(f"  Starting Capital:     INR {initial_capital:>12,.2f}")
    print(f"  Final Capital:        INR {stats['current_capital']:>12,.2f}")
    print(f"  Total P&L:            INR {stats['total_pnl']:>12,.2f}")
    print(f"  Total Return:             {stats['total_return_pct']:>11.2f}%")
    print(f"{'─'*70}")
    print(f"  Total Trades:             {stats['total_trades']:>11d}")
    print(f"  Win Rate:                 {stats['win_rate_pct']:>11.2f}%")
    print(f"  Profit Factor:            {pf_number(stats['profit_factor']):>11.2f}")
    print(f"  Avg Win:              INR {stats['avg_win']:>12,.2f}")
    print(f"  Avg Loss:             INR {stats['avg_loss']:>12,.2f}")
    print(f"{'─'*70}")
    print(f"  Max Drawdown:             {stats['max_drawdown_pct']:>11.2f}%")
    print(f"  Max Consec. Wins:         {stats['max_consecutive_wins']:>11d}")
    print(f"  Max Consec. Losses:       {stats['max_consecutive_losses']:>11d}")
    print(f"  Compound Level:           {stats['compound_level']:>11d}")
    print(f"{'═'*70}")

    # Annualized return
    if days > 0:
        ann_return = stats['total_return_pct'] * (252 / days)
        print(f"  Annualized Return*:       {ann_return:>11.2f}%")
        print(f"  * Projected based on {days} trading days")

    # Strategy breakdown
    if stats['total_trades'] > 0:
        print("\n  Strategy Breakdown:")
        # Count by strategy from trade history
        strat_stats = {}
        for t in stats.get("trade_history", []):
            s = t.get("strategy", "unknown")
            if s not in strat_stats:
                strat_stats[s] = {"trades": 0, "wins": 0, "pnl": 0}
            strat_stats[s]["trades"] += 1
            strat_stats[s]["pnl"] += t["pnl"]
            if t["pnl"] > 0:
                strat_stats[s]["wins"] += 1

        for s, d in strat_stats.items():
            wr = (d["wins"] / d["trades"] * 100) if d["trades"] > 0 else 0
            print(f"    {s:12s}: {d['trades']:3d} trades | "
                  f"Win: {wr:5.1f}% | PnL: INR {d['pnl']:>8.2f}")

    print(f"{'═'*70}\n")


def run_scaling_test(strategy: str = "all"):
    """Test algorithm performance across different capital levels."""
    label = "SJ ALGO" if strategy == "sj" else "ORIGINAL"
    print(f"\n{'═'*70}")
    print(f"  CAPITAL SCALING TEST — {label}")
    print(f"{'═'*70}")

    capitals = [1000, 2000, 5000, 10000]
    for cap in capitals:
        stats = run_backtest(initial_capital=cap, days=60, verbose=False,
                             strategy=strategy)
        print(f"  INR {cap:>6,} -> INR {stats['current_capital']:>10,.2f}"
              f"  ({stats['total_return_pct']:>+7.2f}%)"
              f" | {stats['total_trades']:>3d} trades"
              f" | Win: {stats['win_rate_pct']:>5.1f}%"
              f" | PF: {pf_number(stats['profit_factor']):>5.2f}"
              f" | DD: {stats['max_drawdown_pct']:>5.1f}%"
              f" | Scale: {stats['compound_level']}x")

    print(f"{'═'*70}\n")


def run_comparison():
    """Compare SJ Algo vs Original strategies side-by-side."""
    print(f"\n{'═'*70}")
    print("  SJ ALGO vs ORIGINAL — HEAD-TO-HEAD COMPARISON")
    print(f"{'═'*70}")

    symbols = ["RELIANCE", "SBIN", "TMPV", "HDFCBANK", "INFY"]

    for cap in [1000, 5000]:
        orig = run_backtest(initial_capital=cap, days=60, symbols=symbols,
                            verbose=False, strategy="all")
        sj = run_backtest(initial_capital=cap, days=60, symbols=symbols,
                          verbose=False, strategy="sj")

        print(f"\n  Capital: INR {cap:,}")
        print(f"  {'Metric':<25s} {'Original':>12s} {'SJ Algo':>12s} {'Winner':>10s}")
        print(f"  {'─'*60}")

        metrics = [
            ("Return %", orig['total_return_pct'], sj['total_return_pct'], True),
            ("Final Capital", orig['current_capital'], sj['current_capital'], True),
            ("Total Trades", orig['total_trades'], sj['total_trades'], False),
            ("Win Rate %", orig['win_rate_pct'], sj['win_rate_pct'], True),
            ("Profit Factor", pf_number(orig['profit_factor']), pf_number(sj['profit_factor']), True),
            ("Avg Win", orig['avg_win'], sj['avg_win'], True),
            ("Avg Loss", orig['avg_loss'], sj['avg_loss'], False),
            ("Max Drawdown %", orig['max_drawdown_pct'], sj['max_drawdown_pct'], False),
        ]

        for name, o_val, s_val, higher_better in metrics:
            if higher_better:
                winner = "SJ" if s_val > o_val else "ORIG" if o_val > s_val else "TIE"
            else:
                # For metrics like drawdown where lower is better
                if name == "Max Drawdown %":
                    winner = "SJ" if s_val < o_val else "ORIG" if o_val < s_val else "TIE"
                else:
                    winner = ""

            print(f"  {name:<25s} {o_val:>12.2f} {s_val:>12.2f} {winner:>10s}")

    print(f"\n{'═'*70}\n")


if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "compare"

    if mode == "compare":
        # Run both and compare
        run_comparison()
    elif mode == "sj":
        # SJ Algo only
        stats = run_backtest(initial_capital=1000, days=60,
                             symbols=["RELIANCE", "SBIN", "TMPV", "HDFCBANK", "INFY"],
                             verbose=True, strategy="sj")
        run_scaling_test(strategy="sj")
    elif mode == "original":
        # Original strategies
        stats = run_backtest(initial_capital=1000, days=60,
                             symbols=["RELIANCE", "SBIN", "TMPV", "HDFCBANK", "INFY"],
                             verbose=True, strategy="all")
        run_scaling_test(strategy="all")
    else:
        print("Usage: python backtest.py [compare|sj|original]")
        sys.exit(1)
