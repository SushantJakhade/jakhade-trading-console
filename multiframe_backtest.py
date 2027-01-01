"""
Multi-Timeframe Backtesting Engine
===================================
Runs the full strategy suite across multiple timeframes (5m, 15m, 30m, 1h)
by resampling the base 5-minute NSE data. Produces a comparative report
showing which timeframe-strategy combinations perform best.

Usage:
    python multiframe_backtest.py
"""

import numpy as np
import json
from copy import deepcopy

from indicators import prepare_windows, rsi, vwap, supertrend, atr
from strategies import SignalAggregator
from risk_manager import RiskManager
from risk_analytics import pf_number
import config as cfg
from backtest import WINDOW, SessionLayout, _own_arrays, generate_nse_data


# ═══════════════════════════════════════════════════════════
# OHLCV RESAMPLER
# ═══════════════════════════════════════════════════════════
def resample_ohlcv(data: dict, factor: int) -> dict:
    """
    Resample 5-min OHLCV data to a higher timeframe.
    factor: number of 5-min candles per resampled candle
            e.g. factor=3 → 15-min, factor=6 → 30-min, factor=12 → 1-hour
    """
    if factor == 1:
        return deepcopy(data)

    opens = data["opens"]
    highs = data["highs"]
    lows = data["lows"]
    closes = data["closes"]
    volumes = data["volumes"]
    timestamps = data["timestamps"]
    cpd = data["candles_per_day"]

    n = len(closes)
    new_cpd = cpd // factor

    # We resample within each day to preserve intraday resets (VWAP etc.)
    new_opens, new_highs, new_lows, new_closes = [], [], [], []
    new_volumes, new_timestamps = [], []

    # Resample per real trading day so a short day never shifts later bars.
    layout = SessionLayout(timestamps, cpd)
    day_starts = [i for i in range(n) if layout.candle_in_day[i] == 0]
    for k, start in enumerate(day_starts):
        day_end = day_starts[k + 1] if k + 1 < len(day_starts) else n
        day_opens = opens[start:day_end]
        day_highs = highs[start:day_end]
        day_lows = lows[start:day_end]
        day_closes = closes[start:day_end]
        day_volumes = volumes[start:day_end]
        day_ts = timestamps[start:day_end]

        day_len = len(day_closes)

        for j in range(0, day_len, factor):
            chunk_end = min(j + factor, day_len)
            if chunk_end <= j:
                break

            new_opens.append(day_opens[j])
            new_highs.append(np.max(day_highs[j:chunk_end]))
            new_lows.append(np.min(day_lows[j:chunk_end]))
            new_closes.append(day_closes[chunk_end - 1])
            new_volumes.append(np.sum(day_volumes[j:chunk_end]))
            new_timestamps.append(day_ts[j])

    return {
        "symbol": data["symbol"],
        "timestamps": new_timestamps,
        "opens": np.array(new_opens),
        "highs": np.array(new_highs),
        "lows": np.array(new_lows),
        "closes": np.array(new_closes),
        "volumes": np.array(new_volumes),
        "candles_per_day": new_cpd,
    }


# ═══════════════════════════════════════════════════════════
# SINGLE-TIMEFRAME BACKTEST (isolated, no file side-effects)
# ═══════════════════════════════════════════════════════════
def _run_single_tf(all_data: dict, symbols: list, initial_capital: float,
                   tf_label: str) -> dict:
    """
    Run one backtest pass on pre-resampled data.
    Returns stats dict augmented with per-strategy breakdown.
    """
    layout = SessionLayout(all_data[symbols[0]]["timestamps"],
                           all_data[symbols[0]]["candles_per_day"])
    cpd = layout.candles_per_day
    total_candles = len(all_data[symbols[0]]["closes"])
    lookback = min(50, total_candles // 4)

    # Pre-compute indicators
    indicators = {}
    for sym in symbols:
        d = _own_arrays(all_data[sym])
        all_data[sym] = d
        c, h, l, v = d["closes"], d["highs"], d["lows"], d["volumes"]
        prepare_windows(h, l, c, WINDOW)
        indicators[sym] = {
            "rsi": rsi(c, cfg.RSI_PERIOD),
            "vwap": vwap(h, l, c, v, cpd, timestamps=d.get("timestamps")),
            "supertrend": supertrend(h, l, c, cfg.SUPERTREND_PERIOD, cfg.SUPERTREND_MULTIPLIER),
            "atr": atr(h, l, c, 14),
        }

    rm = RiskManager(initial_capital=initial_capital, state_file=None)   # in memory: no files
    agg = SignalAggregator(layout.bar_minutes)

    prev_day = -1
    equity_curve = [initial_capital]

    for i in range(lookback, total_candles):
        candle_in_day = layout.candle_in_day[i]
        current_day = layout.day_index[i]

        if current_day != prev_day:
            prev_day = current_day
            rm.new_day(all_data[symbols[0]]["timestamps"][i][:10])
            for sym in symbols:
                agg.reset_day(sym)

        for sym in symbols:
            d = all_data[sym]
            ind = indicators[sym]
            current_price = d["closes"][i]
            rm.bar_time = d["timestamps"][i]

            # Check existing positions
            exit_result = rm.update_position(sym, current_price)
            if exit_result:
                continue

            # Generate new signals
            can_open, _ = rm.can_open()
            if not can_open or sym in rm.state.positions:
                continue

            start = max(0, i + 1 - WINDOW)
            c_slice = d["closes"][start:i+1]
            h_slice = d["highs"][start:i+1]
            l_slice = d["lows"][start:i+1]
            v_slice = d["volumes"][start:i+1]
            vwap_slice = ind["vwap"][start:i+1]
            st_dir_slice = ind["supertrend"].direction[start:i+1]
            rsi_slice = ind["rsi"][start:i+1]

            signal = agg.evaluate(
                sym, i, candle_in_day,
                c_slice, h_slice, l_slice, v_slice,
                vwap_slice, st_dir_slice, rsi_slice
            )

            if signal and signal.confidence >= 0.5:
                atr_val = ind["atr"][i]
                qty = rm.calculate_quantity(current_price, signal.confidence, atr_val, stop_loss=signal.stop_loss)
                pos_value = qty * current_price
                if pos_value > rm.state.capital * cfg.MAX_POSITION_PCT:
                    qty = int(rm.state.capital * cfg.MAX_POSITION_PCT / current_price)
                if qty <= 0:
                    # open_position rejects zero; max(1, ...) also forced a
                    # 1-share trade the capital cap had just ruled out.
                    continue
                rm.open_position(signal, qty)

        # EOD close
        if layout.last_of_day[i]:
            prices = {sym: all_data[sym]["closes"][i] for sym in symbols}
            rm.force_close_all(prices)

        equity_curve.append(rm.state.capital)

    stats = rm.get_stats()

    # ── Per-strategy breakdown ──
    strat_stats = {}
    history = list(rm.state.trade_history)

    for t in history:
        s = t.get("strategy", "unknown")
        if s not in strat_stats:
            strat_stats[s] = {"trades": 0, "wins": 0, "pnl": 0.0}
        strat_stats[s]["trades"] += 1
        strat_stats[s]["pnl"] += t["pnl"]
        if t["pnl"] > 0:
            strat_stats[s]["wins"] += 1

    stats["strategy_breakdown"] = strat_stats
    stats["timeframe"] = tf_label
    stats["equity_curve"] = equity_curve

    # Max drawdown from equity curve
    peak = initial_capital
    max_dd = 0.0
    for val in equity_curve:
        if val > peak:
            peak = val
        dd = (peak - val) / peak * 100 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd
    stats["max_drawdown_pct"] = round(max_dd, 2)

    # Sharpe-like ratio (simplified daily returns)
    if len(equity_curve) > 1:
        eq = np.array(equity_curve)
        daily_rets = np.diff(eq) / eq[:-1]
        if np.std(daily_rets) > 0:
            stats["sharpe_approx"] = round(
                (np.mean(daily_rets) / np.std(daily_rets)) * np.sqrt(252 * cpd), 2
            )
        else:
            stats["sharpe_approx"] = 0.0
    else:
        stats["sharpe_approx"] = 0.0

    return stats


# ═══════════════════════════════════════════════════════════
# MULTI-TIMEFRAME ORCHESTRATOR
# ═══════════════════════════════════════════════════════════

TIMEFRAMES = {
    "5m":  1,    # Base (no resampling)
    "15m": 3,    # 3 × 5-min = 15-min
    "30m": 6,    # 6 × 5-min = 30-min
    "1h":  12,   # 12 × 5-min = 1-hour
}


def run_multiframe_backtest(initial_capital: float = 1000, days: int = 60,
                            symbols: list = None,
                            timeframes: dict = None) -> dict:
    if symbols is None:
        symbols = ["RELIANCE", "SBIN", "TMPV", "HDFCBANK", "INFY"]
    if timeframes is None:
        timeframes = TIMEFRAMES

    base_prices = {
        "RELIANCE": 2500, "TCS": 3800, "INFY": 1800,
        "HDFCBANK": 1700, "SBIN": 780, "TMPV": 290,
        "ITC": 450, "WIPRO": 480, "BAJFINANCE": 7200,
        "MARUTI": 11000, "LT": 3500,
    }

    print(f"\n{'═'*78}")
    print("  MULTI-TIMEFRAME BACKTEST")
    print(f"  Timeframes: {', '.join(timeframes.keys())}")
    print(f"  Symbols:    {', '.join(symbols)}")
    print(f"  Capital:    INR {initial_capital:,.0f}  |  Days: {days}")
    print("  Strategies: ORB + VWAP/SuperTrend + RSI Divergence")
    print(f"{'═'*78}\n")

    # ── Generate base 5-min data once ──
    base_data = {}
    for idx, sym in enumerate(symbols):
        bp = base_prices.get(sym, 1000)
        base_data[sym] = generate_nse_data(sym, bp, days=days, seed=42 + idx * 7)

    results = {}

    for tf_label, factor in timeframes.items():
        print(f"  ▶ Running {tf_label} backtest ...", end="", flush=True)

        # Resample data for this timeframe
        tf_data = {}
        for sym in symbols:
            tf_data[sym] = resample_ohlcv(base_data[sym], factor)

        stats = _run_single_tf(tf_data, symbols, initial_capital, tf_label)
        results[tf_label] = stats

        print(f"  ✓  {stats['total_trades']:>3d} trades  "
              f"|  Return: {stats['total_return_pct']:>+8.2f}%  "
              f"|  Win: {stats['win_rate_pct']:>5.1f}%  "
              f"|  PF: {pf_number(stats['profit_factor']):>5.2f}  "
              f"|  DD: {stats['max_drawdown_pct']:>5.1f}%  "
              f"|  Sharpe: {stats['sharpe_approx']:>5.2f}")

    # ── COMPARATIVE REPORT ──
    _print_multiframe_report(results, initial_capital, days)

    return results


# ═══════════════════════════════════════════════════════════
# REPORTING
# ═══════════════════════════════════════════════════════════

def _print_multiframe_report(results: dict, initial_capital: float, days: int):
    print(f"\n{'═'*78}")
    print("  MULTI-TIMEFRAME PERFORMANCE COMPARISON")
    print(f"{'═'*78}")

    # Header
    print(f"\n  {'TF':<6} {'Capital':>12} {'Return':>9} {'Trades':>7} "
          f"{'WinRate':>8} {'PF':>7} {'AvgWin':>10} {'AvgLoss':>10} "
          f"{'MaxDD':>7} {'Sharpe':>7}")
    print(f"  {'─'*6} {'─'*12} {'─'*9} {'─'*7} {'─'*8} {'─'*7} "
          f"{'─'*10} {'─'*10} {'─'*7} {'─'*7}")

    for tf, s in results.items():
        print(f"  {tf:<6} "
              f"INR{s['current_capital']:>9,.2f} "
              f"{s['total_return_pct']:>+8.2f}% "
              f"{s['total_trades']:>7d} "
              f"{s['win_rate_pct']:>7.1f}% "
              f"{pf_number(s['profit_factor']):>7.2f} "
              f"INR{s['avg_win']:>7,.2f} "
              f"INR{s['avg_loss']:>7,.2f} "
              f"{s['max_drawdown_pct']:>6.1f}% "
              f"{s['sharpe_approx']:>7.2f}")

    # ── Strategy Breakdown per Timeframe ──
    print(f"\n{'─'*78}")
    print("  STRATEGY BREAKDOWN BY TIMEFRAME")
    print(f"{'─'*78}")

    all_strats = set()
    for s in results.values():
        all_strats.update(s.get("strategy_breakdown", {}).keys())
    all_strats = sorted(all_strats)

    for strat in all_strats:
        print(f"\n    ┌─ {strat} {'─'*(70-len(strat))}")
        print(f"    │ {'TF':<6} {'Trades':>7} {'Wins':>6} {'WinRate':>8} {'P&L':>12}")
        print(f"    │ {'─'*6} {'─'*7} {'─'*6} {'─'*8} {'─'*12}")

        for tf, s in results.items():
            sb = s.get("strategy_breakdown", {}).get(strat, None)
            if sb and sb["trades"] > 0:
                wr = sb["wins"] / sb["trades"] * 100
                pnl_str = f"INR {sb['pnl']:>+9.2f}"
                print(f"    │ {tf:<6} {sb['trades']:>7d} {sb['wins']:>6d} "
                      f"{wr:>7.1f}% {pnl_str:>12s}")
            else:
                print(f"    │ {tf:<6}       0      -        -            -")
        print(f"    └{'─'*73}")

    # ── Best Timeframe ──
    print(f"\n{'─'*78}")
    print("  BEST TIMEFRAME ANALYSIS")
    print(f"{'─'*78}")

    # By return
    best_return_tf = max(results, key=lambda t: results[t]["total_return_pct"])
    best_win_tf = max(results, key=lambda t: results[t]["win_rate_pct"])
    best_pf_tf = max(results, key=lambda t: pf_number(results[t]["profit_factor"]))
    best_sharpe_tf = max(results, key=lambda t: results[t]["sharpe_approx"])
    lowest_dd_tf = min(results, key=lambda t: results[t]["max_drawdown_pct"])

    print(f"    Best Return:        {best_return_tf:>5s}  "
          f"({results[best_return_tf]['total_return_pct']:+.2f}%)")
    print(f"    Best Win Rate:      {best_win_tf:>5s}  "
          f"({results[best_win_tf]['win_rate_pct']:.1f}%)")
    print(f"    Best Profit Factor: {best_pf_tf:>5s}  "
          f"({pf_number(results[best_pf_tf]['profit_factor']):.2f})")
    print(f"    Best Sharpe:        {best_sharpe_tf:>5s}  "
          f"({results[best_sharpe_tf]['sharpe_approx']:.2f})")
    print(f"    Lowest Drawdown:    {lowest_dd_tf:>5s}  "
          f"({results[lowest_dd_tf]['max_drawdown_pct']:.1f}%)")

    # Per-strategy best TF
    print("\n    Per-Strategy Best Timeframe:")
    for strat in all_strats:
        best_tf = None
        best_pnl = -float('inf')
        for tf, s in results.items():
            sb = s.get("strategy_breakdown", {}).get(strat, {})
            pnl = sb.get("pnl", -float('inf'))
            if pnl > best_pnl:
                best_pnl = pnl
                best_tf = tf
        if best_tf:
            print(f"      {strat:12s} → {best_tf:>5s}  (P&L: INR {best_pnl:>+.2f})")

    # ── Annualized projections ──
    if days > 0:
        print(f"\n{'─'*78}")
        print(f"  ANNUALIZED RETURN PROJECTIONS (based on {days} days)")
        print(f"{'─'*78}")
        for tf, s in results.items():
            ann = s['total_return_pct'] * (252 / days)
            print(f"    {tf:<6} → {ann:>+9.2f}% annualized")

    print(f"\n{'═'*78}\n")


# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    results = run_multiframe_backtest(
        initial_capital=1000,
        days=60,
        symbols=["RELIANCE", "SBIN", "TMPV", "HDFCBANK", "INFY"],
    )

    # Save results to JSON
    output = {}
    for tf, stats in results.items():
        s = {k: v for k, v in stats.items() if k != "equity_curve"}
        output[tf] = s

    from paths import data_path
    with open(data_path("multiframe_results.json"), "w") as f:
        json.dump(output, f, indent=2, default=str)

    print("  Results saved to multiframe_results.json")
