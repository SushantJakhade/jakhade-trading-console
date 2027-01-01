"""
Reproduce the SJ v2 daily-bar research on fresh data.

    python sj_research.py                     # backtest, stress tests, controls
    python sj_research.py --grid              # + dip-threshold walk-forward
    python sj_research.py --replicate         # the rules on years and a market that never shaped them
    python sj_research.py --capital 1000000   # a larger book (fixed costs matter less)

Downloads 10 years of daily bars for the SJ universe and NIFTY 50 through
sj_swing.load_history (cached for a day in .cache/sj_swing) and prints
plain-text tables. It writes nothing else. The SJ v1 intraday study is
summarised in sj_swing.RESEARCH_SNAPSHOT.
"""

import argparse
import math
from dataclasses import replace

import numpy as np
import pandas as pd

import config as cfg
import sj_engine
import sj_swing

# The rules were chosen on data from October 2016, whose first possible trade
# was on 17 August 2017. Everything before that day is unseen.
UNSEEN = ("2007-09-17", "2017-08-17")
US_WINDOWS = (("1998-01-01", "2008-01-01"), ("2007-01-01", "2017-10-01"), ("2016-12-01", "2100-01-01"))
US_STOCKS = """AAPL MSFT AMZN GOOGL META NVDA TSLA BRK-B JPM JNJ V PG UNH HD MA BAC DIS ADBE CRM NFLX XOM CVX PFE KO
PEP ABT TMO COST AVGO CSCO ACN MCD NKE WMT DHR TXN NEE LIN MDT UNP PM HON BMY QCOM LOW ORCL AMGN UPS IBM CAT GS RTX
SBUX INTC AMD BLK INTU ISRG GILD MMM GE BA DE LMT SPGI AXP BKNG TGT CVS MO SYK ZTS CB SO DUK USB PNC TJX SCHW C CI
ELV CL ADP MDLZ FIS EQIX APD ICE ITW EMR SHW NSC GD FDX PSA ETN COF MET F GM KMI OXY SLB EOG FCX NEM AIG ALL TRV WFC
MS DOW DD EXC AEP D""".split()


def print_row(label: str, r: dict):
    print(f"  {label:30s} CAGR {r['cagr_pct']:6.2f}%  Sharpe {r['sharpe']:5.2f}  MaxDD {r['max_drawdown_pct']:6.2f}%  "
          f"win {r['win_rate_pct']:5.1f}%  avg {r['avg_trade_pct']:+.3f}%  n {r['total_trades']:5d}  t {r['t_stat']:5.2f}")


def daily_returns(result: dict) -> pd.Series:
    eq = pd.Series(result["equity_curve"], index=pd.to_datetime(result["equity_dates"]))
    return eq.pct_change().dropna()


def annualised(ret: pd.Series) -> tuple:
    if ret.empty or ret.std() == 0:
        return 0.0, 0.0
    sharpe = ret.mean() / ret.std() * math.sqrt(sj_swing.TRADING_DAYS)
    cagr = (1 + ret).prod() ** (sj_swing.TRADING_DAYS / len(ret)) - 1
    return round(float(cagr * 100), 2), round(float(sharpe), 2)


def threshold_walk_forward(history: dict, capital: float, first_test_year: int = 2019):
    """Each year, trade the threshold/slots pair with the best Sharpe on earlier years only."""
    base = sj_swing.SwingParams()
    grid = [(th, slots) for th in (-0.05, -0.06, -0.07, -0.08, -0.09, -0.10, -0.12) for slots in (10, 15)]
    returns = {}
    print(f"\nThreshold grid (Rs {capital:,.0f}, full costs, no cash yield):")
    for th, slots in grid:
        r = sj_swing.backtest(history, replace(base, dip_threshold=th, slots=slots), capital=capital)
        returns[(th, slots)] = daily_returns(r)
        print_row(f"dip {th * 100:.0f}%, {slots} slots", r)

    years = sorted({d.year for d in next(iter(returns.values())).index if d.year >= first_test_year})
    oos, default_key = [], (base.dip_threshold, base.slots)
    print("\nWalk-forward picks (chosen on earlier years only):")
    for year in years:
        def past_sharpe(key):
            past = returns[key][returns[key].index.year < year]
            return past.mean() / past.std() if len(past) > 20 and past.std() > 0 else -np.inf
        pick = max(grid, key=past_sharpe)
        this_year = returns[pick][returns[pick].index.year == year]
        oos.append(this_year)
        print(f"  {year}: dip {pick[0] * 100:.0f}%, {pick[1]} slots -> {((1 + this_year).prod() - 1) * 100:+.2f}%")
    cagr, sharpe = annualised(pd.concat(oos))
    print(f"  Out-of-sample: CAGR {cagr}%  Sharpe {sharpe}")
    if default_key in returns:
        fixed = returns[default_key][returns[default_key].index.year >= first_test_year]
        cagr, sharpe = annualised(fixed)
        print(f"  Fixed default (dip {default_key[0] * 100:.0f}%, {default_key[1]} slots), same years: CAGR {cagr}%  Sharpe {sharpe}")


def window(history: dict, start: str, end: str) -> dict:
    """The stocks with at least a year of bars in [start, end)."""
    cut = {s: df[(df.index >= start) & (df.index < end)] for s, df in history.items()}
    return {s: df for s, df in cut.items() if len(df) > 260}


def edge_by_breadth(market, params) -> str:
    """Average gross return of every signal, grouped by how many stocks qualified that day."""
    signals = sj_engine.find_signals(market, params, 201, market.n - 1)
    paths = sj_engine.follow(market, signals.k, signals.col, params)
    done = paths.filled & (paths.reason != sj_engine.OPEN)
    returns, crowd = (paths.exit_px / paths.entry_px - 1)[done] * 100, signals.breadth[signals.k][done]
    parts = []
    for low, high in ((1, 2), (3, 7), (8, 15), (16, 10 ** 6)):
        group = returns[(crowd >= low) & (crowd <= high)]
        if len(group) > 5:
            t = group.mean() / (group.std(ddof=1) / math.sqrt(len(group)))
            parts.append(f"{low}{'+' if high > 1000 else f'-{high}'}: {group.mean():+.2f}% (n {len(group)}, t {t:.1f})")
    return "  ".join(parts)


def ranking_against_chance(market, params, capital: float, draws: int = 300) -> str:
    """Where a ranking rule lands among random ones when there are more dips than slots."""
    rng, found = np.random.default_rng(0), sj_engine.find_signals(market, params, 201, market.n - 1)
    fees, results = sj_swing.delivery_fees(), []

    def cagr(order):
        s = sj_engine.Signals(found.k[order], found.col[order], found.dip[order], found.depth[order], found.breadth)
        sim = sj_engine.walk(market, s, sj_engine.follow(market, s.k, s.col, params), params, 201, capital, 1.0,
                             *fees, sj_swing.MIN_FILL)
        return ((sim.equity[-1] / sim.equity[0]) ** (sj_swing.TRADING_DAYS / len(sim.equity)) - 1) * 100
    results = np.array([cagr(np.lexsort((rng.random(len(found.k)), found.k))) for _ in range(draws)])
    parts = [f"random {results.mean():.2f}% a year"]
    for label, key in (("biggest % fall", found.dip), ("biggest fall in ATRs", found.depth)):
        value = cagr(np.lexsort((key, found.k)))
        parts.append(f"{label} {value:.2f}% (beats {(results < value).mean():.0%} of {draws})")
    return "  |  ".join(parts)


def replicate(capital: float):
    """The rules, unchanged, where they were never tuned: earlier Indian years and US large caps."""
    base = sj_swing.SwingParams()
    print("\nDownloading every year Yahoo has for the universe ...")
    everything = sj_swing._download([*cfg.SJ_SWING_UNIVERSE, sj_swing.INDEX], "max")
    india = window(everything, *UNSEEN)
    market = sj_swing.market(india)
    print(f"\nNSE before the design window: {market.m} of today's stocks, {market.date_strings[201]} to {market.date_strings[-1]}")
    print_row("rules of Nov 2026 (ATR rank)", sj_swing.backtest(market, replace(base, rank_by="atr"), capital=capital))
    print_row("rules today", sj_swing.backtest(market, base, capital=capital))
    control = sj_swing.random_entry_control(market, base)
    print(f"  random entry days: {control['avg_trade_pct']:+.3f}% a trade (n {control['n']})")
    print("  gross, by stocks qualifying together:  " + edge_by_breadth(market, base))

    whole = sj_swing.market(window(everything, UNSEEN[0], "2100-01-01"))
    print(f"\nWhich dips to buy first, {whole.date_strings[201][:4]} to {whole.date_strings[-1][:4]}:")
    print("  " + ranking_against_chance(whole, base, capital))

    import yfinance as yf
    raw = yf.download([*US_STOCKS, "^GSPC"], period="max", interval="1d", group_by="ticker", auto_adjust=True,
                      threads=True, progress=False)
    us = {}
    for ticker in [*US_STOCKS, "^GSPC"]:
        frame = raw[ticker][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        frame.index = pd.to_datetime(frame.index.strftime("%Y-%m-%d"))
        us[sj_swing.INDEX if ticker == "^GSPC" else ticker] = frame
    print("\nUS large caps, S&P 500 as the market filter, Indian delivery charges on 10 lakh:")
    for start, end in US_WINDOWS:
        market = sj_swing.market(window(us, start, end))
        r = sj_swing.backtest(market, base, capital=1e6)
        print_row(f"{r['start'][:7]} to {r['end'][:7]}, {market.m} stocks", r)
        print(f"    random entry days {sj_swing.random_entry_control(market, base)['avg_trade_pct']:+.3f}% a trade")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capital", type=float, default=cfg.SJ_SWING_CAPITAL)
    parser.add_argument("--grid", action="store_true", help="also run the dip-threshold walk-forward")
    parser.add_argument("--replicate", action="store_true",
                        help="run the rules on 2008-2017 and on US stocks, which never shaped them")
    parser.add_argument("--refresh", action="store_true", help="re-download history even if cached")
    args = parser.parse_args()

    history = sj_swing.completed_only(sj_swing.load_history(force=args.refresh))
    stocks = [s for s in history if s != sj_swing.INDEX]
    start = min(df.index[0] for df in history.values()).date()
    end = max(df.index[-1] for df in history.values()).date()
    print(f"SJ v2 research — {len(stocks)} stocks + NIFTY 50, {start} to {end}, Rs {args.capital:,.0f}")
    base = sj_swing.SwingParams()
    print(f"Rules: {base}")

    r = sj_swing.backtest(history, base, capital=args.capital)
    bench = r["benchmark"]
    print(f"\nBacktest {r['start']} to {r['end']}:")
    print_row("SJ v2", r)
    print(f"  {'NIFTY 50 (price index)':30s} CAGR {bench['cagr_pct']:6.2f}%  Sharpe {bench['sharpe']:5.2f}  "
          f"MaxDD {bench['max_drawdown_pct']:6.2f}%")
    print(f"  exposure {r['exposure_pct']}%  trades/yr {r['trades_per_year']}  hold {r['avg_hold_days']}d  "
          f"charges Rs {r['total_charges']:,.0f}  exits {r['exit_reasons']}")
    print(f"  yearly: {r['yearly_returns_pct']}")

    print("\nStress tests:")
    for row in sj_swing.stress_tests(history, base, args.capital):
        print_row(row["label"], row)

    control = sj_swing.random_entry_control(history, base)
    print(f"\nRandom entry days, same filters and exits: n {control['n']}  avg {control['avg_trade_pct']:+.3f}%  "
          f"win {control['win_rate_pct']}%  (SJ v2: avg {r['avg_trade_pct']:+.3f}%)")

    print("\nUniverse split:")
    for label, members in (("NIFTY 50", cfg.SJ_SWING_LARGE_CAPS), ("Midcaps", cfg.SJ_SWING_MIDCAPS)):
        part = {s: history[s] for s in members if s in history}
        part[sj_swing.INDEX] = history[sj_swing.INDEX]
        print_row(label, sj_swing.backtest(part, base, capital=args.capital))

    if args.grid:
        threshold_walk_forward(history, args.capital)
    if args.replicate:
        replicate(args.capital)


if __name__ == "__main__":
    main()
