"""Deterministic synthetic market data for the QA suites."""

import numpy as np
import pandas as pd


def ohlcv(n=400, start="2022-01-03", seed=0, drift=0.0006, vol=0.018, base=100.0):
    """Deterministic daily OHLCV random walk on business days."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    rets[0] = 0.0
    close = base * np.cumprod(1 + rets)
    opens = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, vol / 4, n))
    high = np.maximum(opens, close) * (1 + np.abs(rng.normal(0, vol / 3, n)))
    low = np.minimum(opens, close) * (1 - np.abs(rng.normal(0, vol / 3, n)))
    volume = rng.integers(200_000, 2_000_000, n).astype(float)
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"Open": opens, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx)


def swing_history(symbols=8, n=600, seed=7):
    """NIFTY 50 index plus `symbols` stocks, in the shape sj_swing.backtest expects."""
    import sj_swing

    hist = {sj_swing.INDEX: ohlcv(n, seed=seed, drift=0.0005, vol=0.01, base=18000)}
    for i in range(symbols):
        hist[f"STK{i:02d}"] = ohlcv(n, seed=seed + 100 + i, drift=0.0008, vol=0.022, base=50 + 40 * i)
    return hist
