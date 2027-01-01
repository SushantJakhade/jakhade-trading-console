"""The portfolio optimizer and the direction shown per timeframe."""

import numpy as np
import pandas as pd
import pytest

import market_data
import optimizer
import paper_trader

pytestmark = [pytest.mark.trading, pytest.mark.unit]


@pytest.mark.parametrize("n", [2, 4, 7])
def test_no_random_mix_beats_the_exact_answers(n):
    rng = np.random.default_rng(n)
    returns = rng.normal(0, .01, (400, 2)) @ rng.normal(0, 1, (2, n)) + rng.normal(0.0005, .012, (400, n))
    best = optimizer.efficient_frontier(returns, risk_free_rate=0.05)
    mean, cov = returns.mean(axis=0) * 252, np.cov(returns.T) * 252
    mixes = rng.dirichlet(np.ones(n) * .6, 40000)
    risk = np.sqrt(np.einsum("ij,jk,ik->i", mixes, cov, mixes))
    assert best["min_variance"]["volatility"] <= risk.min() * 100 + .01
    assert best["max_sharpe"]["sharpe"] >= ((mixes @ mean - .05) / risk).max() - .002
    for key in ("min_variance", "balanced", "max_sharpe"):
        weights = np.array(best[key]["weights"])
        assert (weights >= 0).all() and weights.sum() == pytest.approx(1, abs=1e-3)
    line = best["frontier_points"]
    for gain, vol in zip(mixes[:2000] @ mean * 100, risk[:2000] * 100):
        assert vol >= np.interp(gain, [p["return"] for p in line], [p["volatility"] for p in line]) - .05


def test_falling_and_identical_series_still_give_an_answer():
    falling = np.random.default_rng(1).normal(-0.002, .01, (300, 3))
    assert optimizer.efficient_frontier(falling)["max_sharpe"]["sharpe"] < 0
    twin = np.column_stack([falling[:, 0], falling[:, 0]])
    assert sum(optimizer.efficient_frontier(twin)["min_variance"]["weights"]) == pytest.approx(1, abs=1e-3)


def test_prices_are_matched_by_date_and_valued_in_rupees(monkeypatch):
    every_day = pd.date_range("2026-01-01", periods=120, freq="D")
    path = pd.Series(100 * np.cumprod(1 + np.random.default_rng(2).normal(0, .02, 120)), index=every_day)

    class Ticker:
        def __init__(self, name):
            self.name = name

        def history(self, **kwargs):
            if self.name == "USDINR=X":
                return pd.DataFrame({"Close": [90.0]}, index=every_day[-1:].tz_localize("UTC"))
            days = path[path.index.dayofweek < 5].tz_localize("Asia/Kolkata") if self.name.endswith(".NS") else path.tz_localize("UTC")
            return pd.DataFrame({"Close": days})

    monkeypatch.setattr(market_data, "_cache", {})
    monkeypatch.setattr("yfinance.Ticker", Ticker)
    found = optimizer.get_returns_data(["SBIN", "BTC-USD"])
    # The same prices on the same days: lined up by row instead, the coin's weekends shift them apart.
    assert np.allclose(found["returns"][:, 0], found["returns"][:, 1])
    assert found["prices"]["BTC-USD"] == pytest.approx(path.iloc[-1] * 90)
    bought = optimizer.optimal_allocation(1000, {"SBIN": .5, "BTC-USD": .5}, {"SBIN": 300, "BTC-USD": 4e6})
    assert {row["symbol"]: row["shares"] for row in bought["allocations"]} == {"SBIN": 1, "BTC-USD": 0.000125}


def test_optimizer_refuses_bad_input(admin_client):
    for body in ({"symbols": ["SBIN"]}, {"symbols": "SBIN"}, {"symbols": [f"S{i}" for i in range(16)]}, {"capital": "x"}, {"risk_tolerance": "yolo"}):
        assert admin_client.post("/api/optimizer/run", json=body).status_code == 400, body


@pytest.mark.parametrize("symbol, ticker, market", [("V", "V", "US"), ("MU", "MU", "US"), ("SBIN", "SBIN.NS", "NSE"),
                                                    ("BAJAJ-AUTO", "BAJAJ-AUTO.NS", "NSE"), ("DOGE-USD", "DOGE-USD", "CRYPTO"),
                                                    ("BRK-B", "BRK-B", "US"), ("^NSEI", "^NSEI", "NSE"), ("^GSPC", "^GSPC", "US")])
def test_the_engine_asks_yahoo_for_the_right_listing(symbol, ticker, market):
    assert paper_trader.market_type_for(symbol).value == market and paper_trader.yf_symbol(symbol) == ticker


@pytest.mark.parametrize("drift, signal, summary", [(-0.004, "BEARISH", "CLEAR DOWN"), (0.004, "BULLISH", "CLEAR UP")])
def test_a_falling_price_is_not_bullish(admin_client, monkeypatch, drift, signal, summary):
    # A slide that speeds up: RSI near zero and the price at its lower band used to read as "STRONG BUY".
    steps = drift * np.linspace(.2, 1, 120) + np.random.default_rng(3).normal(0, .0005, 120)
    close = 1000 * np.cumprod(1 + steps)
    bars = pd.DataFrame({"Open": close, "High": close * 1.002, "Low": close * .998, "Close": close, "Volume": 1000.0},
                        index=pd.date_range("2026-10-01 09:15", periods=120, freq="h", tz="Asia/Kolkata"))
    monkeypatch.setattr("yfinance.Ticker", lambda name: type("T", (), {"history": lambda self, **k: bars})())
    answer = admin_client.get("/api/multiframe/SBIN").get_json()
    assert answer["confluence"] == summary and {t["signal"] for t in answer["timeframes"]} == {signal}
