"""The rules mean the same thing at any price, on any bar length, and without volume.

Three ways they did not: prices were rounded to two decimals, a 4 to 10% step on a coin below a dollar;
the opening range counted every bar as five minutes; and missing volume passed as a volume surge.
"""

import math

import numpy as np
import pytest

import dashboard
from backtest import WINDOW, SessionLayout, generate_nse_data
from indicators import price_text, round_price, rsi, supertrend, volume_ratio, vwap
from paper_trader import PaperTradingEngine
from sj_algo import SJAlgo
from strategies import ORBStrategy, Side, SignalAggregator

pytestmark = [pytest.mark.trading, pytest.mark.unit]


@pytest.mark.parametrize("price, rounded", [(2500.126, 2500.13), (10.004, 10.0), (5.123456, 5.1235), (0.1332178, 0.13322),
                                            (0.0000123456, 0.000012346), (-0.1332178, -0.13322), (0, 0.0)])
def test_prices_keep_the_digits_that_matter(price, rounded):
    assert round_price(price) == rounded and round_price(np.float64(price)) == rounded


def test_odd_prices_pass_through():
    assert math.isnan(round_price(float("nan"))) and round_price(float("inf")) == math.inf
    assert [price_text(p) for p in (2500.126, 0.1332178, 12.5)] == ["2500", "0.13322", "12.5"]


def signals_of(data, scale):
    """Every signal of every strategy over a price history multiplied by `scale`."""
    o, h, l, c = (data[k] * scale for k in ("opens", "highs", "lows", "closes"))
    v, day = data["volumes"], 75
    lines = vwap(h, l, c, v, day), supertrend(h, l, c).direction, rsi(c)
    everyone, sj, found = SignalAggregator(), SJAlgo(), []
    for i in range(60, len(c)):
        if i % day == 0:
            everyone.reset_day("X")
        window = slice(max(0, i + 1 - WINDOW), i + 1)
        parts = [line[window] for line in lines]
        found += everyone.evaluate_all("X", i, i % day, c[window], h[window], l[window], v[window], *parts)
        extra = sj.evaluate("X", i, i % day, day, 100_000, o[window], c[window], h[window], l[window], v[window], *parts)
        found += [extra] if extra else []
    return found


def test_the_rules_do_not_depend_on_the_size_of_the_price():
    data = generate_nse_data("X", 2500.0, days=60, seed=11)
    shares, coins = signals_of(data, 1.0), signals_of(data, 0.0001)
    assert len({s.strategy for s in shares}) >= 6 and len(shares) > 100
    assert [(s.strategy, s.side, s.candle_index) for s in shares] == [(s.strategy, s.side, s.candle_index) for s in coins]
    for share, coin in zip(shares, coins):
        for level in ("stop_loss", "target_1", "target_2"):
            assert getattr(coin, level) / coin.entry_price == pytest.approx(getattr(share, level) / share.entry_price, abs=2e-4)
        below, above = (coin.stop_loss, coin.target_1) if coin.side is Side.LONG else (coin.target_1, coin.stop_loss)
        assert below < coin.entry_price < above


def test_day_change_is_measured_from_yesterdays_close():
    stamps = ["2026-12-23 15:00", "2026-12-23 15:15", "2026-12-24 09:15", "2026-12-24 09:30"]
    window = {"closes": np.array([100.0, 102.0, 101.0, 104.04]), "timestamps": stamps, "candles_per_day": 25, "last_price": 104.04}
    assert dashboard._previous_close(window) == 102.0
    assert dashboard._previous_close({**window, "timestamps": stamps[2:], "closes": window["closes"][2:]}) == 101.0      # only today
    assert dashboard._previous_close({}) == 0.0


def clock(minutes):
    return f"{9 + (15 + minutes) // 60:02d}:{(15 + minutes) % 60:02d}"


@pytest.mark.parametrize("bar, range_ends, last_entry", [(5, 15, 120), (15, 15, 120), (30, 30, 120), (60, 60, 120)])
def test_the_opening_range_is_counted_in_minutes(bar, range_ends, last_entry):
    entries = []
    for breakout in range(0, 375, bar):   # the price leaves its 99 to 101 range in the bar that opens `breakout` minutes in
        orb = ORBStrategy(bar)
        orb.reset_day("X")
        for i in range(375 // bar):
            high, close = (103, 102.5) if i * bar == breakout else (101, 100)
            signal = orb.update("X", i, high, 99, close, 5000, 1000, i)
            if signal:
                assert signal.side is Side.LONG and i * bar == breakout
                entries.append(breakout)
    assert (min(entries), max(entries)) == (range_ends, last_entry)


@pytest.mark.parametrize("bar", [5, 15, 30, 60])
def test_the_bar_length_is_read_from_the_timestamps(bar):
    stamps = [f"2026-12-{day:02d} {clock(m)}" for day in (21, 22, 23) for m in range(0, 375, bar)]
    assert SessionLayout(stamps, 25).bar_minutes == bar
    assert SessionLayout(stamps[:3] + stamps[5:] + ["2026-12-23 15:29"], 25).bar_minutes == bar      # a gap, and a stray last bar


def test_without_a_clock_bars_count_as_five_minutes():
    assert SessionLayout([f"2026-12-{day:02d}" for day in range(1, 20)], 25).bar_minutes == 5         # daily bars
    assert SessionLayout([], 25).bar_minutes == 5


def test_the_paper_engine_tells_the_strategies_its_bar_length():
    assert [PaperTradingEngine(symbols=["SBIN"], timeframe=t).agg.orb.bar_minutes for t in ("5m", "15m", "1h")] == [5, 15, 60]


def test_missing_volume_is_not_a_volume_surge():
    assert volume_ratio(np.zeros(30)) == 1.0 and volume_ratio(np.array([0.0] * 29 + [500.0])) == 1.0
    assert volume_ratio(np.array([100.0] * 29 + [250.0])) == 2.5 and volume_ratio(np.ones(5)) == 1.0
    index = generate_nse_data("X", 25000.0, days=60, seed=5)
    assert any(s.strategy.value == "MOM_BRK" for s in signals_of(index, 1.0))
    index["volumes"] = np.zeros(len(index["closes"]))
    needs_volume = {"ORB", "BB_SQZ", "MACD_X", "MOM_BRK"}
    assert not [s for s in signals_of(index, 1.0) if s.strategy.value in needs_volume]


def test_the_strategy_lab_shows_the_levels_the_strategies_use(monkeypatch):
    shown = {rule["id"]: rule["levels"] for rule in dashboard._strategy_rules()}
    assert tuple(shown) == dashboard._STRATEGY_IDS
    checked = set()
    for s in signals_of(generate_nse_data("X", 2500.0, days=60, seed=11), 1.0):
        if s.strategy.value in shown and s.strategy.value != "SJ_ALGO":
            used = [abs(level / s.entry_price - 1) * 100 for level in (s.stop_loss, s.target_1, s.target_2)]
            assert used == pytest.approx([float(level.rstrip("%")) for level in shown[s.strategy.value]], abs=0.01), s.strategy
            checked.add(s.strategy.value)
    assert len(checked) >= 6
    monkeypatch.setattr(dashboard.cfg, "MACD_STOP_LOSS_PCT", 0.0175)
    assert next(r for r in dashboard._strategy_rules() if r["id"] == "MACD_X")["levels"][0] == "1.75%"
