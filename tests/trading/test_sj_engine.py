"""The vectorised SJ engine must give exactly what the day-by-day engine gives, on clean and broken data."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import reference_sj_engine as reference

import costs
import sj_engine
import sj_swing

pytestmark = [pytest.mark.trading, pytest.mark.unit]

DEFAULT = sj_swing.SwingParams()


def rough_history(seed, stocks=12, n=460):
    """Volatile prices with everything Yahoo gets wrong: gaps, NaN fields, holiday bars, repeats, late listings."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-04", periods=n)
    shocks = np.zeros(n)
    for at in rng.choice(np.arange(60, n - 5), size=16, replace=False):      # market-wide sell-offs
        shocks[at:at + 3] = -0.035
    level = 18000 * np.cumprod(1 + rng.normal(0.0014, 0.005, n) + shocks * 0.12)
    history = {sj_swing.INDEX: pd.DataFrame({"Open": level, "High": level * 1.004, "Low": level * 0.996,
                                             "Close": level, "Volume": 1.0}, index=days)}
    for i in range(stocks):
        close = (20 + 90 * i) * np.cumprod(1 + rng.normal(0.0045, 0.022, n) + shocks * rng.uniform(0.5, 1.2))
        opens = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, 0.009, n))
        frame = pd.DataFrame({"Open": opens, "High": np.maximum(opens, close) * (1 + rng.uniform(0, 0.012, n)),
                              "Low": np.minimum(opens, close) * (1 - rng.uniform(0, 0.03, n)), "Close": close,
                              "Volume": 1e6}, index=days)
        for column in ("Open", "High", "Low", "Close"):
            frame.loc[frame.index[rng.random(n) < 0.012], column] = np.nan
        frame = frame[rng.random(n) > 0.02]                                  # days Yahoo skipped
        if i % 4 == 1:
            frame = frame.iloc[rng.integers(30, 190):]                       # a recent listing
        if i % 3 == 0:                                                       # a bar on an exchange holiday
            extra = frame.iloc[[50, 120]].copy()
            extra.index = [d + pd.Timedelta(days=1) if d.weekday() == 4 else pd.Timestamp("2021-06-05") for d in extra.index]
            frame = pd.concat([frame, extra[~extra.index.isin(frame.index)]]).sort_index()
        if i % 5 == 2:                                                       # the same day twice
            again = frame.iloc[[140, 260]] * 1.01
            frame = pd.concat([frame, again]).sort_index(kind="stable")
        history[f"S{i:02d}"] = frame
    if seed % 3 == 0:                                                        # the index lags by a session
        history[sj_swing.INDEX] = history[sj_swing.INDEX].iloc[:-1]
    return history


def rough_rules(seed):
    rng = np.random.default_rng(1000 + seed)
    pick = lambda *options: options[int(rng.integers(len(options)))]         # noqa: E731
    params = replace(
        DEFAULT, dip_lookback=pick(1, 2, 3, 5, 9), dip_threshold=-pick(0.01, 0.02, 0.04, 0.06, 0.09),
        trend_sma=pick(20, 50, 100, 200), market_sma=pick(10, 50, 100, 200), exit_sma=pick(2, 3, 5, 10),
        max_hold_days=pick(1, 2, 4, 10, 30), stop_atr=pick(0.0, 0.3, 1.0, 3.0), slots=pick(1, 2, 3, 6, 15),
        entry=pick("open", "close"), confirm_upper_half=pick(True, False, False), min_breadth=pick(1, 1, 1, 2),
        rank_by=pick("fall", "atr"),
        panic_breadth=pick(0, 2, 4), panic_slots=pick(1, 2, 5))
    run = {"capital": pick(1e5, 4e3, 3e6), "cash_yield": pick(0.0, 0.06), "cost_multiplier": pick(0.0, 1.0, 2.5),
           "start": pick(None, None, "2021-12-01")}
    return params, run


def same(a, b, path=""):
    """Exact comparison, naming the first field that differs."""
    if isinstance(a, dict):
        assert set(a) == set(b), (path, set(a) ^ set(b))
        for key in a:
            same(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, list):
        assert len(a) == len(b), (path, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    else:
        assert a == b or (a != a and b != b), (path, a, b)


@pytest.mark.parametrize("seed", range(36))
def test_identical_to_the_day_by_day_engine(seed):
    history = rough_history(seed)
    params, run = rough_rules(seed)
    old_ghosts, new_ghosts = [], []
    old = reference.backtest(history, params, ghosts=old_ghosts, **run)
    new = sj_swing.backtest(history, params, ghosts=new_ghosts, **run)
    same(old, new)
    same(old_ghosts, new_ghosts)
    light = sj_swing.measure(history, params, **run)
    for key in set(light) - {"equity", "k0"}:
        same(old[key], light[key], key)
    assert [round(v, 2) for v in light["equity"].tolist()] == old["equity_curve"]


def test_the_rough_cases_actually_trade():
    """The comparison above means nothing if the random cases rarely buy anything."""
    trades = [sj_swing.measure(rough_history(s), rough_rules(s)[0], **rough_rules(s)[1])["total_trades"] for s in range(36)]
    assert sum(trades) > 1500 and sum(t > 0 for t in trades) >= 30


@pytest.mark.parametrize("seed", range(6))
def test_random_entry_control_is_unchanged(seed):
    history = rough_history(seed)
    params = replace(DEFAULT, trend_sma=50, market_sma=50, max_hold_days=3 + seed)
    same(reference.random_entry_control(history, params, seed=seed), sj_swing.random_entry_control(history, params, seed=seed))


@pytest.mark.parametrize("seed", range(4))
def test_daily_views_agree_with_the_reference(seed):
    """The live scan and the paper book read one day at a time through these."""
    history = rough_history(seed)
    params = replace(DEFAULT, dip_threshold=-0.04, trend_sma=50, market_sma=50, panic_breadth=3)
    old, new = reference.build_panel(history, params), sj_swing.build_panel(history, params)
    for table in ("O", "H", "L", "C", "sma_trend", "sma_exit", "dip", "atr", "index_close"):
        assert np.array_equal(getattr(old, table), getattr(new, table), equal_nan=True), table
    assert np.array_equal(old.market_ok, new.market_ok) and list(old.dates) == list(new.dates)
    for k in range(len(old.dates)):
        assert reference.breadth(old, k, params) == sj_swing.breadth(new, k, params)
        assert reference.size_slots(old, k, params) == sj_swing.size_slots(new, k, params)
        assert reference.candidates(old, k, params, {"S01", "S04"}) == sj_swing.candidates(new, k, params, {"S01", "S04"})


def test_a_changed_price_is_never_served_from_the_cache():
    history = rough_history(1)
    before = sj_swing.market(history)
    assert sj_swing.market(dict(history)) is before                           # same prices, new dict
    assert sj_swing.market({s: f.copy() for s, f in history.items()}) is before   # same prices, new frames
    history["S03"].iloc[-1, history["S03"].columns.get_loc("Close")] *= 1.0001    # edited in place
    after = sj_swing.market(history)
    assert after is not before
    same(reference.backtest(history), sj_swing.backtest(history))


def test_shared_tables_cannot_be_written_to():
    panel = sj_swing.build_panel(rough_history(2), DEFAULT)
    for table in (panel.C, panel.sma_trend, panel.dip, panel.atr, panel.market_ok, panel.index_close):
        with pytest.raises(ValueError):
            table[0] = 1


def test_caches_stay_bounded():
    market = sj_engine.Market(rough_history(3), sj_swing.INDEX)
    for window in range(2, 60):
        market.sma(window)
    assert len(market._tables) <= sj_engine._MAX_TABLES
    for seed in range(20, 20 + sj_engine._MAX_MARKETS + 3):
        sj_swing.market(rough_history(seed, stocks=2, n=230))
    assert len(sj_engine._markets) <= sj_engine._MAX_MARKETS


def test_a_market_passes_through_every_entry_point():
    history = rough_history(4)
    market = sj_swing.market(history)
    same(sj_swing.backtest(history), sj_swing.backtest(market))
    same(sj_swing.stress_tests(history), sj_swing.stress_tests(market))
    same(sj_swing.random_entry_control(history), sj_swing.random_entry_control(market))
    same(sj_swing.scan(history), sj_swing.scan(market))


def test_edge_cases_are_refused_or_empty():
    history = rough_history(5)
    with pytest.raises(ValueError):
        sj_swing.backtest({s: f for s, f in history.items() if s != sj_swing.INDEX})
    with pytest.raises(ValueError):
        sj_swing.backtest(history, start="2099-01-01")
    quiet = sj_swing.backtest(history, replace(DEFAULT, dip_threshold=-0.49))
    assert quiet["total_trades"] == 0 and quiet["trade_history"] == [] and quiet["sharpe"] == 0.0
    only_index = {sj_swing.INDEX: history[sj_swing.INDEX]}
    assert sj_swing.backtest(only_index)["total_trades"] == 0
    assert sj_swing.random_entry_control(only_index)["n"] == 0


@pytest.mark.parametrize("multiplier", [0.0, 1.0, 2.5])
def test_bound_fees_equal_the_charge_model(multiplier):
    buy, sell = costs.delivery_fees(multiplier)
    for value in (0.0, -5.0, 1.0, 99.95, 6666.67, 1e5, 3.3e7, float("nan"), float("inf")):
        assert buy(value) == costs.delivery_side_charges(value, "BUY") * multiplier
        assert sell(value) == costs.delivery_side_charges(value, "SELL") * multiplier


def test_bound_fees_respect_the_gross_pnl_switch(monkeypatch):
    monkeypatch.setattr(costs.cfg, "APPLY_TRANSACTION_COSTS", False)
    buy, sell = costs.delivery_fees()
    assert buy(1e5) == sell(1e5) == 0.0
