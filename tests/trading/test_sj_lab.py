"""The SJ Lab's map: every cell is the backtest it claims to be, and its reading is arithmetic, not opinion."""

from dataclasses import asdict, replace

import numpy as np
import pytest
from test_sj_engine import rough_history

import honesty
import sj_lab
import sj_swing

pytestmark = [pytest.mark.trading, pytest.mark.unit]

BASE = replace(sj_swing.SwingParams(), trend_sma=50, market_sma=50, dip_threshold=-0.05, panic_breadth=4)


@pytest.fixture(scope="module")
def history():
    return rough_history(4)


@pytest.fixture(scope="module")
def result(history):
    return sj_lab.explore(history, "dip_threshold", "max_hold_days", BASE)


def test_every_cell_is_the_backtest_of_those_rules(history, result):
    xs, ys = result["x"]["values"], result["y"]["values"]
    assert len(result["cells"]) == len(ys) and all(len(row) == len(xs) for row in result["cells"])
    traded = 0
    for r, hold in enumerate(ys):
        for c, dip in enumerate(xs):
            alone = sj_swing.backtest(history, replace(BASE, dip_threshold=dip, max_hold_days=hold))
            cell = result["cells"][r][c]["all"]
            assert (cell["sharpe"], cell["cagr_pct"], cell["max_drawdown_pct"], cell["trades"]) == (
                alone["sharpe"], alone["cagr_pct"], alone["max_drawdown_pct"], alone["total_trades"]), (dip, hold)
            traded += cell["trades"]
    assert traded > 500          # a map of empty backtests would prove nothing


def test_the_halves_split_the_same_trades_and_days(result):
    for row in result["cells"]:
        for cell in row:
            assert cell["first"]["trades"] + cell["second"]["trades"] == cell["all"]["trades"]
            assert cell["all"]["max_drawdown_pct"] >= max(cell["first"]["max_drawdown_pct"], cell["second"]["max_drawdown_pct"])
    window = result["window"]
    assert window["start"] < window["split"] < window["end"]


def test_the_current_rule_is_marked_even_between_the_usual_steps(history):
    odd = replace(BASE, dip_threshold=-0.055, max_hold_days=9)
    result = sj_lab.explore(history, "dip_threshold", "max_hold_days", odd)
    row, col = result["now"]["row"], result["now"]["col"]
    assert (result["x"]["values"][col], result["y"]["values"][row]) == (-0.055, 9)
    assert result["reading"]["sharpe"] == result["cells"][row][col]["all"]["sharpe"]


def test_long_averages_start_every_cell_on_the_same_day(history):
    result = sj_lab.explore(history, "trend_sma", "slots", BASE)
    longest = max(result["x"]["values"])
    assert result["window"]["start"] == sj_swing.market(history).date_strings[longest + 1]
    row = result["y"]["values"].index(BASE.slots)
    for c, days in enumerate(result["x"]["values"]):
        alone = sj_swing.backtest(history, replace(BASE, trend_sma=days), start=result["window"]["start"])
        assert result["cells"][row][c]["all"]["cagr_pct"] == alone["cagr_pct"], days


def test_the_reading_follows_from_the_map(result):
    reading = result["reading"]
    table = np.array([[cell["all"]["sharpe"] for cell in row] for row in result["cells"]])
    r, c = result["now"]["row"], result["now"]["col"]
    assert reading["rank"] == int((table > table[r, c]).sum()) + 1 and reading["of"] == table.size
    near = [table[i, j] for i in range(max(r - 1, 0), min(r + 2, table.shape[0]))
            for j in range(max(c - 1, 0), min(c + 2, table.shape[1])) if (i, j) != (r, c)]
    assert reading["neighbours_sharpe"] == round(float(np.mean(near)), 2)
    winner = reading["winner"]
    enough = [cell for row in result["cells"] for cell in row
              if min(cell["first"]["trades"], cell["second"]["trades"]) >= sj_lab.MIN_TRADES]
    assert winner["of"] == len(enough)
    assert winner["first_sharpe"] == max(cell["first"]["sharpe"] for cell in enough)
    assert 1 <= winner["second_rank"] <= winner["of"]


def test_persistence_is_a_rank_correlation():
    first = np.array([1.0, 2.0, 2.0, 4.0, 0.5])
    assert list(sj_lab._ranks(first)) == [2.0, 3.5, 3.5, 5.0, 1.0]


@pytest.mark.parametrize("x,y,message", [("dip_threshold", "dip_threshold", "different"), ("entry", "slots", "must be among"),
                                         ("__class__", "slots", "must be among")])
def test_bad_axes_are_refused(history, x, y, message):
    with pytest.raises(ValueError, match=message):
        sj_lab.explore(history, x, y, BASE)


def test_every_axis_value_is_a_legal_rule():
    for key, (_, values) in sj_lab.AXES.items():
        for value in values:
            replace(sj_swing.SwingParams(), **{key: value}).validate()
    for axis in sj_lab.axes():
        assert getattr(sj_swing.SwingParams(), axis["key"]) in axis["values"]


def test_exploring_is_recorded_and_never_lowers_the_bar(fresh_db, history, result):
    """Near-copies of the rules have near-identical Sharpe ratios; that must not make luck look smaller."""
    assert len(result["tried"]) == result["configurations"]            # BASE is not SJ's default, so it counts too
    default = sj_lab.explore(history, "dip_threshold", "max_hold_days")
    assert len(default["tried"]) == default["configurations"] - 1      # the research already counted this one

    def hurdle():
        check = next(c for c in honesty.score_sj_swing(history, BASE)["checks"] if c["key"] == "multiple_testing")
        return float(check["evidence"].split("Sharpe near ")[1].split(";")[0])

    before = hurdle()
    same_sharpe = [({**config, "copy": i}, 0.5, days, trades) for i, (config, _, days, trades) in enumerate(result["tried"])]
    honesty.record_trials("SJ_SWING", same_sharpe)
    assert honesty.trial_stats("SJ_SWING")["configs"] == len(same_sharpe)
    assert hurdle() >= before


def test_a_map_and_a_single_backtest_count_one_configuration_once(fresh_db, result):
    honesty.record_trials("SJ_SWING", result["tried"])
    seen = honesty.trial_stats("SJ_SWING")["configs"]
    honesty.record_trial("SJ_SWING", {**asdict(BASE), "start": None}, 0.4, 300, 50)       # what one backtest records
    assert honesty.trial_stats("SJ_SWING")["configs"] == seen
