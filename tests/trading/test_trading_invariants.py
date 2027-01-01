"""Property-based invariants for transaction costs, position sizing and exits."""

import math

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import config as cfg
from costs import breakeven_move_pct, delivery_side_charges, round_trip_charges
from risk_manager import RiskManager
from strategies import Side, Signal, StrategyName

pytestmark = [pytest.mark.trading, pytest.mark.unit]

prices = st.floats(min_value=0.5, max_value=100_000, allow_nan=False, allow_infinity=False)
qtys = st.integers(min_value=1, max_value=100_000)
caps = st.floats(min_value=1_000, max_value=50_000_000, allow_nan=False, allow_infinity=False)
conf = st.floats(min_value=0, max_value=1)
SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


# ── Costs ────────────────────────────────────────────────

@SETTINGS
@given(prices, prices, qtys, st.sampled_from(["LONG", "SHORT"]))
def test_round_trip_charges_are_finite_and_non_negative(entry, exit_, qty, side):
    c = round_trip_charges(entry, exit_, qty, side)
    assert math.isfinite(c) and c >= 0


@SETTINGS
@given(prices, prices, qtys, st.sampled_from(["LONG", "SHORT"]))
def test_round_trip_charges_never_fall_as_quantity_grows(entry, exit_, qty, side):
    assert round_trip_charges(entry, exit_, qty + 1, side) >= round_trip_charges(entry, exit_, qty, side) - 1e-9


@SETTINGS
@given(prices, prices, st.integers(min_value=-1000, max_value=0))
def test_no_charges_for_zero_or_negative_quantity(entry, exit_, qty):
    assert round_trip_charges(entry, exit_, qty) == 0.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_prices_cost_nothing_instead_of_poisoning_pnl(bad):
    assert round_trip_charges(bad, 100, 10) == 0.0
    assert round_trip_charges(100, bad, 10) == 0.0
    assert delivery_side_charges(bad, "BUY") == 0.0


@SETTINGS
@given(st.floats(min_value=1, max_value=1e8, allow_nan=False), st.sampled_from(["BUY", "SELL"]))
def test_delivery_charges_are_non_negative_and_monotonic(value, side):
    a = delivery_side_charges(value, side)
    b = delivery_side_charges(value * 1.5, side)
    assert 0 <= a <= b


def test_delivery_sell_includes_depository_charge():
    v = 100_000
    assert delivery_side_charges(v, "SELL") >= cfg.DP_CHARGE_PER_SELL


@SETTINGS
@given(prices, qtys)
def test_breakeven_move_is_a_small_positive_fraction(price, qty):
    assume(price * qty >= 100)
    b = breakeven_move_pct(price, qty)
    assert 0 < b < 0.05


# ── Position sizing ─────────────────────────────────────

def _rm(capital):
    return RiskManager(initial_capital=capital, state_file=None)


@SETTINGS
@given(caps, prices, conf, st.floats(min_value=0, max_value=5_000, allow_nan=False))
def test_position_value_never_exceeds_max_position_pct(capital, price, confidence, atr):
    rm = _rm(capital)
    qty = rm.calculate_quantity(price, confidence, atr_value=atr)
    assert qty >= 0
    assert qty * price <= capital * cfg.MAX_POSITION_PCT + 1e-6


@SETTINGS
@given(caps, prices, conf, st.floats(min_value=0.001, max_value=0.3))
def test_stop_out_loss_is_capped_by_max_effective_risk(capital, price, confidence, stop_frac):
    rm = _rm(capital)
    stop = price * (1 - stop_frac)
    qty = rm.calculate_quantity(price, confidence, stop_loss=stop)
    assert qty * abs(price - stop) <= capital * cfg.MAX_EFFECTIVE_RISK_PCT + 1e-6


@pytest.mark.parametrize("price,confidence,atr,stop", [
    (float("nan"), 0.5, 0, None), (100, float("nan"), 0, None), (-1, 0.5, 0, None),
    (100, 1.5, 0, None), (100, -0.1, 0, None), (100, 0.5, -1, None),
    (100, 0.5, 0, float("nan")), (100, 0.5, 0, -5), (float("inf"), 0.5, 0, None),
])
def test_invalid_sizing_inputs_return_zero(price, confidence, atr, stop):
    assert _rm(100_000).calculate_quantity(price, confidence, atr_value=atr, stop_loss=stop) == 0


# ── Opening and closing ─────────────────────────────────

def _signal(symbol="TEST", price=100.0, side=Side.LONG):
    sl, t1, t2 = (price * 0.98, price * 1.02, price * 1.05) if side == Side.LONG else \
                 (price * 1.02, price * 0.98, price * 0.95)
    return Signal(strategy=StrategyName.ORB, side=side, symbol=symbol, entry_price=price, stop_loss=sl,
                  target_1=t1, target_2=t2, confidence=0.7, reason="test")


def test_max_open_trades_is_enforced():
    rm = _rm(1_000_000)
    for i in range(int(cfg.MAX_OPEN_TRADES)):
        ok, _ = rm.can_open()
        assert ok
        rm.open_position(_signal(f"S{i}"), 1)
    ok, reason = rm.can_open()
    assert not ok and "positions" in reason.lower()


@pytest.mark.parametrize("qty", [0, -1, 1.5, True, "3"])
def test_open_position_rejects_non_positive_integer_quantity(qty):
    with pytest.raises(ValueError):
        _rm(100_000).open_position(_signal(), qty)


def test_duplicate_symbol_cannot_be_opened_twice():
    rm = _rm(100_000)
    rm.open_position(_signal(), 10)
    with pytest.raises(ValueError):
        rm.open_position(_signal(), 10)


@pytest.mark.parametrize("side", [Side.LONG, Side.SHORT])
def test_stop_loss_exit_books_net_pnl_into_capital(side):
    rm = _rm(100_000)
    sig = _signal(side=side)
    rm.open_position(sig, 10)
    before = rm.state.capital
    action = rm.update_position(sig.symbol, sig.stop_loss)
    assert action is not None
    assert sig.symbol not in rm.state.positions
    gross = (sig.stop_loss - sig.entry_price) * 10 * (1 if side == Side.LONG else -1)
    charges = round_trip_charges(sig.entry_price, sig.stop_loss, 10, side.value)
    assert rm.state.capital == pytest.approx(before + gross - charges)
    assert rm.state.total_trades == 1 and rm.state.total_losses == 1


def test_state_round_trips_through_disk(tmp_path):
    path = tmp_path / "portfolio_state.json"
    rm = RiskManager(initial_capital=50_000, state_file=str(path))
    rm.open_position(_signal(), 5)
    again = RiskManager(initial_capital=999, state_file=str(path))
    assert again.state.capital == rm.state.capital
    assert "TEST" in again.state.positions


def test_corrupt_state_file_refuses_to_reset_capital(tmp_path):
    path = tmp_path / "portfolio_state.json"
    path.write_text("{not json")
    with pytest.raises(RuntimeError):
        RiskManager(initial_capital=1_000, state_file=str(path))
