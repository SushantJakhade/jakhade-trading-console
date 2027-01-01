"""
Transaction-cost model for NSE intraday equity round trips.

Every realized P&L in RiskManager passes through `round_trip_charges`, so
paper trading, backtests and the evolution loop all learn from net results.
Rates live in config.py; set APPLY_TRANSACTION_COSTS = False for gross P&L.
"""

import math

import config as cfg


def _brokerage(turnover: float) -> float:
    return min(cfg.BROKERAGE_PER_ORDER, turnover * cfg.BROKERAGE_PCT)


def round_trip_charges(entry_price: float, exit_price: float, quantity: int,
                       side: str = "LONG") -> float:
    """Total INR charges (fees + slippage) for one entry+exit of `quantity`."""
    if not cfg.APPLY_TRANSACTION_COSTS or quantity <= 0:
        return 0.0
    if not (math.isfinite(entry_price) and math.isfinite(exit_price)):
        return 0.0
    entry_value = entry_price * quantity
    exit_value = exit_price * quantity
    buy_value, sell_value = (entry_value, exit_value) if side == "LONG" else (exit_value, entry_value)
    turnover = buy_value + sell_value

    brokerage = _brokerage(buy_value) + _brokerage(sell_value)
    exchange = turnover * cfg.EXCHANGE_TXN_PCT
    sebi = turnover * cfg.SEBI_FEE_PCT
    stt = sell_value * cfg.STT_SELL_PCT
    stamp = buy_value * cfg.STAMP_DUTY_BUY_PCT
    gst = (brokerage + exchange + sebi) * cfg.GST_PCT
    slippage = turnover * cfg.SLIPPAGE_PCT
    return brokerage + exchange + sebi + stt + stamp + gst + slippage


def delivery_side_charges(value: float, side: str) -> float:
    """INR charges for one delivery (overnight) order of `value` rupees.

    `side` is "BUY" or "SELL". Swing positions pay delivery STT (0.1% each
    way) and stamp duty instead of the intraday rates above, plus a
    depository charge when shares leave the demat account.
    """
    if not cfg.APPLY_TRANSACTION_COSTS or value <= 0 or not math.isfinite(value):
        return 0.0
    brokerage = cfg.DELIVERY_BROKERAGE_PER_ORDER
    exchange = value * cfg.EXCHANGE_TXN_PCT
    sebi = value * cfg.SEBI_FEE_PCT
    gst = (brokerage + exchange + sebi) * cfg.GST_PCT
    charges = brokerage + exchange + sebi + gst + value * cfg.DELIVERY_STT_PCT + value * cfg.SLIPPAGE_PCT
    if side == "BUY":
        charges += value * cfg.DELIVERY_STAMP_BUY_PCT
    else:
        charges += cfg.DP_CHARGE_PER_SELL
    return charges


def delivery_fees(multiplier: float = 1.0) -> tuple:
    """(buy, sell) functions pricing one delivery order at today's rates.

    The arithmetic of `delivery_side_charges`, in the same order, with the ten
    settings looked up once: a backtest prices thousands of orders.
    """
    if not cfg.APPLY_TRANSACTION_COSTS:
        return (lambda value: 0.0), (lambda value: 0.0)
    brokerage, exchange_pct, sebi_pct = cfg.DELIVERY_BROKERAGE_PER_ORDER, cfg.EXCHANGE_TXN_PCT, cfg.SEBI_FEE_PCT
    gst_pct, stt_pct, slippage_pct = cfg.GST_PCT, cfg.DELIVERY_STT_PCT, cfg.SLIPPAGE_PCT
    stamp_pct, depository = cfg.DELIVERY_STAMP_BUY_PCT, cfg.DP_CHARGE_PER_SELL

    def both_sides(value):
        exchange, sebi = value * exchange_pct, value * sebi_pct
        gst = (brokerage + exchange + sebi) * gst_pct
        return brokerage + exchange + sebi + gst + value * stt_pct + value * slippage_pct

    def buy(value):
        if value <= 0 or not math.isfinite(value):
            return 0.0
        return (both_sides(value) + value * stamp_pct) * multiplier

    def sell(value):
        if value <= 0 or not math.isfinite(value):
            return 0.0
        return (both_sides(value) + depository) * multiplier

    return buy, sell


def breakeven_move_pct(price: float, quantity: int) -> float:
    """Fractional price move needed just to cover a round trip's charges."""
    if price <= 0 or quantity <= 0:
        return 0.0
    return round_trip_charges(price, price, quantity) / (price * quantity)
