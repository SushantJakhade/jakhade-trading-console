"""
Broker-side order handling for LIVE mode.

The paper engine decides entries and exits; this module makes the broker match
those decisions, and refuses to let the paper book claim a position the broker
does not hold:

* An entry is a MARKET order. The engine books the position only after the
  broker reports a fill, at the broker's fill price and filled quantity.
* The protective stop is placed only after the fill. A BUY stop (for a short)
  has its limit above the trigger and a SELL stop (for a long) below it, both on
  the exchange tick grid. If the stop cannot be placed the position is
  flattened at once.
* Every engine exit (stop, targets, partial booking, trailing stop, EOD) cancels
  the resting stop and sends the closing order. If the broker's own stop has
  already executed, no second order is sent, so an exit can never open a
  position in the opposite direction.

Nothing here runs in paper mode. Every failure is logged at CRITICAL and sent
to the alert callback, because each one means real money is exposed.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Optional

from logger import get_logger

log = get_logger("live_execution")

TICK = 0.05                 # NSE equity tick; multiples of 0.05 are valid in every price band
STOP_LIMIT_BUFFER = 0.005   # stop-limit orders fill up to 0.5% past the trigger
FILL_TIMEOUT_SEC = 10.0
FILL_POLL_SEC = 0.5

_FILLED = {"TRADED"}
_DEAD = {"REJECTED", "CANCELLED", "EXPIRED"}


class LiveOrderError(RuntimeError):
    pass


def round_to_tick(price: float, direction: str = "nearest", tick: float = TICK) -> float:
    steps = price / tick
    steps = math.floor(steps + 1e-9) if direction == "down" else (
        math.ceil(steps - 1e-9) if direction == "up" else round(steps))
    return round(steps * tick, 2)


def stop_order_prices(side: str, stop: float) -> tuple[float, float]:
    """(trigger, limit) for the protective stop of a position on `side`.

    A long is protected by a SELL stop-limit, which needs limit <= trigger; a
    short by a BUY stop-limit, which needs limit >= trigger. Otherwise the
    exchange rejects the order or it never fills.
    """
    if side == "LONG":
        trigger = round_to_tick(stop, "down")
        return trigger, round_to_tick(trigger * (1 - STOP_LIMIT_BUFFER), "down")
    trigger = round_to_tick(stop, "up")
    return trigger, round_to_tick(trigger * (1 + STOP_LIMIT_BUFFER), "up")


def _order_data(resp) -> dict:
    """Dhan answers either {orderId, orderStatus} or {status, data: {...}}."""
    if not isinstance(resp, dict):
        raise LiveOrderError(f"unexpected broker response: {resp!r}")
    if str(resp.get("status", "")).lower() == "failure":
        raise LiveOrderError(f"broker rejected the order: {resp.get('remarks') or resp}")
    data = resp.get("data") if isinstance(resp.get("data"), dict) else resp
    if not data.get("orderId"):
        raise LiveOrderError(f"broker response has no order id: {resp!r}")
    return data


def _float(value, default=0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


class LiveExecutor:
    def __init__(self, dhan, alert: Optional[Callable[[str], None]] = None,
                 fill_timeout: float = FILL_TIMEOUT_SEC, poll: float = FILL_POLL_SEC,
                 sleep: Callable[[float], None] = time.sleep):
        self.dhan = dhan
        self._alert = alert or (lambda msg: None)
        self.fill_timeout = fill_timeout
        self.poll = poll
        self._sleep = sleep

    # ── helpers ──────────────────────────────────────────
    def _critical(self, msg: str):
        log.critical(msg)
        try:
            self._alert(f"🚨 LIVE: {msg}")
        except Exception:
            log.exception("alert delivery failed")

    def _find_order(self, order_id: str) -> Optional[dict]:
        for order in self.dhan.get_order_list() or []:
            if str(order.get("orderId")) == str(order_id):
                return order
        return None

    def _await_fill(self, order_id: str, wanted_qty: int) -> tuple[int, float]:
        """(filled qty, average price). Cancels whatever is unfilled at the timeout."""
        deadline = time.monotonic() + self.fill_timeout
        order = None
        while True:
            order = self._find_order(order_id) or {}
            status = str(order.get("orderStatus", "")).upper()
            if status in _FILLED or status in _DEAD:
                break
            if time.monotonic() >= deadline:
                try:
                    self.dhan.cancel_order(order_id)
                except Exception as e:
                    self._critical(f"could not cancel unfilled entry {order_id}: {e}")
                order = self._find_order(order_id) or order
                break
            self._sleep(self.poll)
        filled = int(_float(order.get("filledQty", order.get("tradedQuantity",
                                                               wanted_qty if status in _FILLED else 0))))
        price = _float(order.get("averageTradedPrice")) or _float(order.get("tradedPrice"))
        if filled > 0 and price <= 0:
            raise LiveOrderError(f"order {order_id} filled {filled} with no fill price")
        return filled, price

    def _send_close(self, symbol: str, side: str, qty: int, ref_price: float) -> None:
        """Market order that reduces a `side` position by qty."""
        closing = "SHORT" if side == "LONG" else "LONG"
        _order_data(self.dhan.place_order(symbol=symbol, side=closing, qty=qty, price=ref_price,
                                          order_type="MARKET"))

    def _place_stop(self, symbol: str, side: str, qty: int, stop: float) -> str:
        trigger, limit = stop_order_prices(side, stop)
        resp = self.dhan.place_sl_order(symbol=symbol, side=side, qty=qty,
                                        trigger_price=trigger, limit_price=limit)
        return str(_order_data(resp)["orderId"])

    def _cancel_stop(self, broker: dict) -> bool:
        """Cancel the resting stop. False if it already executed at the broker."""
        sl_id = broker.get("sl_order_id")
        if not sl_id:
            return True
        order = self._find_order(sl_id) or {}
        if str(order.get("orderStatus", "")).upper() in _FILLED:
            return False
        if str(order.get("orderStatus", "")).upper() not in _DEAD:
            self.dhan.cancel_order(sl_id)
        broker["sl_order_id"] = None
        return True

    # ── entry ────────────────────────────────────────────
    def enter(self, symbol: str, side: str, qty: int, ref_price: float, stop: float) -> Optional[dict]:
        """Open a protected position. Returns {qty, price, sl_order_id} or None."""
        try:
            entry = _order_data(self.dhan.place_order(symbol=symbol, side=side, qty=qty,
                                                      price=ref_price, order_type="MARKET"))
            filled, price = self._await_fill(str(entry["orderId"]), qty)
        except Exception as e:
            self._critical(f"entry {side} {symbol} x{qty} failed: {e}")
            return None
        if filled <= 0:
            log.warning(f"LIVE entry {side} {symbol} not filled; nothing opened")
            return None
        if (side == "LONG" and price <= stop) or (side == "SHORT" and price >= stop):
            self._flatten(symbol, side, filled, price, "filled beyond its stop")
            return None
        try:
            sl_id = self._place_stop(symbol, side, filled, stop)
        except Exception as e:
            self._flatten(symbol, side, filled, price, f"protective stop rejected ({e})")
            return None
        return {"qty": filled, "price": price, "sl_order_id": sl_id, "entry_order_id": str(entry["orderId"])}

    def _flatten(self, symbol: str, side: str, qty: int, ref_price: float, why: str) -> bool:
        try:
            self._send_close(symbol, side, qty, ref_price)
            self._critical(f"{symbol} {side} x{qty} flattened: {why}")
            return True
        except Exception as e:
            self._critical(f"{symbol} {side} x{qty} is OPEN WITHOUT A STOP ({why}) and the "
                           f"flatten order failed: {e}. Close it at the broker now.")
            return False

    # ── exits ────────────────────────────────────────────
    def exit(self, symbol: str, pos_before: dict, result: dict, pos_after: Optional[dict] = None) -> bool:
        """Mirror an engine exit at the broker. pos_before is the position as it
        was before RiskManager applied `result`; pos_after is what remains open
        in the book (partial booking), whose broker record is updated in place.

        Returns True when the remainder of a partial booking had to be
        flattened, so the caller must close it in the book too."""
        broker = (pos_after if pos_after is not None else pos_before).get("broker") or {}
        side = pos_before["side"]
        price = _float(result.get("price"))
        try:
            if not self._cancel_stop(broker):
                log.info(f"LIVE {symbol}: broker stop already executed; no closing order sent")
                return remaining_flattened(pos_after)
        except Exception as e:
            self._critical(f"{symbol}: could not cancel the resting stop before exiting: {e}. "
                           "Check the broker for a double exit.")
            return False
        if result.get("action") == "PARTIAL_BOOK":
            booked, remaining = int(result["quantity_booked"]), int(result["quantity_remaining"])
        else:
            booked, remaining = int(pos_before["quantity"]), 0
        try:
            self._send_close(symbol, side, booked, price)
        except Exception as e:
            self._critical(f"{symbol}: {result.get('reason')} exit of {booked} failed at the broker: {e}. "
                           "The paper book shows it closed; close it at the broker now.")
            remaining = int(pos_before["quantity"])  # still fully exposed: re-protect it all
        if remaining > 0:
            new_stop = _float(result.get("new_stop_loss"), _float(pos_before.get("stop_loss")))
            try:
                broker["sl_order_id"] = self._place_stop(symbol, side, remaining, new_stop)
            except Exception as e:
                return self._flatten(symbol, side, remaining, price, f"replacement stop rejected ({e})")
        return False


def remaining_flattened(pos_after: Optional[dict]) -> bool:
    """The broker stop executed for the whole position: whatever the book still
    holds after a partial booking is gone at the broker too."""
    return pos_after is not None
