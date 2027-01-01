"""
Dhan Broker Integration
========================
Wraps the dhanhq SDK to place real orders from the trading engine.

Install:  pip install dhanhq
Docs:     https://dhanhq.co/docs/v2/

Usage (LIVE mode only):
    from dhan_client import DhanClient
    client = DhanClient(client_id="...", access_token="...")
    client.place_order(symbol="RELIANCE", side="LONG", qty=1, price=2400.0)
"""

import logging
from typing import Optional

log = logging.getLogger("dhan_client")

# ── NSE Security ID map (add more as needed) ──
# Dhan uses numeric security IDs, not symbol names.
# Find yours at: https://images.dhan.co/api-data/api-scrip-master.csv
NSE_SECURITY_IDS = {
    "RELIANCE":   "2885",
    "SBIN":       "3045",
    "TCS":        "11536",
    "HDFCBANK":   "1333",
    "INFY":       "1594",
    "ITC":        "1660",
    "BAJFINANCE": "317",
    "NIFTY50":    "13",
    "BANKNIFTY":  "25",
}

EXCHANGE_NSE = "NSE"
ORDER_TYPE_LIMIT = "LIMIT"
ORDER_TYPE_MARKET = "MARKET"
PRODUCT_INTRADAY = "INTRADAY"
PRODUCT_CNC = "CNC"


class DhanClient:
    """
    Thin wrapper around dhanhq.DhanContext for order management.
    Raises ImportError if dhanhq is not installed.
    """

    def __init__(self, client_id: str, access_token: str):
        try:
            from dhanhq import dhanhq
            self._dhan = dhanhq(client_id, access_token)
            self._client_id = client_id
            log.info(f"Dhan client initialized for {client_id}")
        except ImportError:
            raise ImportError(
                "dhanhq package not installed. Run: pip install dhanhq"
            )

    def get_profile(self) -> dict:
        """Return basic profile info to verify credentials."""
        try:
            resp = self._dhan.get_fund_limits()
            return {
                "name": f"Dhan Account ({self._client_id})",
                "status": "connected",
                "raw": resp,
            }
        except Exception as e:
            raise RuntimeError(f"Dhan auth failed: {e}")

    def get_security_id(self, symbol: str) -> Optional[str]:
        """Resolve NSE symbol to Dhan security ID."""
        sid = NSE_SECURITY_IDS.get(symbol.upper())
        if not sid:
            log.warning(f"No security ID found for {symbol}. Add it to NSE_SECURITY_IDS.")
        return sid

    def place_order(
        self,
        symbol: str,
        side: str,           # "LONG" or "SHORT"
        qty: int,
        price: float,
        order_type: str = ORDER_TYPE_LIMIT,
        product: str = PRODUCT_INTRADAY,
        stop_loss: float = 0.0,
    ) -> dict:
        """
        Place a buy (LONG) or sell (SHORT) order on NSE.
        Returns the Dhan order response dict.
        """
        sec_id = self.get_security_id(symbol)
        if not sec_id:
            raise ValueError(f"Cannot place order: unknown symbol '{symbol}'")

        transaction = self._dhan.BUY if side == "LONG" else self._dhan.SELL

        log.info(
            f"Placing LIVE order: {side} {symbol} x{qty} @ ₹{price:.2f} "
            f"[{order_type}/{product}]"
        )

        resp = self._dhan.place_order(
            security_id=sec_id,
            exchange_segment=self._dhan.NSE,
            transaction_type=transaction,
            quantity=qty,
            order_type=order_type,
            product_type=product,
            price=round(price, 2),
        )

        log.info(f"Order response: {resp}")
        return resp

    def place_sl_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        trigger_price: float,
        limit_price: float,
        product: str = PRODUCT_INTRADAY,
    ) -> dict:
        """Place a stop-loss order."""
        sec_id = self.get_security_id(symbol)
        if not sec_id:
            raise ValueError(f"Cannot place SL order: unknown symbol '{symbol}'")

        transaction = self._dhan.SELL if side == "LONG" else self._dhan.BUY

        log.info(
            f"Placing SL order: {symbol} trigger=₹{trigger_price:.2f} limit=₹{limit_price:.2f}"
        )

        resp = self._dhan.place_order(
            security_id=sec_id,
            exchange_segment=self._dhan.NSE,
            transaction_type=transaction,
            quantity=qty,
            order_type="STOP_LOSS",
            product_type=product,
            price=round(limit_price, 2),
            trigger_price=round(trigger_price, 2),
        )

        log.info(f"SL Order response: {resp}")
        return resp

    def cancel_order(self, order_id: str) -> dict:
        """Cancel an open order by order ID."""
        resp = self._dhan.cancel_order(order_id)
        log.info(f"Cancel order {order_id}: {resp}")
        return resp

    def get_positions(self) -> list:
        """Get all open positions."""
        resp = self._dhan.get_positions()
        return resp if isinstance(resp, list) else []

    def get_order_list(self) -> list:
        """Get today's order list."""
        resp = self._dhan.get_order_list()
        return resp if isinstance(resp, list) else []
