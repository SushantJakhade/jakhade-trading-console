"""
Jakhade Trading Console — Alert System

Alerts are stored in the database, so every web worker shows the same bell and
a restart loses nothing. Each one also goes to Telegram when a bot is set up.

Price alerts live in a small JSON file. One thread checks them about once a
minute while their market trades; of several web workers, only the one holding
the lock does it.
"""

import fcntl
import html
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone

import requests

import json_store
from paths import data_path

log = logging.getLogger("alerts")

ALERT_TYPES = ("trade_open", "trade_close", "risk", "system", "price_alert", "brief")
KEEP_ALERTS = 500
CHECK_EVERY_SEC = 60
# Yahoo's NSE prices can run several minutes behind, so the last crossings of a
# session only show up after the bell.
KEEP_WATCHING_SEC = 30 * 60


def money(symbol: str, price: float) -> str:
    """A price in the currency its symbol is quoted in; index levels have none."""
    from market_data import resolve_ticker
    sign = {"US": "$", "CRYPTO": "$", "INDEX": ""}.get(resolve_ticker(symbol)[1], "₹")
    return f"{sign}{price:,.{2 if abs(price) >= 1 else 5}f}"


# ─────────────────────────────────────────────────────────
# TELEGRAM BOT
# ─────────────────────────────────────────────────────────

class TelegramBot:
    """Lightweight Telegram Bot API wrapper (non-blocking sends)."""

    def __init__(self, bot_token=None, chat_id=None):
        self.bot_token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")

    def is_configured(self) -> bool:
        return bool(self.bot_token) and bool(self.chat_id)

    def send(self, message: str, parse_mode: str = "HTML"):
        """Send message via Telegram Bot API. Non-blocking (fires in a thread)."""
        if not self.is_configured():
            log.debug("Telegram not configured — skipping send")
            return

        def _do_send():
            try:
                url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
                payload = {
                    "chat_id": self.chat_id,
                    "text": message,
                    "parse_mode": parse_mode,
                }
                resp = requests.post(url, json=payload, timeout=10)
                if not resp.ok:
                    log.warning("Telegram send failed: %s %s", resp.status_code, resp.text[:200])
            except Exception as exc:
                log.warning("Telegram send error: %s", exc)

        threading.Thread(target=_do_send, daemon=True).start()


# ─────────────────────────────────────────────────────────
# ALERT MANAGER
# ─────────────────────────────────────────────────────────

class AlertManager:
    """The notification bell: stored alerts with optional Telegram forwarding."""

    def __init__(self, telegram: TelegramBot = None):
        self.telegram = telegram

    def notify(self, kind: str, title: str, message: str) -> dict:
        """Store one alert and forward it. Never raises: reporting an event must not break the event."""
        alert = {"id": uuid.uuid4().hex[:12], "type": kind, "title": title, "message": message,
                 "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "read": False}
        try:
            from database import get_connection
            with get_connection() as conn:
                conn.execute("INSERT INTO alerts (id, type, title, message, created_at) VALUES (?, ?, ?, ?, ?)",
                             (alert["id"], kind, title, message, alert["timestamp"]))
                conn.execute("DELETE FROM alerts WHERE seq <= (SELECT MAX(seq) FROM alerts) - ?", (KEEP_ALERTS,))
        except Exception:
            log.exception("Could not store the alert %r", title)
        if self.telegram and self.telegram.is_configured():
            self.telegram.send(f"<b>{html.escape(title)}</b>\n{html.escape(message)}")
        return alert

    def system_alert(self, message: str):
        return self.notify("system", "System", message)

    def trade_event(self, event: str, info: dict):
        """What an engine just did (set as RiskManager.on_event)."""
        symbol = info.get("symbol", "")
        if event == "opened":
            return self.notify("trade_open", f"{info['side']} {symbol} opened",
                               f"{info['quantity']} at {money(symbol, info['entry_price'])}, "
                               f"stop {money(symbol, info['stop_loss'])}, by {info['strategy']}")
        if event == "part_closed":
            return self.notify("trade_close", f"{symbol}: part booked at target 1",
                               f"{info['quantity_booked']} at {money(symbol, info['price'])}, "
                               f"P&L {info['pnl']:+,.2f}. The stop is now the entry price.")
        if event == "closed":
            return self.notify("trade_close", f"{symbol} closed, P&L {info['pnl']:+,.2f}",
                               f"{info['reason'].replace('_', ' ').capitalize()} at {money(symbol, info['price'])}, "
                               f"by {info['strategy']}")
        if event == "day_stopped":
            return self.notify("risk", "Daily loss limit reached",
                               f"Down {abs(info['pnl']):,.2f} today. No new entries until tomorrow; "
                               "open positions keep their stops.")
        return None

    # ── query methods ──

    def get_alerts(self, limit: int = 50, unread_only: bool = False) -> list:
        """Newest first."""
        from database import get_connection
        where = "WHERE read = 0" if unread_only else ""
        with get_connection() as conn:
            rows = conn.execute(f"SELECT id, type, title, message, created_at, read FROM alerts {where} "  # noqa: S608
                                "ORDER BY seq DESC LIMIT ?", (max(1, min(int(limit), 200)),)).fetchall()
        return [{"id": r["id"], "type": r["type"], "title": r["title"], "message": r["message"],
                 "timestamp": r["created_at"], "read": bool(r["read"])} for r in rows]

    def mark_read(self, alert_id: str):
        from database import get_connection
        with get_connection() as conn:
            conn.execute("UPDATE alerts SET read = 1 WHERE id = ?", (str(alert_id),))

    def mark_all_read(self):
        from database import get_connection
        with get_connection() as conn:
            conn.execute("UPDATE alerts SET read = 1 WHERE read = 0")

    def get_unread_count(self) -> int:
        from database import get_connection
        with get_connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM alerts WHERE read = 0").fetchone()[0]


# ─────────────────────────────────────────────────────────
# PRICE ALERT WATCHER
# ─────────────────────────────────────────────────────────

_PRICE_ALERTS_FILE = data_path("price_alerts.json")


class PriceAlertWatcher:
    """Price targets. Each fires once, when the price reaches it, and is then removed."""

    def __init__(self, alert_manager: AlertManager, filepath: str = _PRICE_ALERTS_FILE):
        self.alert_manager = alert_manager
        self.filepath = filepath
        self._last_open = {}

    def get_active_alerts(self) -> list:
        """The saved alerts, read fresh because another web worker may have changed them."""
        try:
            return json_store.read(self.filepath, [])
        except json_store.Unreadable as exc:
            log.warning("%s", exc)
            return []

    def _edit(self):
        """Read, change and save the list as one step across threads and processes."""
        return json_store.edit(self.filepath, [])

    def add_alert(self, symbol: str, target_price: float, condition: str = "above"):
        condition = condition.lower() if condition.lower() in ("above", "below") else "above"
        wanted = {"symbol": symbol.upper(), "target_price": float(target_price), "condition": condition}
        with self._edit() as alerts:
            if not any(all(a.get(k) == v for k, v in wanted.items()) for a in alerts):
                alerts.append({**wanted, "created": datetime.now().isoformat()})

    def remove_alert(self, symbol: str, target_price: float):
        gone = (symbol.upper(), float(target_price))
        with self._edit() as alerts:
            alerts[:] = [a for a in alerts if (a["symbol"], a["target_price"]) != gone]

    def check_prices(self, current_prices: dict) -> list:
        """Fire and remove every alert the given {symbol: price} has reached."""
        def reached(alert):
            price = current_prices.get(alert["symbol"])
            if price is None:
                return False
            return price >= alert["target_price"] if alert["condition"] == "above" else price <= alert["target_price"]

        with self._edit() as alerts:
            fired = [a for a in alerts if reached(a)]
            for alert in fired:
                symbol, target = alert["symbol"], alert["target_price"]
                self.alert_manager.notify(
                    "price_alert", f"{symbol} is {alert['condition']} {money(symbol, target)}",
                    f"Last price {money(symbol, current_prices[symbol])}. This alert has fired and is now removed.")
            alerts[:] = [a for a in alerts if a not in fired]
        return fired

    def _worth_checking(self, symbol: str, is_open, now: float) -> bool:
        if is_open(symbol):
            self._last_open[symbol] = now
        return now - self._last_open.get(symbol, float("-inf")) <= KEEP_WATCHING_SEC

    def check(self, quotes, is_open) -> list:
        """One round: quote the symbols whose market trades and fire what crossed.

        `quotes(symbols)` returns rows with symbol and price; `is_open(symbol)`
        says whether that symbol's market is open now.
        """
        now = time.time()
        symbols = sorted({a["symbol"] for a in self.get_active_alerts()})
        symbols = [s for s in symbols if self._worth_checking(s, is_open, now)]
        if not symbols:
            return []
        return self.check_prices({row["symbol"]: row["price"] for row in quotes(symbols) if row.get("price")})

    def start(self, quotes, is_open) -> threading.Thread:
        """Check on a daemon thread. Among several processes, whichever holds the lock does it."""
        def loop():
            with open(self.filepath + ".watching", "a") as lock_file:
                while True:
                    try:
                        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except OSError:
                        time.sleep(CHECK_EVERY_SEC)        # take over if the watching process goes away
                log.info("Watching price alerts")
                while True:
                    try:
                        self.check(quotes, is_open)
                    except Exception:
                        log.exception("Price alert check failed")
                    # A quote is one request per symbol: a long list is checked less often.
                    time.sleep(max(CHECK_EVERY_SEC, 2 * len(self.get_active_alerts())))

        thread = threading.Thread(target=loop, daemon=True, name="price-alerts")
        thread.start()
        return thread
