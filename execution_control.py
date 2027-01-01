"""Execution control plane: readiness checks and authenticated Dhan postbacks."""

import hashlib
import hmac
import json
import os
import re
from datetime import datetime, timezone

from flask import Blueprint, jsonify, render_template, request

import config as cfg
from auth import require_auth, require_admin_strict
from database import get_connection, get_setting

ORDER_STATUSES = {"TRANSIT", "PENDING", "REJECTED", "CANCELLED", "TRADED", "EXPIRED", "PART_TRADED"}
_ORDER_ID = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _postback_secret():
    return os.environ.get("DHAN_POSTBACK_SECRET", "").strip()


def _token_ok(token):
    secret = _postback_secret()
    return bool(secret and isinstance(token, str) and hmac.compare_digest(token, secret))


def _safe_float(value):
    try:
        result = float(value)
        return result if result == result and abs(result) != float("inf") else None
    except (TypeError, ValueError):
        return None


def normalize_order_event(payload):
    if not isinstance(payload, dict):
        raise ValueError("Postback payload must be a JSON object")
    client_id = str(payload.get("dhanClientId", "")).strip()
    order_id = str(payload.get("orderId", "")).strip()
    status = str(payload.get("orderStatus", "")).upper().strip()
    if not client_id or not _ORDER_ID.fullmatch(order_id):
        raise ValueError("Postback is missing a valid client or order ID")
    if status not in ORDER_STATUSES:
        raise ValueError("Postback has an unsupported order status")
    event = {
        "dhan_client_id": client_id,
        "order_id": order_id,
        "correlation_id": str(payload.get("correlationId", ""))[:30],
        "order_status": status,
        "transaction_type": str(payload.get("transactionType", ""))[:10],
        "trading_symbol": str(payload.get("tradingSymbol", ""))[:64],
        "security_id": str(payload.get("securityId", ""))[:32],
        "quantity": _safe_float(payload.get("quantity")),
        "filled_qty": _safe_float(payload.get("filled_qty", payload.get("filledQty"))),
        # The fill price. `price` is the order's limit price (0 for MARKET
        # orders), so it is never used as a fill.
        "traded_price": _safe_float(payload.get("averageTradedPrice") or payload.get("tradedPrice")),
        "order_update_time": str(payload.get("updateTime", ""))[:64],
        "payload": payload,
    }
    event["event_hash"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    return event


def save_order_event(event):
    """Insert an event once. Returns (row id, duplicate)."""
    with get_connection() as conn:
        try:
            cur = conn.execute(
                """INSERT INTO dhan_order_events
                   (event_hash, dhan_client_id, order_id, correlation_id,
                    order_status, transaction_type, trading_symbol, security_id,
                    quantity, filled_qty, traded_price, order_update_time, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (event["event_hash"], event["dhan_client_id"], event["order_id"],
                 event["correlation_id"], event["order_status"], event["transaction_type"],
                 event["trading_symbol"], event["security_id"], event["quantity"],
                 event["filled_qty"], event["traded_price"], event["order_update_time"],
                 json.dumps(event["payload"], separators=(",", ":"), allow_nan=False)),
            )
            return cur.lastrowid, False
        except Exception as exc:
            if "UNIQUE constraint failed: dhan_order_events.event_hash" not in str(exc):
                raise
            row = conn.execute("SELECT id FROM dhan_order_events WHERE event_hash = ?",
                               (event["event_hash"],)).fetchone()
            return row["id"] if row else None, True


def recent_order_events(limit=100):
    limit = max(1, min(int(limit), 500))
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, order_id, correlation_id, order_status, transaction_type, "
            "trading_symbol, quantity, filled_qty, traded_price, order_update_time, received_at "
            "FROM dhan_order_events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def readiness(engine_status):
    record = get_setting("broker.dhan.connection")
    now = datetime.now(timezone.utc)
    checked_at = record.get("checked_at") if record else None
    age_hours = None
    if checked_at:
        try:
            age_hours = (now - datetime.fromisoformat(checked_at.replace("Z", "+00:00"))).total_seconds() / 3600
        except (TypeError, ValueError):
            age_hours = None
    checks = [
        {"id": "broker", "label": "Dhan account saved", "ok": bool(record)},
        {"id": "token", "label": "Dhan token checked within 24 hours", "ok": age_hours is not None and age_hours < 24},
        {"id": "postback", "label": "Dhan postback secret configured", "ok": bool(_postback_secret())},
        {"id": "engine", "label": "Engine stopped for control changes", "ok": not engine_status.get("running", False)},
        {"id": "mode", "label": "Trading mode remains paper by default", "ok": engine_status.get("mode", "paper") == "paper"},
        {"id": "limits", "label": "Risk limits are configured", "ok": all(float(value) > 0 for value in (cfg.MAX_POSITION_PCT, cfg.MAX_DAILY_LOSS_PCT, cfg.RISK_PER_TRADE_PCT))},
    ]
    return {"ready": all(item["ok"] for item in checks), "checks": checks,
            "engine": engine_status, "last_checked_at": checked_at,
            "next_action": "Configure the failing checks; live activation remains disabled until reconciliation is complete."}


def create_execution_blueprint(engine_status):
    control = Blueprint("execution", __name__)

    @control.route("/control-room")
    @require_admin_strict
    def page():
        return render_template("control_room.html", active_page="settings")

    @control.route("/api/execution/readiness")
    @require_auth
    def api_readiness():
        return jsonify(readiness(engine_status()))

    @control.route("/api/execution/events")
    @require_auth
    def api_events():
        try:
            limit = int(request.args.get("limit", 100))
        except ValueError:
            limit = 100
        return jsonify(events=recent_order_events(limit))

    @control.route("/api/webhooks/dhan/<token>", methods=["POST"])
    def dhan_postback(token):
        if not _token_ok(token):
            return jsonify(error="Webhook not configured or token invalid"), 404
        try:
            event = normalize_order_event(request.get_json(silent=True))
            record = get_setting("broker.dhan.connection")
            if not record or event["dhan_client_id"] != record.get("client_id"):
                return jsonify(error="Unknown Dhan account"), 403
            row_id, duplicate = save_order_event(event)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(accepted=True, duplicate=duplicate, event_id=row_id), 200

    return control
