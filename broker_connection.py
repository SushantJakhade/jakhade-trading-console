"""Dhan account setup; connection checks never submit orders."""

import base64
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from functools import wraps

import requests
from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from flask import Blueprint, current_app, has_app_context, jsonify, render_template, request, session

from auth import get_user
from paths import is_production
from database import get_connection, get_setting, set_setting
from middleware import RateLimiter

SETTING = "broker.dhan.connection"


class ConnectionError(ValueError):
    pass


def _fernet(secret):
    material = secret.encode() if isinstance(secret, str) else secret
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(b"jtc-broker-v1:" + material).digest()))


def cipher(for_write=False):
    """Fernet for broker credentials.

    New records are encrypted with BROKER_ENCRYPTION_KEY, which production
    requires so that rotating the session secret cannot lock saved tokens out
    and one leaked secret cannot both forge sessions and decrypt tokens.
    Records saved earlier under the session secret still decrypt.
    """
    dedicated = os.environ.get("BROKER_ENCRYPTION_KEY", "")
    session_secret = current_app.secret_key if has_app_context() else os.environ.get("FLASK_SECRET_KEY")
    if session_secret == "dev-secret-change-in-production":
        session_secret = ""
    if for_write and not dedicated and is_production():
        raise ConnectionError("Set BROKER_ENCRYPTION_KEY before saving broker credentials.")
    keys = [k for k in (dedicated, session_secret) if k]
    if not keys:
        raise ConnectionError("Set a persistent server secret before saving broker credentials.")
    return MultiFernet([_fernet(k) for k in keys])


def validate_credentials(payload):
    if not isinstance(payload, dict):
        raise ConnectionError("Enter a client ID and access token.")
    client_id, token = payload.get("client_id"), payload.get("access_token")
    if not isinstance(client_id, str) or not re.fullmatch(r"[0-9]{5,20}", client_id.strip()):
        raise ConnectionError("Client ID must contain 5 to 20 digits.")
    if not isinstance(token, str) or not 16 <= len(token.strip()) <= 8192 or any(c.isspace() for c in token.strip()):
        raise ConnectionError("Enter a valid Dhan access token.")
    return {"client_id": client_id.strip(), "access_token": token.strip()}


def check_credentials(credentials):
    try:
        response = requests.get(
            "https://api.dhan.co/v2/profile",
            headers={"access-token": credentials["access_token"], "Accept": "application/json"},
            timeout=(4, 10), allow_redirects=False,
        )
    except requests.RequestException:
        raise ConnectionError("Dhan could not be reached. Check your connection and try again.") from None
    if response.status_code in (401, 403):
        raise ConnectionError("Dhan rejected this token. Generate a new token in Dhan Web.")
    if response.status_code == 429:
        raise ConnectionError("Dhan rate limit reached. Wait before testing again.")
    if response.status_code != 200:
        raise ConnectionError("Dhan connection check failed. Try again later.")
    try:
        data = response.json()
    except ValueError:
        raise ConnectionError("Dhan returned an invalid response.") from None
    if (not isinstance(data, dict) or data.get("status") in ("failure", "error")
            or str(data.get("dhanClientId", "")) != credentials["client_id"]):
        raise ConnectionError("The access token does not match this Dhan client ID, or was rejected.")
    return {key: str(data.get(key, "Unknown"))[:200]
            for key in ("tokenValidity", "activeSegment", "dataPlan")}


def stored_credentials(record):
    try:
        return validate_credentials(json.loads(cipher().decrypt(record["encrypted"].encode())))
    except (InvalidToken, KeyError, TypeError, ValueError):
        raise ConnectionError("Saved credentials cannot be read. Reconnect this account.") from None


def load_saved_credentials():
    """Load the configured account for an explicitly started live engine."""
    record = get_setting(SETTING)
    return stored_credentials(record) if record else None


def admin_only(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        user = get_user(session.get("user", ""))
        # Same rule as auth.current_user: a session issued before the last
        # password change is no longer valid.
        if not user or session.get("sv", 0) != user.get("session_version", 0):
            return jsonify(error="Sign in to manage broker connections."), 401
        if user.get("role") != "admin":
            return jsonify(error="Only an administrator can manage broker connections."), 403
        return fn(*args, **kwargs)
    return wrapped


def create_broker_blueprint(engine_status):
    broker = Blueprint("broker", __name__)
    limiter = RateLimiter()

    @broker.after_request
    def no_cache(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    @broker.errorhandler(ConnectionError)
    def connection_error(error):
        return jsonify(error=str(error), success=False), 400

    @broker.route("/broker")
    @admin_only
    def page():
        return render_template("broker.html", active_page="settings")

    @broker.route("/api/broker/dhan", methods=["GET", "POST", "DELETE"])
    @admin_only
    @limiter.limit(20)
    def connection():
        runtime = engine_status()
        record = get_setting(SETTING)
        if request.method == "GET":
            return jsonify(configured=bool(record), client_id=record.get("client_id", "") if record else "",
                           profile=record.get("profile", {}) if record else {},
                           checked_at=record.get("checked_at") if record else None,
                           engine=runtime, live_activation_available=False)
        if runtime["mode"] == "live":
            return jsonify(error="Stop the live engine before replacing or removing its connection."), 409
        if request.method == "DELETE":
            set_setting(SETTING, None)
            return jsonify(success=True)
        credentials = validate_credentials(request.get_json(silent=True))
        profile = check_credentials(credentials)
        encrypted = cipher(for_write=True).encrypt(json.dumps(credentials).encode()).decode()
        set_setting(SETTING, {"client_id": credentials["client_id"], "encrypted": encrypted,
                              "profile": profile, "checked_at": datetime.now(timezone.utc).isoformat()})
        return jsonify(success=True, profile=profile)

    @broker.route("/api/broker/dhan/test", methods=["POST"])
    @broker.route("/api/dhan/test", methods=["POST"])
    @admin_only
    @limiter.limit(10)
    def test():
        payload = request.get_json(silent=True)
        if payload == {"use_saved": True}:
            record = get_setting(SETTING)
            if not record:
                raise ConnectionError("No Dhan account is saved.")
            credentials = stored_credentials(record)
        else:
            credentials = validate_credentials(payload)
        profile = check_credentials(credentials)
        checked_at = datetime.now(timezone.utc).isoformat()
        if payload == {"use_saved": True}:
            updated = {**record, "profile": profile, "checked_at": checked_at}
            with get_connection() as conn:
                changed = conn.execute(
                    "UPDATE user_settings SET value = ?, updated_at = ? WHERE key = ? AND value = ?",
                    (json.dumps(updated), checked_at, SETTING, json.dumps(record)),
                ).rowcount
            if not changed:
                return jsonify(error="The saved connection changed during this check. Refresh and retry."), 409
        return jsonify(success=True, profile=profile, checked_at=checked_at,
                       account_name="Dhan Account")

    return broker
