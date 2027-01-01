"""Authenticated stress research endpoints with owner-scoped replay records."""

import json
import sqlite3
import uuid
from datetime import datetime, timezone

from flask import Blueprint, jsonify, render_template, request, session

from auth import require_auth
from database import get_connection
from stress_lab import MODEL_VERSION, canonical, evaluate, fingerprint

stress = Blueprint("stress", __name__)


@stress.route("/stress-lab")
@require_auth
def page():
    return render_template("stress_lab.html", active_page="risk")


@stress.route("/api/stress/evaluate", methods=["POST"])
@require_auth
def preview():
    try:
        return jsonify(evaluate(request.get_json(silent=True)))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@stress.route("/api/stress/runs", methods=["GET", "POST"])
@require_auth
def runs():
    if request.method == "GET":
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT id, name, created_at, model_version FROM stress_runs WHERE owner = ? "
                "ORDER BY created_at DESC LIMIT 100", (session["user"],)
            ).fetchall()
        return jsonify(runs=[dict(r) for r in rows])
    payload = request.get_json(silent=True)
    try:
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        name = payload.get("name", "")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
            raise ValueError("Snapshot name must contain 1 to 80 characters")
        result = evaluate(payload.get("inputs"))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    run_id = str(uuid.uuid4())
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO stress_runs (id, owner, name, created_at, model_version, result_json, result_hash) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, session["user"], name.strip(), datetime.now(timezone.utc).isoformat(),
             MODEL_VERSION, canonical(result), fingerprint(result)),
        )
    return jsonify(id=run_id, result=result), 201


@stress.route("/api/stress/runs/<run_id>")
@require_auth
def replay(run_id):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM stress_runs WHERE id = ? AND owner = ?",
                           (run_id, session["user"])).fetchone()
    if row is None:
        return jsonify(error="Snapshot not found"), 404
    try:
        stored = json.loads(row["result_json"])
        if fingerprint(stored) != row["result_hash"]:
            return jsonify(error="Snapshot integrity check failed"), 409
        if row["model_version"] != MODEL_VERSION:
            return jsonify(error="Snapshot requires a different model version"), 409
        current = evaluate(stored["inputs"])
        if fingerprint(current) != row["result_hash"]:
            return jsonify(error="Replay differs from saved result"), 409
    except (ValueError, KeyError, TypeError):
        return jsonify(error="Snapshot cannot be replayed"), 409
    return jsonify(id=row["id"], name=row["name"], created_at=row["created_at"],
                   verified=True, result=current)


@stress.errorhandler(sqlite3.Error)
def storage_error(error):
    from flask import current_app
    current_app.logger.exception("Stress snapshot storage unavailable")
    return jsonify(error="Snapshot storage unavailable. Try again later."), 503
