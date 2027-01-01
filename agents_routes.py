"""AI Trading Desk routes: the /agents page and its JSON API.

A run takes one to three minutes and a dozen model calls, so it runs on a
small background pool and the page polls its state. State lives in SQLite
(agent_runs), so any gunicorn worker can answer the polls.

Spending is capped before a run starts: a daily USD budget for the whole
console, a daily run count per user and a limit on concurrent runs.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor

from flask import Blueprint, g, jsonify, render_template, request

import ta_data
import ta_desk
import ta_llm
from auth import require_auth
from logger import get_logger
from middleware import validate_capital, validate_symbol

log = get_logger("agents_routes")

_RUN_ID = re.compile(r"^[0-9a-f]{16}$")


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def limits() -> dict:
    return {
        "daily_budget_usd": _env_float("AGENTS_DAILY_BUDGET_USD", 15),
        "daily_runs_per_user": int(_env_float("AGENTS_DAILY_RUNS_PER_USER", 10)),
        "max_concurrent": max(1, int(_env_float("AGENTS_MAX_CONCURRENT", 2))),
        # A free-tier Gemini key costs nothing unless a price is configured.
        "estimated_run_cost_usd": (_env_float("AGENTS_EST_RUN_COST_USD", 0.0)
                                   if ta_llm.provider() == "gemini" and not os.environ.get("AGENTS_GEMINI_PRICE_IN")
                                   else _env_float("AGENTS_EST_RUN_COST_USD", 1.5)),
    }


# Replaceable in tests: the model gateway and how jobs are scheduled.
gateway_factory = ta_llm.make_gateway
fetchers_factory = ta_data.Fetchers
_pool = ThreadPoolExecutor(max_workers=limits()["max_concurrent"], thread_name_prefix="desk-run")


def submit(fn, *args):
    return _pool.submit(fn, *args)


def _run_job(run_id: str, symbol: str, params: dict, portfolio: dict):
    store = ta_desk.RunStore()
    try:
        gateway = gateway_factory()
        fetchers = fetchers_factory()
        # Memory first, as upstream: settle what is due so its lessons reach this run.
        try:
            ta_desk.settle_due(store, fetchers.daily, gateway, max_items=5)
        except Exception as e:  # memory must never block a run
            log.warning(f"settlement before run {run_id} failed: {e}")
        desk = ta_desk.DeskRun(run_id, symbol, gateway, store, capital=params["capital"],
                               debate_rounds=params["debate_rounds"], risk_rounds=params["risk_rounds"],
                               portfolio=portfolio, fetchers=fetchers,
                               lessons=ta_desk.lessons_for(store, symbol))
        desk.execute()
    except Exception:
        log.exception(f"desk job {run_id} crashed")
        store.update(run_id, status="failed", error="Internal error", finished_at=ta_desk._now_iso())


def create_agents_blueprint(limit, portfolio_for):
    """`limit` is the app RateLimiter.limit; `portfolio_for(symbol)` describes the book's holdings."""
    bp = Blueprint("agents", __name__)

    @bp.route("/agents")
    @require_auth
    def agents_page():
        return render_template("agents.html", active_page="agents")

    @bp.route("/api/agents/status")
    @limit(60)
    def api_status():
        store = ta_desk.RunStore()
        store.reap_stale()
        spent, runs = store.spent_today()
        _, mine = store.spent_today(getattr(g, "user", None))
        lim = limits()
        return jsonify({
            "configured": ta_llm.is_configured(),
            "provider": ta_llm.provider(),
            "model": ta_llm.configured_model(),
            "setup_hint": ta_llm.setup_hint(),
            "limits": lim,
            "spent_today_usd": round(spent, 4),
            "runs_today": runs,
            "my_runs_today": mine,
            "running": store.running_count(),
            "average_run_cost_usd": store.average_cost(),
            "default_capital": ta_desk.default_capital(),
            "risk_per_idea_pct": ta_desk.DESK_RISK_PER_IDEA_PCT * 100,
            "max_position_pct": ta_desk.DESK_MAX_POSITION_PCT * 100,
        })

    @bp.route("/api/agents/runs", methods=["GET", "POST"])
    @limit(30)
    def api_runs():
        store = ta_desk.RunStore()
        if request.method == "GET":
            symbol = request.args.get("symbol")
            try:
                symbol = validate_symbol(symbol) if symbol else None
            except ValueError as e:
                return jsonify({"error": str(e)}), 400
            return jsonify({"runs": store.recent(30, symbol)})

        if not ta_llm.is_configured():
            return jsonify({"error": ta_llm.setup_hint()}), 503
        data = request.get_json(silent=True) or {}
        try:
            symbol = validate_symbol(data.get("symbol", ""))
            capital = validate_capital(data.get("capital", ta_desk.default_capital()))
            debate_rounds = int(data.get("debate_rounds", 1))
            risk_rounds = int(data.get("risk_rounds", 1))
        except (TypeError, ValueError) as e:
            return jsonify({"error": str(e)}), 400
        if not (1 <= debate_rounds <= 3 and 1 <= risk_rounds <= 3):
            return jsonify({"error": "Debate and risk rounds must be between 1 and 3."}), 400

        lim = limits()
        store.reap_stale()
        if store.running_count() >= lim["max_concurrent"]:
            return jsonify({"error": "The desk is busy with other runs; try again in a minute."}), 429
        user = getattr(g, "user", "unknown")
        _, mine = store.spent_today(user)
        if mine >= lim["daily_runs_per_user"]:
            return jsonify({"error": f"Daily limit of {lim['daily_runs_per_user']} runs reached."}), 429
        spent, _ = store.spent_today()
        average = store.average_cost()
        estimate = average if average is not None else lim["estimated_run_cost_usd"]
        if spent + estimate > lim["daily_budget_usd"]:
            return jsonify({"error": f"Today's AI budget (${lim['daily_budget_usd']:.2f}) would be exceeded; "
                                     f"${spent:.2f} spent."}), 429

        params = {"capital": capital, "debate_rounds": debate_rounds, "risk_rounds": risk_rounds}
        portfolio = portfolio_for(symbol)
        run_id = store.create(symbol, user, params)
        submit(_run_job, run_id, symbol, params, portfolio)
        return jsonify({"id": run_id, "status": "running"}), 202

    @bp.route("/api/agents/runs/<run_id>")
    @limit(120)
    def api_run(run_id):
        if not _RUN_ID.match(run_id or ""):
            return jsonify({"error": "Unknown run"}), 404
        run = ta_desk.RunStore().get(run_id)
        if not run:
            return jsonify({"error": "Unknown run"}), 404
        return jsonify(run)

    @bp.route("/api/agents/settle", methods=["POST"])
    @limit(6)
    def api_settle():
        gateway = gateway_factory() if ta_llm.is_configured() else None
        settled = ta_desk.settle_due(ta_desk.RunStore(), fetchers_factory().daily, gateway, max_items=10)
        return jsonify({"settled": settled})

    @bp.route("/api/agents/scorecard")
    @limit(30)
    def api_scorecard():
        return jsonify(ta_desk.scorecard(ta_desk.RunStore()))

    @bp.route("/api/agents/calibration")
    @limit(30)
    def api_calibration():
        """Per-agent calibration: stated confidence against how often each agent was right."""
        import desk_calibration
        return jsonify(desk_calibration.desk_calibration())

    return bp
