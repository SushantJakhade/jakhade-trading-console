"""Pro chart, equity research and dashboard workspace routes."""

from flask import Blueprint, jsonify, render_template, request, session

import market_data
import research
import workspace
from auth import require_auth
from middleware import validate_symbol

MAX_QUOTES = 20
MAX_PEERS = 6


def _symbols_arg(raw: str, limit: int) -> list:
    symbols = []
    for part in (raw or "").split(","):
        if part.strip():
            sym = validate_symbol(part)
            if sym not in symbols:
                symbols.append(sym)
    return symbols[:limit]


def create_research_blueprint(limit):
    """`limit` is the app's RateLimiter.limit, shared with the other APIs."""
    bp = Blueprint("research", __name__)

    @bp.route("/chart")
    @require_auth
    def chart_page():
        return render_template("chart.html", active_page="chart")

    @bp.route("/research")
    @require_auth
    def research_page():
        return render_template("research.html", active_page="research")

    @bp.route("/api/chart/<symbol>")
    @limit(120)
    def api_chart(symbol):
        try:
            symbol = validate_symbol(symbol)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        interval = request.args.get("interval", "1d")
        if interval not in market_data.CHART_INTERVALS:
            return jsonify({"error": "interval must be one of " + ", ".join(market_data.CHART_INTERVALS)}), 400
        data = market_data.get_chart_bars(symbol, interval)
        return jsonify(data), (404 if data.get("error") else 200)

    @bp.route("/api/quotes")
    @limit(60)
    def api_quotes():
        try:
            symbols = _symbols_arg(request.args.get("symbols", ""), MAX_QUOTES)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify(market_data.get_quotes(symbols))

    @bp.route("/api/research/<symbol>")
    @limit(30)
    def api_research(symbol):
        try:
            symbol = validate_symbol(symbol)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        data = research.analyze(symbol)
        return jsonify(data), (404 if data.get("error") else 200)

    @bp.route("/api/research/<symbol>/peers")
    @limit(30)
    def api_research_peers(symbol):
        try:
            symbol = validate_symbol(symbol)
            custom = _symbols_arg(request.args.get("symbols", ""), MAX_PEERS)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        if custom:
            peers, basis = custom, "custom"
        else:
            base = research.analyze(symbol)
            if base.get("error"):
                return jsonify(base), 404
            peers = research.default_peers(symbol, base["market"], base["profile"].get("sector"))
            basis = "sector" if peers else "none"
        return jsonify({"basis": basis, "peers": research.peer_comparison(symbol, peers)})

    @bp.route("/api/workspace/layout", methods=["GET", "PUT"])
    @limit(60)
    def api_workspace_layout():
        user = session.get("user")
        if request.method == "PUT":
            try:
                layout = workspace.save_layout(user, request.get_json(silent=True))
            except ValueError as e:
                return jsonify({"error": str(e)}), 400
            return jsonify({"ok": True, "layout": layout})
        return jsonify({"layout": workspace.load_layout(user), "presets": workspace.presets_payload()})

    return bp
