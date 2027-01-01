"""
Jakhade Trading Console — Backend API
======================================
Flask server providing the multi-page dashboard UI and REST API.

Pages:
    GET  /                       — Dashboard (main)
    GET  /backtest               — Backtesting lab
    GET  /strategies             — Strategy lab
    GET  /journal                — Trade journal
    GET  /analytics              — Portfolio analytics
    GET  /scanner                — Market scanner
    GET  /heatmap               — Market heatmap
    GET  /multiframe            — Multi-timeframe analysis

API Endpoints:
    GET  /api/status             — Portfolio status JSON
    GET  /api/trades             — Trade history JSON
    GET  /api/signals            — Recent signals JSON
    GET  /api/equity             — Equity curve JSON
    GET  /api/strategy-stats     — Per-strategy performance breakdown
    GET  /api/watchlist          — Live prices for all symbols
    POST /api/strategy/toggle    — Enable/disable a strategy
    POST /api/watchlist/add      — Add symbol to watchlist
    POST /api/watchlist/remove   — Remove symbol from watchlist
    GET  /api/strategies         — List all strategies
    POST /api/dhan/test          — Test Dhan broker credentials
    POST /api/backtest/run       — Run backtest with parameters
    POST /api/backtest/monte-carlo — Run Monte Carlo simulation
    GET  /api/journal            — Get trade journal entries
    POST /api/journal/note       — Add note to a trade
    GET  /api/analytics/summary  — Portfolio analytics summary
    GET  /api/scanner/scan       — Run market scanner
    GET  /api/multiframe/<sym>  — Multi-timeframe analysis data
"""

from flask import Flask, jsonify, render_template, request, session, redirect, Response
from flask.json.provider import DefaultJSONProvider
from indicators import round_price
from paper_trader import PaperTradingEngine, local_time
from logger import setup_logging, get_logger
from auth import (require_auth, require_admin_strict, authenticate, create_user,
                  validate_username, list_users, update_user_password, get_user,
                  start_session)
from database import (init_db, migrate_from_json, save_audit_event,
                      get_audit_events)
import json_store
import market_calendar
import monitoring
import page_assets
import reports
import config as cfg
from paths import data_path, is_production
from risk_analytics import MIN_DAYS_FOR_RATIOS, profit_factor, yearly_ratios
import gzip
import hashlib
import html
import json
import math
import os
import re
import secrets
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from functools import lru_cache

# ── Logging ──
setup_logging()
log = get_logger("dashboard")

# ── .env loading ──
try:
    from dotenv import load_dotenv
    load_dotenv()
    log.info("Loaded .env file")
except ImportError:
    pass  # python-dotenv optional in dev

# ── Flask app ──
def _json_safe(value):
    """Swap NaN/Infinity for null and numpy scalars for Python ones."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


class _FiniteJSONProvider(DefaultJSONProvider):
    """Browsers reject NaN in JSON, so one bad quote used to blank a whole page."""

    def dumps(self, obj, **kwargs):
        return super().dumps(_json_safe(obj), **kwargs)


app = Flask(__name__)
app.json = _FiniteJSONProvider(app)
page_assets.install(app)
# Static files carry their modification time in the URL (see _static_version),
# so browsers can keep them for a week and still pick up a new release at once.
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 7 * 24 * 3600


@app.url_defaults
def _static_version(endpoint, values):
    if endpoint == "static" and "filename" in values and "v" not in values:
        try:
            values["v"] = int(os.path.getmtime(os.path.join(app.static_folder, values["filename"])))
        except OSError:
            pass


@lru_cache(maxsize=2)
def _market_closures(today):
    return market_calendar.upcoming_closures(today, extra=cfg.NSE_EXTRA_HOLIDAYS)


@lru_cache(maxsize=1)
def _usd_symbols():
    """Symbols the pages show with a dollar sign: the configured ones and the search list's."""
    from symbol_search import _OTHER_SYMBOLS
    dollars = ("US", "CRYPTO")
    return sorted({s for group in cfg.MARKET_GROUPS.values() if group["type"] in dollars for s in group["symbols"]}
                  | {s["symbol"] for s in _OTHER_SYMBOLS if s["market"] in dollars})


@app.context_processor
def _layout_context():
    """What the shared layout needs: symbols quoted in dollars, and exchange holidays."""
    return {"usd_symbols": _usd_symbols(), "market_closures": _market_closures(datetime.now().date()),
            "source_url": cfg.SOURCE_URL}


_COMPRESSIBLE = ("text/", "application/json", "application/javascript", "image/svg+xml")


@app.after_request
def _compress(resp):
    """Send no more than needed: an empty 304 when a poll would get what the
    browser already holds, gzipped text otherwise.

    nginx also compresses in the Docker setup; a console started with
    run_paper.py or plain gunicorn is served directly.
    """
    if (resp.direct_passthrough or resp.is_streamed or resp.status_code != 200
            or "Content-Encoding" in resp.headers or request.method == "HEAD"
            or not (resp.mimetype or "").startswith(_COMPRESSIBLE)):
        return resp
    body = resp.get_data()
    if request.method == "GET" and resp.mimetype == "application/json" and "Cache-Control" not in resp.headers:
        resp.headers["Cache-Control"] = "private, no-cache"        # may be kept, must be checked every time
        resp.set_etag(hashlib.blake2b(body, digest_size=12).hexdigest(), weak=True)
        resp.make_conditional(request)
        if resp.status_code == 304:
            return resp
    if len(body) < 1024 or "gzip" not in request.headers.get("Accept-Encoding", "").lower():
        return resp
    resp.set_data(gzip.compress(body, compresslevel=5))
    resp.headers["Content-Encoding"] = "gzip"
    resp.vary.add("Accept-Encoding")
    return resp


# Behind nginx every request arrives from the proxy, so per-IP rate limits and
# lockouts would share one key. TRUSTED_PROXY_HOPS tells Flask how many proxies
# to trust for X-Forwarded-For/Proto. Leave it 0 when clients connect directly,
# otherwise they could spoof their address.
_proxy_hops = int(os.environ.get("TRUSTED_PROXY_HOPS", "0") or 0)
if _proxy_hops > 0:
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=_proxy_hops, x_proto=_proxy_hops)
_secret = os.environ.get("FLASK_SECRET_KEY", "")
if not _secret or _secret.startswith("change-me") or _secret == "dev-secret-change-in-production":
    if is_production():
        log.critical("FLASK_SECRET_KEY not set in production. Refusing to start.")
        raise RuntimeError("FLASK_SECRET_KEY must be set in production")
    _secret = "dev-secret-change-in-production"
    log.warning("Using dev secret key — do NOT run in production")
app.secret_key = _secret

# Security hardening (CSRF, cookies, headers, lockout)
import security
security.init_app(app)

from stress_routes import stress
app.register_blueprint(stress)

# ── Rate limiter + validation ──
from middleware import (RateLimiter, validate_symbol, validate_capital,
                        validate_days, validate_simulations, sanitize_text)
limiter = RateLimiter(app)

from research_routes import create_research_blueprint
app.register_blueprint(create_research_blueprint(limiter.limit))

# ── Request ID + access logging ──
from flask import g
from logger import new_request_id

@app.before_request
def _assign_rid():
    g.request_id = request.headers.get("X-Request-ID") or new_request_id()
    g.user = session.get("user") if "user" in session else None


_PUBLIC_API_ENDPOINTS = {"api_health", "execution.dhan_postback"}
_ADMIN_API_ENDPOINTS = {
    "api_admin_users",
    "api_admin_reset_password",
    "api_strategy_toggle",
    "api_watchlist_add",
    "api_watchlist_remove",
    "api_telegram_test",
    "api_evolution_run",
    "api_evolution_policy",
    "api_audit_events",
    "execution.api_events",   # broker order ledger
}


def _valid_metrics_token():
    configured = os.environ.get("METRICS_TOKEN", "").strip()
    header = request.headers.get("Authorization", "")
    supplied = header[7:].strip() if header.startswith("Bearer ") else ""
    return bool(configured and supplied and secrets.compare_digest(configured, supplied))


@app.before_request
def _protect_api_surface():
    """Require a current account for every registered API except safe probes."""
    if not request.path.startswith("/api/") or request.endpoint is None:
        return None
    if request.endpoint in _PUBLIC_API_ENDPOINTS:
        if request.endpoint == "execution.dhan_postback":
            g.audit_actor = "dhan:webhook"
        return None
    if request.endpoint == "api_metrics_prom" and _valid_metrics_token():
        g.audit_actor = "metrics:scraper"
        return None

    username = session.get("user")
    user = get_user(username) if username else None
    # A password change bumps the account's session version and so signs out
    # sessions issued before it.
    if not user or session.get("sv", 0) != user.get("session_version", 0):
        if session:
            session.clear()
        return jsonify(error="Authentication required"), 401

    session["role"] = user.get("role", "user")
    g.user = user["username"]
    g.audit_actor = user["username"]
    admin_required = request.endpoint in _ADMIN_API_ENDPOINTS or (
        request.endpoint == "api_backup" and request.method == "POST"
    )
    if admin_required and user.get("role") != "admin":
        return jsonify(error="Administrator access required"), 403
    return None


@app.before_request
def _json_bodies_are_objects():
    """Every API route reads its JSON body as an object; a list, string or number
    is a client error, not something for each handler to crash on."""
    if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.path.startswith("/api/"):
        body = request.get_json(silent=True)
        if body is not None and not isinstance(body, dict):
            return jsonify(error="JSON body must be an object"), 400
    return None

@app.after_request
def _emit_rid(resp):
    resp.headers["X-Request-ID"] = getattr(g, "request_id", "")
    return resp


@app.after_request
def _audit_state_change(resp):
    if request.method not in ("POST", "PUT", "PATCH", "DELETE"):
        return resp
    actor = getattr(g, "audit_actor", None)
    if not actor or request.url_rule is None:
        return resp
    try:
        save_audit_event({
            "request_id": getattr(g, "request_id", ""),
            "actor": actor,
            "method": request.method,
            "route": request.url_rule.rule,
            "status_code": resp.status_code,
            "remote_addr": request.remote_addr,
        })
    except Exception:
        log.exception("Could not persist audit event")
    return resp

engine = None  # Set by engine_host.start (run_paper.py and gunicorn)

from broker_connection import create_broker_blueprint
app.register_blueprint(create_broker_blueprint(lambda: {
    "running": bool(engine and engine._running),
    "mode": engine.trading_mode if engine else cfg.TRADING_MODE,
}))
from execution_control import create_execution_blueprint
app.register_blueprint(create_execution_blueprint(lambda: {
    "running": bool(engine and engine._running),
    "mode": engine.trading_mode if engine else cfg.TRADING_MODE,
}))



def _desk_portfolio(symbol: str) -> dict:
    """What the console holds in `symbol`, for the AI Trading Desk's case file.

    Swing (delivery) holdings come from the SJ v2 book; an intraday engine
    position is reported but not counted, since it is closed by end of day.
    """
    out = {}
    try:
        import sj_swing
        book = sj_swing.get_book().state
        out["swing_book_cash"] = round(float(book.get("cash", 0)), 2)
        out["swing_book_open_positions"] = len(book.get("positions", {}))
        pos = book.get("positions", {}).get(symbol)
        if pos:
            out.update(held_quantity=int(pos["qty"]), held_entry_price=pos["entry_price"],
                       held_since=pos["entry_date"])
    except Exception as e:
        log.warning(f"desk portfolio: SJ book unavailable ({e})")
    if engine is not None:
        positions = engine.rm.state.positions
        out["intraday_engine_open_positions"] = len(positions)
        p = positions.get(symbol)
        if p:
            out["intraday_position"] = (f"{p['side']} {p['quantity']} @ {p['entry_price']} "
                                        "(intraday, closed by end of day)")
    return out


from agents_routes import create_agents_blueprint
app.register_blueprint(create_agents_blueprint(limiter.limit, _desk_portfolio))

# Strategy toggle state
_disabled_strategies = set()

# Trade journal notes storage
_journal_file = data_path("trade_journal.json")
# Trades of the pre-SQLite engine; read only as a fallback for old installs.
_LEGACY_STATE_FILE = data_path("portfolio_state.json")

# ── Initialize DB ──
init_db()
migrate_from_json()
log.info("Database initialized")


def init_engine(e: PaperTradingEngine):
    global engine
    engine = e
    engine.rm.on_event = alert_mgr.trade_event
    log.info("Trading engine connected")


# ─────────────────────────────────────────────────────────
# AUTH ROUTES
# ─────────────────────────────────────────────────────────

def _internal_error(exc, message="Internal error"):
    """500 response that logs the exception but never returns its text, which
    can carry file paths, SQL or upstream API details."""
    log.error(f"{message}: {exc!r}", exc_info=exc)
    return jsonify({"error": f"{message}. See the server log.",
                    "request_id": getattr(g, "request_id", "")}), 500


@app.route("/login", methods=["GET", "POST"])
@limiter.limit(10)
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        client_ip = request.remote_addr
        if security.is_locked_out(username, client_ip):
            mins = security.lockout_remaining_min(username, client_ip)
            log.warning(f"login blocked (lockout): {username}")
            return render_template("login.html",
                                   error=f"Account locked. Try again in ~{mins} min."), 429
        user = authenticate(username, password)
        security.record_login(username, bool(user), client_ip)
        if user:
            start_session(user)   # also rotates the CSRF token
            log.info(f"User '{username}' logged in")
            return redirect("/")
        log.warning(f"failed login: {username}")
        return render_template("login.html", error="Invalid username or password"), 401
    return render_template("login.html")


@app.route("/logout")
def logout():
    user = session.get("user", "unknown")
    session.clear()
    log.info(f"User '{user}' logged out")
    return redirect("/login")


# ─────────────────────────────────────────────────────────
# HEALTH CHECK + ERROR HANDLERS
# ─────────────────────────────────────────────────────────

@app.route("/favicon.ico")
def favicon():
    """Browsers request this for pages without a <link rel=icon>, such as the report."""
    return app.send_static_file("icon.svg")


@app.route("/api/health")
def api_health():
    return jsonify({
        "status": "healthy",
        "engine": engine is not None,
        "engine_running": engine is not None and engine.is_running(),
        "mode": cfg.TRADING_MODE,
        "timestamp": datetime.now().isoformat(),
    })


@app.route("/api/metrics")
@require_auth
def api_metrics():
    return jsonify(monitoring.snapshot(engine))


@app.route("/api/metrics/prom")
def api_metrics_prom():
    """Prometheus-text exposition. Unauth so scrapers can poll (bind to internal only)."""
    s = monitoring.snapshot(engine)
    lines = [
        "# HELP jtc_uptime_seconds Process uptime",
        "# TYPE jtc_uptime_seconds gauge",
        f"jtc_uptime_seconds {s['uptime_sec']}",
        "# HELP jtc_requests_total HTTP requests served",
        "# TYPE jtc_requests_total counter",
        f"jtc_requests_total {s['requests_total']}",
        "# HELP jtc_errors_total HTTP 500 errors",
        "# TYPE jtc_errors_total counter",
        f"jtc_errors_total {s['errors_total']}",
        "# HELP jtc_process_rss_mb Resident memory (MB)",
        "# TYPE jtc_process_rss_mb gauge",
        f"jtc_process_rss_mb {s['process'].get('rss_mb', 0)}",
        "# HELP jtc_engine_running 1=running",
        "# TYPE jtc_engine_running gauge",
        f"jtc_engine_running {1 if s['engine'].get('running') else 0}",
        "# HELP jtc_engine_equity Engine equity INR",
        "# TYPE jtc_engine_equity gauge",
        f"jtc_engine_equity {s['engine'].get('equity', 0)}",
        "# HELP jtc_db_trades_total Trades persisted",
        "# TYPE jtc_db_trades_total gauge",
        f"jtc_db_trades_total {s['db'].get('trades', 0) or 0}",
    ]
    return Response("\n".join(lines) + "\n", mimetype="text/plain; version=0.0.4")


@app.route("/report")
@require_auth
def report_html():
    return Response(reports.html_report(_account_trades()[0]), mimetype="text/html")


@app.route("/report.csv")
@require_auth
def report_csv():
    return Response(
        reports.csv_report(_account_trades()[0]),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=jtc_trades.csv"},
    )


@app.before_request
def _track_request():
    monitoring.incr_request()


@app.errorhandler(404)
def not_found(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Not found"}), 404
    return render_template("error.html", error_code=404, error_message="Page not found"), 404


@app.errorhandler(json_store.Unreadable)
def damaged_file(e):
    """Journal notes and calendar events: say so instead of showing, or saving over, nothing."""
    log.error("%s", e)
    return jsonify({"error": str(e)}), 503


@app.errorhandler(500)
def server_error(e):
    monitoring.incr_error()
    log.error(f"Internal server error: {e}")
    if request.path.startswith("/api/"):
        return jsonify({"error": "Internal server error"}), 500
    return render_template("error.html", error_code=500, error_message="Something went wrong"), 500


# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────

def _account_trades():
    """(closed trades, starting capital) of the running engine, or without one of the old backtest state file."""
    if engine:
        return engine.get_trades(), engine.rm.state.initial_capital
    try:
        with open(_LEGACY_STATE_FILE) as f:
            state = json.load(f)
        return state.get("trade_history", []), state.get("initial_capital", 1000)
    except (OSError, ValueError, AttributeError):
        return [], 1000


def _engine_check():
    if engine is None:
        return jsonify({"error": "Engine not initialized"}), 503
    return None


def _strategy_stats_from_trades(trades: list) -> dict:
    stats = {}
    for t in trades:
        s = t.get("strategy", "UNKNOWN")
        if s not in stats:
            stats[s] = {"trades": 0, "wins": 0, "losses": 0, "total_pnl": 0.0,
                        "gross_profit": 0.0, "gross_loss": 0.0}
        stats[s]["trades"] += 1
        pnl = t.get("pnl", 0) or 0
        stats[s]["total_pnl"] += pnl
        if pnl > 0:
            stats[s]["wins"] += 1
            stats[s]["gross_profit"] += pnl
        else:
            stats[s]["losses"] += 1
            stats[s]["gross_loss"] += abs(pnl)

    for s in stats:
        n = stats[s]["trades"]
        stats[s]["win_rate"] = round((stats[s]["wins"] / n * 100), 1) if n else 0
        stats[s]["total_pnl"] = round(stats[s]["total_pnl"], 2)
        stats[s]["profit_factor"] = profit_factor(stats[s]["gross_profit"], stats[s]["gross_loss"])
        stats[s]["avg_pnl"] = round(stats[s]["total_pnl"] / n, 2) if n else 0

    return stats


def _equity_from_trades(initial_capital, trades: list) -> list:
    equity = [round(float(initial_capital), 2)]
    for t in trades:
        equity.append(round(equity[-1] + (t.get("pnl", 0) or 0), 2))
    return equity


# Last backtest per (user, strategy set). Backtests run on an in-memory risk
# manager, so Monte Carlo and the SJ trade log read their trades from here.
_last_backtests = {}


def _remember_backtest(kind: str, stats: dict):
    _last_backtests[(session.get("user"), kind)] = stats


def _last_backtest(kind: str):
    return _last_backtests.get((session.get("user"), kind))


def _previous_close(data: dict) -> float:
    """Last close of the trading day before the newest bar, from one of the engine's price windows."""
    closes, stamps = data.get("closes", []), data.get("timestamps") or []
    for stamp, close in zip(reversed(stamps), closes[::-1]):
        if stamp[:10] < stamps[-1][:10]:
            return float(close)
    return float(closes[0]) if len(closes) else 0.0


def _watchlist_data() -> dict:
    if engine is None:
        return {}

    open_positions = set(engine.rm.state.positions.keys())
    result = {}

    for sym in engine.symbols:
        data = engine._current_data.get(sym, {})
        price = data.get("last_price", 0)
        result[sym] = {
            "price": round_price(price),
            "prev_close": round_price(_previous_close(data) or price),
            "has_position": sym in open_positions,
        }
    return result


# ─────────────────────────────────────────────────────────
# PAGE ROUTES
# ─────────────────────────────────────────────────────────

@app.route("/")
@require_auth
def dashboard():
    import workspace
    # Rendered into the page so a custom workspace paints without a flash
    # of the classic layout.
    return render_template("dashboard.html", active_page="dashboard",
                           workspace_layout=workspace.load_layout(session.get("user")),
                           workspace_presets=workspace.presets_payload())


@app.route("/backtest")
@require_auth
def backtest_page():
    return render_template("backtest.html", active_page="backtest")


@app.route("/strategies")
@require_auth
def strategies_page():
    risk_rules = [
        ("Risk per trade", _percent(cfg.RISK_PER_TRADE_PCT)),
        ("Risk ceiling", _percent(cfg.MAX_EFFECTIVE_RISK_PCT)),
        ("Largest position", _percent(cfg.MAX_POSITION_PCT)),
        ("Open positions", f"{cfg.MAX_OPEN_TRADES} at most"),
        ("Daily loss limit", _percent(cfg.MAX_DAILY_LOSS_PCT)),
        ("Booked at target 1", _percent(cfg.PARTIAL_BOOK_AT_TARGET_1)),
        ("Trailing stop starts", f"+{_percent(cfg.TRAILING_STOP_ACTIVATE_PCT)}"),
        ("Trailing distance", _percent(cfg.TRAILING_STOP_DISTANCE_PCT)),
        ("Compounding", f"{cfg.COMPOUND_MULTIPLIER:g}x per {_percent(cfg.PROFIT_COMPOUND_STEP)} gain" if cfg.COMPOUNDING else "off"),
        ("Closed before day end", f"{cfg.EOD_EXIT_MINUTES_BEFORE_CLOSE} min"),
    ]
    return render_template("strategies.html", active_page="strategies", risk_rules=risk_rules)


@app.route("/journal")
@require_auth
def journal_page():
    return render_template("journal.html", active_page="journal")


@app.route("/analytics")
@require_auth
def analytics_page():
    return render_template("analytics.html", active_page="analytics")


@app.route("/scanner")
@require_auth
def scanner_page():
    return render_template("scanner.html", active_page="scanner")


@app.route("/heatmap")
@require_auth
def heatmap_page():
    return render_template("heatmap.html", active_page="heatmap")


@app.route("/multiframe")
@require_auth
def multiframe_page():
    return render_template("multiframe.html", active_page="multiframe")


@app.route("/risk")
@require_auth
def risk_page():
    return render_template("risk.html", active_page="risk")


@app.route("/calendar")
@require_auth
def calendar_page():
    return render_template("calendar.html", active_page="calendar")


@app.route("/settings")
@require_auth
def settings_page():
    return render_template("settings.html", active_page="settings", trading_mode=engine.trading_mode if engine else cfg.TRADING_MODE)


@app.route("/api/settings/password", methods=["POST"])
@require_auth
@limiter.limit(5)
def api_change_password():
    data = request.get_json(silent=True) or {}
    current = data.get("current_password", "")
    new_pw = data.get("new_password", "")
    confirm = data.get("confirm_password", "")

    if new_pw != confirm:
        return jsonify({"error": "Passwords don't match"}), 400
    pw_errors = security.validate_password(new_pw)
    if pw_errors:
        return jsonify({"error": f"Password policy failed: {', '.join(pw_errors)}"}), 400

    username = session.get("user")
    # A stolen session must not be able to guess the current password either.
    client_ip = request.remote_addr
    if security.is_locked_out(username, client_ip):
        return jsonify({"error": "Too many wrong passwords. Try again later."}), 429
    ok = authenticate(username, current)
    security.record_login(username, bool(ok), client_ip)
    if not ok:
        return jsonify({"error": "Current password is incorrect"}), 400

    if update_user_password(username, new_pw) is None:
        return jsonify({"error": "User not found"}), 404
    # The change signs out every other session; keep this one.
    session["sv"] = get_user(username)["session_version"]
    return jsonify({"ok": True, "message": "Password changed. Other sessions were signed out."})


@app.route("/api/admin/users", methods=["GET", "POST"])
@require_admin_strict
def api_admin_users():
    """List users or create an account; password material is never returned."""
    if request.method == "GET":
        return jsonify({"users": list_users()})

    data = request.get_json(silent=True) or {}
    try:
        username = validate_username(data.get("username"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    password = data.get("password", "")
    role = data.get("role", "user")
    errors = security.validate_password(password)
    if errors:
        return jsonify({"error": f"Password policy failed: {', '.join(errors)}"}), 400
    try:
        created = create_user(username, password, role=role)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409
    log.info("Admin '%s' created user '%s' with role '%s'", session.get("user"), username, role)
    return jsonify({"ok": True, "user": created}), 201


@app.route("/api/admin/users/<username>/password", methods=["POST"])
@require_admin_strict
def api_admin_reset_password(username):
    try:
        username = validate_username(username)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    data = request.get_json(silent=True) or {}
    password = data.get("password", "")
    errors = security.validate_password(password)
    if errors:
        return jsonify({"error": f"Password policy failed: {', '.join(errors)}"}), 400
    if update_user_password(username, password) is None:
        return jsonify({"error": "User not found"}), 404
    log.info("Admin '%s' reset password for '%s'", session.get("user"), username)
    return jsonify({"ok": True, "message": "Password reset"})


@app.route("/api/audit/events")
@require_admin_strict
@limiter.limit(60)
def api_audit_events():
    """Return a bounded operator audit trail; request bodies are never stored."""
    try:
        limit = int(request.args.get("limit", 100))
    except (TypeError, ValueError):
        return jsonify({"error": "limit must be an integer"}), 400
    return jsonify({"events": get_audit_events(limit)})


# ─────────────────────────────────────────────────────────
# EXISTING API ROUTES
# ─────────────────────────────────────────────────────────

@app.route("/api/status")
@limiter.limit(60)
def api_status():
    err = _engine_check()
    if err:
        return err
    return jsonify(engine.get_status())


@app.route("/api/trades")
@limiter.limit(60)
def api_trades():
    err = _engine_check()
    if err:
        return err
    return jsonify(engine.get_trades())


@app.route("/api/signals")
@limiter.limit(60)
def api_signals():
    err = _engine_check()
    if err:
        return err
    return jsonify(engine.get_signals())


@app.route("/api/tribunal")
@limiter.limit(60)
def api_tribunal():
    """Recent Trade Tribunal verdicts with per-desk votes and dissent."""
    err = _engine_check()
    if err:
        return err
    return jsonify(engine.get_tribunal())


def _epoch(ts):
    """Epoch seconds for an engine timestamp ("YYYY-MM-DD HH:MM:SS", local)."""
    try:
        return int(datetime.fromisoformat(str(ts)).timestamp())
    except (TypeError, ValueError):
        return None


@app.route("/api/equity")
@limiter.limit(60)
def api_equity():
    err = _engine_check()
    if err:
        return err
    return jsonify([{**p, "time": _epoch(p.get("timestamp"))} for p in engine.get_equity_curve()])


@app.route("/api/strategy-stats")
@limiter.limit(60)
def api_strategy_stats():
    err = _engine_check()
    if err:
        return err
    trades = engine.get_trades()
    return jsonify(_strategy_stats_from_trades(trades))


@app.route("/api/watchlist")
@limiter.limit(60)
def api_watchlist():
    return jsonify(_watchlist_data())


_STRATEGY_IDS = ("ORB", "VWAP_ST", "RSI_MOM", "BB_SQZ", "MACD_X", "MEAN_REV", "SCALP", "MOM_BRK", "SJ_ALGO")


@app.route("/api/strategy/toggle", methods=["POST"])
@limiter.limit(60)
def api_strategy_toggle():
    data = request.get_json(silent=True) or {}
    name = str(data.get("strategy") or "").upper()
    enabled = bool(data.get("enabled", True))

    if not name:
        return jsonify({"error": "strategy name required"}), 400
    if name not in _STRATEGY_IDS:
        return jsonify({"error": f"Unknown strategy {name[:40]!r}"}), 400

    if enabled:
        _disabled_strategies.discard(name)
    else:
        _disabled_strategies.add(name)

    if engine:
        engine.set_disabled_strategies(_disabled_strategies)

    return jsonify({
        "strategy": name,
        "enabled": enabled,
        "disabled": list(_disabled_strategies),
    })


@app.route("/api/watchlist/add", methods=["POST"])
@limiter.limit(60)
def api_watchlist_add():
    data = request.get_json(silent=True) or {}
    try:
        symbol = validate_symbol(data.get("symbol", ""))
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    if engine is None:
        return jsonify({"ok": False, "error": "Engine not ready"}), 503
    return jsonify(engine.add_symbol(symbol))


@app.route("/api/watchlist/remove", methods=["POST"])
@limiter.limit(60)
def api_watchlist_remove():
    data = request.get_json(silent=True) or {}
    try:
        symbol = validate_symbol(data.get("symbol", ""))
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    if engine is None:
        return jsonify({"ok": False, "error": "Engine not ready"}), 503
    return jsonify(engine.remove_symbol(symbol))


def _percent(share: float) -> str:
    return f"{share * 100:g}%"


def _strategy_rules() -> list:
    """Every strategy with the numbers it runs on, read from config so that the page cannot drift from the code.

    `levels` is stop, first target, second target; for SJ: stop, exit average, longest hold.
    """
    intraday = [
        ("ORB", "Opening Range Breakout", "Breakout", (cfg.ORB_STOP_LOSS_PCT, cfg.ORB_TARGET_1_PCT, cfg.ORB_TARGET_2_PCT),
         f"Trades a break of the first {cfg.ORB_PERIOD_MINUTES} minutes' range when volume is {cfg.ORB_VOLUME_MULTIPLIER:g}x the "
         f"average or more. One trade a day, none after the first {cfg.ORB_MAX_ENTRY_TIME_MINUTES} minutes."),
        ("VWAP_ST", "VWAP + SuperTrend", "Trend", (cfg.VST_STOP_LOSS_PCT, cfg.VST_TARGET_1_PCT, cfg.VST_TARGET_2_PCT),
         "Enters when the SuperTrend flips and the price is on the same side of VWAP, with RSI not yet stretched."),
        ("RSI_MOM", "RSI Divergence", "Reversal", (cfg.MOM_STOP_LOSS_PCT, cfg.MOM_TARGET_PCT * 0.5, cfg.MOM_TARGET_PCT),
         f"Looks for a reversal: RSI turns before the price does, and the {cfg.MOMENTUM_EMA_FAST}/{cfg.MOMENTUM_EMA_SLOW} EMAs agree."),
        ("BB_SQZ", "Bollinger Squeeze", "Volatility", (cfg.BB_STOP_LOSS_PCT, cfg.BB_TARGET_1_PCT, cfg.BB_TARGET_2_PCT),
         f"Waits for {cfg.BB_SQUEEZE_LOOKBACK} quiet bars, then follows the breakout out of the Bollinger Bands."),
        ("MACD_X", "MACD Crossover", "Trend", (cfg.MACD_STOP_LOSS_PCT, cfg.MACD_TARGET_1_PCT, cfg.MACD_TARGET_2_PCT),
         f"The MACD line crosses its signal line on {cfg.MACD_MIN_RVOL:g}x the average volume or more."),
        ("MEAN_REV", "Mean Reversion", "Reversal", (cfg.MR_STOP_LOSS_PCT, cfg.MR_TARGET_1_PCT, cfg.MR_TARGET_2_PCT),
         f"Fades extremes: stochastic below {cfg.MR_OVERSOLD} or above {cfg.MR_OVERBOUGHT}, with the price outside its Bollinger Band."),
        ("SCALP", "Scalping", "Scalping", (cfg.SCALP_STOP_LOSS_PCT, cfg.SCALP_TARGET_1_PCT, cfg.SCALP_TARGET_2_PCT),
         f"A fast EMA({cfg.SCALP_EMA_FAST}/{cfg.SCALP_EMA_SLOW}) cross in a strong trend (ADX above {cfg.SCALP_MIN_ADX}) with a move "
         f"larger than {cfg.SCALP_ATR_MULTIPLIER:g} ATR."),
        ("MOM_BRK", "Momentum Breakout", "Breakout", (cfg.MBREAK_STOP_LOSS_PCT, cfg.MBREAK_TARGET_1_PCT, cfg.MBREAK_TARGET_2_PCT),
         f"Rides a strong trend (ADX above {cfg.MBREAK_ADX_MIN}) out of its {cfg.MBREAK_LOOKBACK}-bar range on "
         f"{cfg.MBREAK_RVOL_MIN:g}x the average volume or more."),
    ]
    rules = [{"id": key, "name": name, "category": category, "desc": desc, "levels": [_percent(x) for x in levels]}
             for key, name, category, levels, desc in intraday]
    rules.append({
        "id": "SJ_ALGO", "name": "SJ Algo", "category": "Swing",
        "desc": f"SJ v2, a daily swing strategy: buys stocks that fell {-cfg.SJ_SWING_DIP_THRESHOLD * 100:g}% or more in "
                f"{cfg.SJ_SWING_DIP_LOOKBACK} days while they and NIFTY 50 are above their {cfg.SJ_SWING_TREND_SMA}-day averages. "
                "It has its own paper book on the SJ Algo page; this switch pauses its new entries.",
        "levels": [f"{cfg.SJ_SWING_STOP_ATR:g} ATR", f"{cfg.SJ_SWING_EXIT_SMA}-day avg", f"{cfg.SJ_SWING_MAX_HOLD_DAYS} days"],
    })
    return rules


@app.route("/api/strategies")
@limiter.limit(60)
def api_strategies():
    return jsonify([{**rule, "enabled": rule["id"] not in _disabled_strategies} for rule in _strategy_rules()])


# ─────────────────────────────────────────────────────────
# BACKTESTING API
# ─────────────────────────────────────────────────────────

@app.route("/api/backtest/run", methods=["POST"])
@limiter.limit(60)
def api_backtest_run():
    data = request.get_json(silent=True) or {}

    try:
        capital = validate_capital(data.get("capital", 1000))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        days = validate_days(data.get("days", 60))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    raw_symbols = data.get("symbols", ["RELIANCE", "SBIN", "TMPV", "HDFCBANK", "INFY"])
    if not isinstance(raw_symbols, list) or len(raw_symbols) == 0:
        return jsonify({"error": "symbols must be a non-empty list"}), 400
    try:
        symbols = [validate_symbol(s) for s in raw_symbols]
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    use_real = bool(data.get("use_real_data", False))

    try:
        from backtest import run_backtest
        stats = run_backtest(
            initial_capital=float(capital),
            days=int(days),
            symbols=symbols,
            verbose=False,
            use_real_data=use_real
        )

        if stats.get("error"):
            return jsonify(stats), 400

        trade_history = stats.get("trade_history", [])
        stats["equity_curve"] = _equity_from_trades(capital, trade_history)
        stats["strategy_breakdown"] = _strategy_stats_from_trades(trade_history)
        stats["honesty"] = _intraday_honesty(stats, symbols, int(days), use_real)
        _remember_backtest("all", stats)

        return jsonify(stats)
    except Exception as e:
        return _internal_error(e)


def _intraday_honesty(stats, symbols, days, use_real):
    """Honesty report for an intraday backtest; real-data runs count as research trials."""
    import honesty
    config = {"symbols": sorted(symbols), "days": days, "use_real_data": use_real}
    try:
        if use_real:
            honesty.record_trial("INTRADAY_ALL", config, None, len(stats.get("trade_history") or []),
                                 stats.get("total_trades"))
        return honesty.score_generic_backtest(stats, "INTRADAY_ALL", use_real, config)
    except Exception:
        log.exception("Honesty score failed")
        return None


@app.route("/api/backtest/monte-carlo", methods=["POST"])
@limiter.limit(60)
def api_backtest_monte_carlo():
    data = request.get_json(silent=True) or {}

    try:
        capital = validate_capital(data.get("capital", 1000))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        num_sims = validate_simulations(data.get("simulations", 1000))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    # Resample the trades of this user's last backtest; without one, fall back
    # to the paper engine's closed trades at the engine's own capital so the
    # P&L scale matches the starting balance.
    last = _last_backtest("all")
    if last:
        history, capital, source = last["trade_history"], last["initial_capital"], "backtest"
    elif engine:
        history, capital, source = engine.get_trades(), engine.rm.state.initial_capital, "paper"
    else:
        history, source = [], "none"

    trade_pnls = [t.get("pnl", 0) for t in history]
    if len(trade_pnls) < 5:
        return jsonify({"error": "Need at least 5 completed trades for Monte Carlo simulation. Run a backtest first."}), 400

    try:
        from monte_carlo import run_monte_carlo, run_walk_forward
        mc_results = run_monte_carlo(
            trade_pnls=trade_pnls,
            initial_capital=float(capital),
            num_simulations=int(num_sims),
        )
        mc_results["walk_forward"] = (
            run_walk_forward(history, float(capital)) if len(history) >= 20 else None
        )
        mc_results["source"] = source
        return jsonify(mc_results)
    except Exception as e:
        return _internal_error(e)


# ─────────────────────────────────────────────────────────
# TRADE JOURNAL API
# ─────────────────────────────────────────────────────────

@app.route("/api/journal")
@limiter.limit(60)
def api_journal():
    """Get all trades with journal notes merged."""
    note_of, rows = _note_finder(json_store.read(_journal_file, [])), []
    for i, trade in enumerate(_account_trades()[0]):
        note = note_of(i, trade)
        rows.append({**trade, "idx": i, **(_note_fields(note) if note else {})})
    return jsonify(rows)


def _note_fields(note):
    return {"notes": note.get("notes", ""), "tags": note.get("tags", []),
            "rating": note.get("rating", 0), "lessons": note.get("lessons", "")}


def _trade_key(trade):
    """What a note is filed under. A place in the list would mean another trade after the account is reset."""
    return f"{trade.get('symbol')} {trade['exit_time']}" if trade.get("exit_time") else None


def _note_finder(journal):
    """note_of(idx, trade). Notes from before they carried the trade's key are found by its place in the list."""
    by_trade = {n["trade"]: n for n in journal if n.get("trade")}
    by_place = {n.get("trade_idx"): n for n in journal if not n.get("trade")}
    return lambda idx, trade: by_trade.get(_trade_key(trade)) or by_place.get(idx)


_JOURNAL_TAG_RE = re.compile(r"[^A-Z0-9 _\-]")


def _clean_journal_tags(raw):
    """Journal tags are short uppercase labels. Anything else is dropped, so a
    tag can never carry markup into the shared journal page."""
    if raw is None:
        return None
    if not isinstance(raw, list):
        return []
    cleaned = []
    for tag in raw[:20]:
        if not isinstance(tag, str):
            continue
        tag = _JOURNAL_TAG_RE.sub("", tag.strip().upper())[:32].strip()
        if tag and tag not in cleaned:
            cleaned.append(tag)
    return cleaned


def _clean_journal_rating(raw):
    if raw is None:
        return None
    try:
        return max(0, min(5, int(raw)))
    except (TypeError, ValueError):
        return 0


@app.route("/api/journal/note", methods=["POST"])
@limiter.limit(60)
def api_journal_note():
    data = request.get_json(silent=True) or {}
    trade_idx = data.get("trade_idx")
    if isinstance(trade_idx, bool) or not isinstance(trade_idx, int) or trade_idx < 0:
        return jsonify({"error": "trade_idx must be a non-negative integer"}), 400

    # Sanitize text fields
    notes_text = sanitize_text(data.get("notes", ""))
    lessons_text = sanitize_text(data.get("lessons", ""))
    tags = _clean_journal_tags(data.get("tags"))
    rating = _clean_journal_rating(data.get("rating"))

    trades, _ = _account_trades()
    if trade_idx >= len(trades):
        return jsonify({"error": "There is no such trade"}), 404
    now = datetime.now().isoformat()
    with json_store.edit(_journal_file, []) as journal:
        entry = _note_finder(journal)(trade_idx, trades[trade_idx])
        if entry is None:
            entry = {**_note_fields({}), "created_at": now}
            journal.append(entry)
        entry.update(trade_idx=trade_idx, trade=_trade_key(trades[trade_idx]))
        if "notes" in data:              # an emptied note is a deleted one
            entry["notes"] = notes_text
        if tags is not None:
            entry["tags"] = tags
        if rating is not None:
            entry["rating"] = rating
        if "lessons" in data:
            entry["lessons"] = lessons_text
        entry["updated_at"] = now
    return jsonify({"ok": True, "note": _note_fields(entry)})


# ─────────────────────────────────────────────────────────
# PORTFOLIO ANALYTICS API
# ─────────────────────────────────────────────────────────

@app.route("/api/analytics/summary")
@limiter.limit(60)
def api_analytics_summary():
    trades, initial_capital = _account_trades()
    if not trades:
        # An empty account is a normal state, not a missing resource.
        return jsonify({"empty": True, "message": "No trade data available"})

    pnls = [t.get("pnl", 0) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [abs(p) for p in pnls if p < 0]

    # Equity curve
    equity = [initial_capital]
    running = initial_capital
    peak = initial_capital
    drawdowns = []
    for pnl in pnls:
        running += pnl
        equity.append(round(running, 2))
        if running > peak:
            peak = running
        dd = (peak - running) / peak * 100 if peak > 0 else 0
        drawdowns.append(round(dd, 2))

    # A result belongs to the day it was booked, not the day the trade was opened.
    daily_pnl = {}
    for t in trades:
        closed = local_time(t.get("exit_time") or t.get("entry_time"))
        if closed:
            day = closed.strftime("%Y-%m-%d")
            daily_pnl[day] = round(daily_pnl.get(day, 0) + t.get("pnl", 0), 2)
    ratios = yearly_ratios(daily_pnl, initial_capital)

    strategy_breakdown = _strategy_stats_from_trades(trades)

    # Side analysis
    long_trades = [t for t in trades if t.get("side") == "LONG"]
    short_trades = [t for t in trades if t.get("side") == "SHORT"]
    long_pnl = sum(t.get("pnl", 0) for t in long_trades)
    short_pnl = sum(t.get("pnl", 0) for t in short_trades)

    # Consecutive analysis
    streaks = []
    current_streak = 0
    for pnl in pnls:
        if pnl > 0:
            current_streak = max(1, current_streak + 1) if current_streak >= 0 else 1
        else:
            current_streak = min(-1, current_streak - 1) if current_streak <= 0 else -1
        streaks.append(current_streak)

    win_rate = len(wins) / len(pnls)
    avg_win = sum(wins) / len(wins) if wins else 0
    avg_loss = sum(losses) / len(losses) if losses else 0

    return jsonify({
        "total_trades": len(trades),
        "total_pnl": round(sum(pnls), 2),
        "win_rate": round(win_rate * 100, 1),
        "profit_factor": profit_factor(sum(wins), sum(losses)),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "expectancy": round(sum(pnls) / len(pnls), 2),
        "largest_win": round(max(wins), 2) if wins else 0,
        "largest_loss": round(max(losses), 2) if losses else 0,
        "max_drawdown": round(max(drawdowns), 2) if drawdowns else 0,
        "current_drawdown": round(drawdowns[-1], 2) if drawdowns else 0,
        # From daily results, as a year's worth. None until there are enough days to say.
        "sharpe_ratio": ratios["sharpe"],
        "sortino_ratio": ratios["sortino"],
        "days_covered": ratios["days"],
        "days_needed": MIN_DAYS_FOR_RATIOS,

        "equity_curve": equity,
        "drawdown_curve": drawdowns,
        "daily_pnl": daily_pnl,
        "strategy_breakdown": strategy_breakdown,

        "long_trades": len(long_trades),
        "short_trades": len(short_trades),
        "long_pnl": round(long_pnl, 2),
        "short_pnl": round(short_pnl, 2),

        "streaks": streaks,

        # P&L distribution
        "pnl_distribution": {
            "values": [round(p, 2) for p in pnls],
        },
    })


# ─────────────────────────────────────────────────────────
# MARKET SCANNER API
# ─────────────────────────────────────────────────────────

@app.route("/api/scanner/scan")
@limiter.limit(60)
def api_scanner_scan():
    """Scan all symbols for current signal strength."""
    if engine is None:
        return jsonify({"error": "Engine not initialized"}), 503

    results = []
    for sym in engine.symbols:
        data = engine._current_data.get(sym, {})
        price = data.get("last_price", 0)
        closes = data.get("closes", [])
        if len(closes) < 30:
            continue

        import numpy as np
        from indicators import rsi as calc_rsi, bollinger_bands, macd, atr, relative_volume, adx

        c = np.array(closes, dtype=float)
        h = np.array(data.get("highs", closes), dtype=float)
        l = np.array(data.get("lows", closes), dtype=float)
        v = np.array(data.get("volumes", [1] * len(closes)), dtype=float)

        rsi_vals = calc_rsi(c)
        bb = bollinger_bands(c)
        m = macd(c)
        atr_vals = atr(h, l, c)
        rvol = relative_volume(v)
        adx_r = adx(h, l, c)

        current_rsi = float(rsi_vals[-1])
        current_bb_pct = float(bb.percent_b[-1]) if not np.isnan(bb.percent_b[-1]) else 0.5
        current_rvol = float(rvol[-1])
        current_adx = float(adx_r.adx[-1])
        macd_hist = float(m.histogram[-1]) if not np.isnan(m.histogram[-1]) else 0

        # Determine signal
        signal_strength = 0
        signal_direction = "NEUTRAL"
        signals_list = []

        if current_rsi < 30:
            signal_strength += 2
            signals_list.append("RSI Oversold")
        elif current_rsi > 70:
            signal_strength -= 2
            signals_list.append("RSI Overbought")

        if current_bb_pct < 0.05:
            signal_strength += 1
            signals_list.append("Below BB Lower")
        elif current_bb_pct > 0.95:
            signal_strength -= 1
            signals_list.append("Above BB Upper")

        if macd_hist > 0:
            signal_strength += 1
        else:
            signal_strength -= 1

        if current_rvol > 1.5:
            signals_list.append(f"High Volume ({current_rvol:.1f}x)")

        if current_adx > 25:
            signals_list.append(f"Trending (ADX={current_adx:.0f})")

        if signal_strength > 0:
            signal_direction = "BULLISH"
        elif signal_strength < 0:
            signal_direction = "BEARISH"

        prev_close = _previous_close(data)
        change_pct = ((float(price) - prev_close) / prev_close * 100) if prev_close > 0 else 0

        results.append({
            "symbol": sym,
            "price": round_price(price),
            "change_pct": round(change_pct, 2),
            "rsi": round(current_rsi, 1),
            "bb_pct_b": round(current_bb_pct, 2),
            "macd_hist": round_price(macd_hist),
            "macd_pct": round(macd_hist / float(price) * 100, 4) if price else 0,
            "rvol": round(current_rvol, 1),
            "adx": round(current_adx, 1),
            "atr": round_price(atr_vals[-1]),
            "signal": signal_direction,
            "signal_strength": signal_strength,
            "signals": signals_list,
            "has_position": sym in engine.rm.state.positions,
        })

    # Sort by absolute signal strength
    results.sort(key=lambda x: abs(x["signal_strength"]), reverse=True)
    return jsonify(results)


# ─────────────────────────────────────────────────────────
# REAL MARKET DATA API
# ─────────────────────────────────────────────────────────

@app.route("/api/market/overview")
@limiter.limit(30)
def api_market_overview():
    """Real-time market overview — indices, currencies, commodities."""
    try:
        from market_data import get_market_overview
        return jsonify(get_market_overview())
    except Exception as e:
        return _internal_error(e)


@app.route("/api/market/movers")
@limiter.limit(30)
def api_market_movers():
    """Top gainers and losers from watchlist."""
    try:
        from market_data import get_top_movers
        symbols = engine.symbols if engine else None
        return jsonify(get_top_movers(symbols))
    except Exception as e:
        return _internal_error(e)


@app.route("/api/market/quote/<symbol>")
@limiter.limit(30)
def api_market_quote(symbol):
    """Detailed real-time quote for a single symbol."""
    try:
        symbol = validate_symbol(symbol)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    try:
        from market_data import get_real_quote
        return jsonify(get_real_quote(symbol))
    except Exception as e:
        return _internal_error(e)


@app.route("/api/market/history/<symbol>")
@limiter.limit(30)
def api_market_history(symbol):
    """Historical OHLCV data for charting."""
    try:
        symbol = validate_symbol(symbol)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    period = request.args.get("period", "6mo")
    interval = request.args.get("interval", "1d")
    refresh = request.args.get("refresh", "0").lower() in ("1", "true", "yes")
    try:
        from market_data import get_historical_data
        return jsonify(get_historical_data(symbol, period, interval, refresh=refresh))
    except Exception as e:
        return _internal_error(e)


@app.route("/api/market/sectors")
@limiter.limit(30)
def api_market_sectors():
    """NSE sector performance."""
    try:
        from market_data import get_sector_performance
        return jsonify(get_sector_performance())
    except Exception as e:
        return _internal_error(e)


@app.route("/api/scanner/real")
@limiter.limit(30)
def api_scanner_real():
    """Run scanner with real market data (slower but accurate)."""
    try:
        from market_data import scan_all_real
        symbols = request.args.get("symbols", "").split(",") if request.args.get("symbols") else None
        return jsonify(scan_all_real(symbols))
    except Exception as e:
        return _internal_error(e)


# ─────────────────────────────────────────────────────────
# HEATMAP API
# ─────────────────────────────────────────────────────────

_HEATMAP_PERIODS = {"1d": "d1", "5d": "w1", "1mo": "m1"}


@app.route("/api/heatmap")
def api_heatmap():
    """Each member of a group with its price and its change over the period, best first.

    NSE stocks come from the daily bars SJ keeps on disk; the other groups are fetched from Yahoo.
    """
    group, period = request.args.get("group", "nse_stocks"), request.args.get("period", "1d")
    if period not in _HEATMAP_PERIODS:
        return jsonify({"error": "period must be one of 1d, 5d, 1mo"}), 400
    if group != "sectors" and group not in cfg.MARKET_GROUPS:
        return jsonify({"error": f"Unknown group {group[:40]!r}"}), 400
    if group == "nse_stocks":
        import market_internals
        try:
            cells = market_internals.moves(_sj_history(completed=False, recent_max_age_sec=900))
        except Exception as e:
            return jsonify({"error": f"History unavailable: {e}"}), 503
    else:
        from market_data import group_moves
        cells = group_moves(group)
    column = _HEATMAP_PERIODS[period]
    return jsonify(sorted(({**cell, "change_pct": cell[column]} for cell in cells if cell[column] is not None),
                          key=lambda cell: -cell["change_pct"]))


# ─────────────────────────────────────────────────────────
# EXPORT & BACKUP API
# ─────────────────────────────────────────────────────────
from backup import export_trades_csv, export_analytics_csv, create_backup, list_backups

@app.route("/api/export/trades")
@require_auth
@limiter.limit(60)
def api_export_trades():
    """Download trade history as CSV."""
    csv_data = export_trades_csv(_account_trades()[0])
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=trades_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"}
    )


@app.route("/api/export/analytics")
@require_auth
@limiter.limit(60)
def api_export_analytics():
    """Download analytics summary as CSV."""
    # Reuse the analytics summary logic
    resp = api_analytics_summary()
    if isinstance(resp, tuple):
        return resp  # Error response
    analytics = resp.get_json()
    csv_data = export_analytics_csv(analytics)
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=analytics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"}
    )


@app.route("/api/backup", methods=["GET", "POST"])
@require_auth
@limiter.limit(60)
def api_backup():
    if request.method == "POST":
        result = create_backup()
        return jsonify(result)
    return jsonify(list_backups())



# ─────────────────────────────────────────────────────────
# ALERTS API
# ─────────────────────────────────────────────────────────

# Initialize alert system
from alerts import AlertManager, TelegramBot, PriceAlertWatcher
_telegram = TelegramBot()
alert_mgr = AlertManager(telegram=_telegram)
price_watcher = PriceAlertWatcher(alert_mgr)

if _telegram.is_configured():
    _telegram.send("⚙️ Jakhade Trading Console started")


def start_price_alerts():
    """Watch price alerts from this process, or stand by while another one does.

    Called by run_paper.py and by every gunicorn worker, never on import.
    """
    from market_data import get_quotes
    return price_watcher.start(get_quotes, _prices_move_now)


def _prices_move_now(symbol):
    """Whether this symbol's market is trading, for any symbol the chart can show."""
    from market_data import resolve_ticker
    from paper_trader import MarketType, is_market_open_for, market_type_for
    market = resolve_ticker(symbol)[1]
    if "=" in symbol:                    # currencies and futures trade day and night on weekdays
        return datetime.now(timezone.utc).weekday() < 5
    return is_market_open_for(market_type_for(symbol) if market == "INDEX" else MarketType(market))


@app.route("/api/alerts")
def api_alerts():
    limit = request.args.get("limit", 50, type=int)
    unread = request.args.get("unread", "false") == "true"
    return jsonify({
        "alerts": alert_mgr.get_alerts(limit=limit, unread_only=unread),
        "unread_count": alert_mgr.get_unread_count(),
    })


@app.route("/api/alerts/read", methods=["POST"])
def api_alerts_read():
    data = request.get_json(silent=True) or {}
    alert_id = data.get("id")
    if alert_id:
        alert_mgr.mark_read(alert_id)
    else:
        alert_mgr.mark_all_read()
    return jsonify({"ok": True})


MAX_PRICE_ALERTS = 200


def _price_alert_input(data):
    """(symbol, target) from a request body, or raise ValueError with a message."""
    symbol = validate_symbol(data.get("symbol", ""))
    try:
        target = float(data.get("target_price"))
    except (TypeError, ValueError):
        raise ValueError("target_price must be a number")
    if not math.isfinite(target) or target <= 0:
        raise ValueError("target_price must be a positive number")
    return symbol, target


@app.route("/api/alerts/price", methods=["GET", "POST", "DELETE"])
@limiter.limit(60)
def api_price_alerts():
    if request.method == "GET":
        return jsonify(price_watcher.get_active_alerts())
    data = request.get_json(silent=True) or {}
    try:
        symbol, target = _price_alert_input(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if request.method == "POST":
        if len(price_watcher.get_active_alerts()) >= MAX_PRICE_ALERTS:
            return jsonify({"error": f"At most {MAX_PRICE_ALERTS} price alerts"}), 400
        condition = data.get("condition", "above")
        price_watcher.add_alert(symbol, target, condition if isinstance(condition, str) else "above")
    else:
        price_watcher.remove_alert(symbol, target)
    return jsonify({"ok": True})


@app.route("/api/alerts/telegram/status")
def api_telegram_status():
    """Configuration check that, unlike /test, sends nothing."""
    return jsonify({"configured": _telegram.is_configured()})


@app.route("/api/alerts/telegram/test", methods=["POST"])
def api_telegram_test():
    if not _telegram.is_configured():
        return jsonify({"error": "Telegram not configured. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env"}), 400
    _telegram.send("✅ Jakhade Trading Console — Test alert working!")
    return jsonify({"ok": True})


# ─────────────────────────────────────────────────────────
# SYMBOL SEARCH / AUTOCOMPLETE API
# ─────────────────────────────────────────────────────────

@app.route("/api/symbols/search")
def api_symbol_search():
    """Autocomplete symbol search. ?q=PAT → PATELENG, PATANJALI, etc."""
    q = request.args.get("q", "").strip()[:40]
    try:
        limit = max(1, min(int(request.args.get("limit", 8)), 20))
    except ValueError:
        limit = 8
    if len(q) < 1:
        return jsonify([])
    from symbol_search import search_symbols
    return jsonify(search_symbols(q, limit=limit))


# ─────────────────────────────────────────────────────────
# SYMBOL VALIDATION API
# ─────────────────────────────────────────────────────────

@app.route("/api/symbol/validate")
@limiter.limit(30)
def api_symbol_validate():
    """Validate a stock symbol via yfinance. Returns name + price if valid."""
    sym = request.args.get("symbol", "").strip().upper()
    if not sym:
        return jsonify({"valid": False, "error": "No symbol provided"})
    try:
        sym = validate_symbol(sym)
    except ValueError as e:
        return jsonify({"valid": False, "error": str(e)}), 400

    import yfinance as yf
    from market_data import clean_history, resolve_ticker

    ticker_sym, market_type = resolve_ticker(sym)

    try:
        t = yf.Ticker(ticker_sym)
        info = t.info or {}
        hist = clean_history(t.history(period="5d"))

        if hist.empty:
            return jsonify({"valid": False, "error": "No price data found"})

        price = float(hist["Close"].iloc[-1])
        name = info.get("shortName") or info.get("longName") or sym
        exchange = info.get("exchange", "")

        return jsonify({
            "valid": True,
            "symbol": sym,
            "ticker": ticker_sym,
            "display_name": sym,
            "full_name": name,
            "price": round_price(price),
            "exchange": exchange,
            "market_type": market_type,
        })
    except Exception:
        log.exception(f"symbol validation failed for {sym}")
        return jsonify({"valid": False, "error": "Could not validate the symbol right now"})


# ─────────────────────────────────────────────────────────
# ECONOMIC CALENDAR API
# ─────────────────────────────────────────────────────────

@app.route("/api/calendar")
@limiter.limit(60)
def api_calendar():
    """Return all calendar events for a given month."""
    from economic_calendar import get_calendar
    year = request.args.get("year", datetime.now().year, type=int)
    month = request.args.get("month", datetime.now().month, type=int)
    symbols = engine.symbols if engine else None
    events = get_calendar(year, month, symbols=symbols)
    return jsonify(events)


@app.route("/api/calendar/earnings")
@limiter.limit(30)
def api_calendar_earnings():
    """Next results of the console's symbols. Slower than /api/calendar when Yahoo has to be asked."""
    from economic_calendar import get_earnings_calendar
    return jsonify(get_earnings_calendar(engine.symbols if engine else []))


_CALENDAR_CATEGORIES = ("custom", "central_bank", "economic_data", "earnings", "expiry")


@app.route("/api/calendar/event", methods=["POST"])
@limiter.limit(60)
def api_calendar_add_event():
    """Add a custom calendar event."""
    from economic_calendar import add_custom_event
    data = request.get_json(silent=True) or {}
    title = sanitize_text(data.get("title", ""))
    date = data.get("date", "")
    category = data.get("category", "custom")
    description = sanitize_text(data.get("description", ""))

    if not title or not date:
        return jsonify({"error": "title and date are required"}), 400
    # The date and category are stored and shown as given, so only exact
    # values get through: anything else could carry markup into the page.
    try:
        date = datetime.strptime(date, "%Y-%m-%d").strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return jsonify({"error": "date must be YYYY-MM-DD"}), 400
    if category not in _CALENDAR_CATEGORIES:
        return jsonify({"error": "category must be one of " + ", ".join(_CALENDAR_CATEGORIES)}), 400

    event = add_custom_event(title, date, category, description)
    if event:
        return jsonify(event)
    return jsonify({"error": "Failed to add event"}), 500


@app.route("/api/calendar/event", methods=["DELETE"])
@limiter.limit(60)
def api_calendar_remove_event():
    """Remove a custom calendar event."""
    from economic_calendar import remove_custom_event
    data = request.get_json(silent=True) or {}
    event_id = data.get("id", "")
    if isinstance(event_id, str) and remove_custom_event(event_id):
        return jsonify({"ok": True})
    return jsonify({"error": "Event not found"}), 404


# ─────────────────────────────────────────────────────────
# RISK ANALYTICS API
# ─────────────────────────────────────────────────────────

@app.route("/api/risk/summary")
@limiter.limit(60)
def api_risk_summary():
    """Combined risk analytics summary."""
    import risk_analytics as ra
    trades, initial_capital = _account_trades()
    pnls = [t.get("pnl", 0) for t in trades]

    # Equity curve
    equity = [initial_capital]
    running = initial_capital
    for p in pnls:
        running += p
        equity.append(round(running, 2))

    current_capital = equity[-1] if equity else initial_capital

    # Win/loss stats for Kelly
    wins = [p for p in pnls if p > 0]
    losses = [abs(p) for p in pnls if p < 0]
    win_rate = len(wins) / len(pnls) if pnls else 0
    avg_win = sum(wins) / len(wins) if wins else 0
    avg_loss = sum(losses) / len(losses) if losses else 0

    # VaR at multiple confidence levels
    var_90, var_95, var_99 = (ra.calculate_var(pnls, level, capital=current_capital) for level in (0.90, 0.95, 0.99))
    var_param_95 = ra.calculate_var(pnls, 0.95, "parametric", current_capital)

    cvar_95 = ra.calculate_cvar(pnls, 0.95)
    cvar_99 = ra.calculate_cvar(pnls, 0.99)
    cvar_90 = ra.calculate_cvar(pnls, 0.90)

    kelly = ra.kelly_criterion(win_rate, avg_win, avg_loss)
    dd = ra.drawdown_analysis(equity)
    score = ra.risk_score(trades, initial_capital)

    # Correlation matrix from engine price data
    price_data = {}
    if engine:
        for sym in engine.symbols:
            data = engine._current_data.get(sym, {})
            closes = data.get("closes", [])
            if len(closes) >= 20:
                price_data[sym] = closes
    corr = ra.correlation_matrix(price_data)

    return jsonify({
        "capital": round(current_capital, 2),
        "var": {
            "90": var_90,
            "95": var_95,
            "99": var_99,
            "parametric_95": var_param_95,
        },
        "cvar": {
            "90": cvar_90,
            "95": cvar_95,
            "99": cvar_99,
        },
        "kelly": kelly,
        "drawdown": dd,
        "risk_score": score,
        "correlation": corr,
        "total_trades": len(trades),
    })


@app.route("/api/risk/news-panic")
@limiter.limit(60)
def api_risk_news_panic():
    """Latest news-driven risk regime. Live trading is always advisory-only."""
    from panic_sentinel import get_sentinel
    return jsonify(get_sentinel().snapshot())


@app.route("/api/risk/position-size", methods=["POST"])
@limiter.limit(60)
def api_risk_position_size():
    """Calculate position size from risk parameters."""
    import risk_analytics as ra

    data = request.get_json(silent=True) or {}
    try:
        capital, risk_pct, entry_price, stop_loss_price = (
            float(data.get(key, default)) for key, default in
            (("capital", 0), ("risk_pct", 2), ("entry_price", 0), ("stop_loss_price", 0)))
    except (TypeError, ValueError):
        return jsonify({"error": "capital, risk_pct, entry_price and stop_loss_price must be numbers"}), 400
    if not all(math.isfinite(v) for v in (capital, risk_pct, entry_price, stop_loss_price)):
        return jsonify({"error": "capital, risk_pct, entry_price and stop_loss_price must be finite numbers"}), 400

    result = ra.position_size_calculator(capital, risk_pct, entry_price, stop_loss_price)
    return jsonify(result)


# ─────────────────────────────────────────────────────────
# MULTI-TIMEFRAME ANALYSIS API
# ─────────────────────────────────────────────────────────

@app.route("/api/multiframe/<symbol>")
@limiter.limit(30)
def api_multiframe(symbol):
    try:
        sym = validate_symbol(symbol)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    import yfinance as yf
    from market_data import clean_history, resolve_ticker
    import numpy as np
    from indicators import rsi as calc_rsi, macd, bollinger_bands, adx, ema

    ticker_sym = resolve_ticker(sym)[0]
    timeframes = [
        {"name": "Daily", "period": "6mo", "interval": "1d"},
        # Yahoo has no 4h interval: aggregate hourly bars.
        {"name": "4H", "period": "3mo", "interval": "1h", "resample": "4h"},
        {"name": "1H", "period": "5d", "interval": "1h"},
        {"name": "15M", "period": "5d", "interval": "15m"},
    ]

    results = []
    for tf in timeframes:
        try:
            t = yf.Ticker(ticker_sym)
            hist = clean_history(t.history(period=tf["period"], interval=tf["interval"]))
            if hist is not None and not hist.empty and tf.get("resample"):
                hist = hist.resample(tf["resample"], origin="start_day").agg(
                    {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
                ).dropna(subset=["Close"])
            if hist is None or hist.empty:
                results.append({"name": tf["name"], "error": "No data"})
                continue
            # Charts label time in UTC; shift by the exchange offset so bars
            # read in exchange time (09:15 for NSE, not 03:45).
            candles = [{"time": int(idx.timestamp() + idx.utcoffset().total_seconds()) if idx.utcoffset() else int(idx.timestamp()),
                        "open": round_price(row["Open"]), "high": round_price(row["High"]),
                        "low": round_price(row["Low"]), "close": round_price(row["Close"])}
                       for idx, row in hist.iterrows()]

            closes = np.array(hist["Close"].values, dtype=float)
            highs = np.array(hist["High"].values, dtype=float)
            lows = np.array(hist["Low"].values, dtype=float)

            rsi_val = float(calc_rsi(closes)[-1]) if len(closes) > 14 else 50
            m = macd(closes)
            macd_hist = float(m.histogram[-1]) if len(closes) > 26 and not np.isnan(m.histogram[-1]) else 0
            bb = bollinger_bands(closes)
            bb_pctb = float(bb.percent_b[-1]) if len(closes) > 20 and not np.isnan(bb.percent_b[-1]) else 0.5
            adx_r = adx(highs, lows, closes)
            adx_val = float(adx_r.adx[-1]) if len(closes) > 14 and not np.isnan(adx_r.adx[-1]) else 0

            trend = "UP" if closes[-1] > ema(closes, 20)[-1] else "DOWN"
            # Three readings of direction. A fall used to score as bullish here, because a low RSI and a
            # price at its lower band counted as "cheap" and the trend was not counted at all.
            signal_score = ((1 if trend == "UP" else -1) + (1 if macd_hist > 0 else -1 if macd_hist < 0 else 0)
                            + (1 if rsi_val > 55 else -1 if rsi_val < 45 else 0))
            signal = "BULLISH" if signal_score >= 2 else "BEARISH" if signal_score <= -2 else "NEUTRAL"
            stretched = "oversold" if rsi_val < 30 else "overbought" if rsi_val > 70 else None

            results.append({
                "name": tf["name"], "candles": candles,
                "indicators": {"rsi": round(rsi_val,1), "macd_hist": round_price(macd_hist), "bb_pct_b": round(bb_pctb,2), "adx": round(adx_val,1), "trend": trend},
                "signal": signal, "signal_score": signal_score, "stretched": stretched,
            })
        except Exception as e:
            log.warning(f"multiframe {sym} {tf['name']} failed: {e}")
            results.append({"name": tf["name"], "error": "No data for this timeframe"})

    signals = [r.get("signal") for r in results if "signal" in r]
    bull, bear, total = signals.count("BULLISH"), signals.count("BEARISH"), len(signals)
    lead, side = max(bull, bear), "UP" if bull > bear else "DOWN"
    if not total or bull == bear:
        confluence = "NO CLEAR DIRECTION"
    else:
        confluence = f"{'CLEAR' if lead >= 3 else 'LEANING'} {side}"
    confidence = lead / total * 100 if total else 0

    return jsonify({"symbol": sym, "timeframes": results, "confluence": confluence, "confidence": round(confidence,1), "bullish_count": bull, "bearish_count": bear, "total_timeframes": total})


# ─────────────────────────────────────────────────────────
# PORTFOLIO OPTIMIZER
# ─────────────────────────────────────────────────────────

@app.route("/optimizer")
@require_auth
def optimizer_page():
    return render_template("optimizer.html", active_page="optimizer")


# ─────────────────────────────────────────────────────────
# SELF-EVOLUTION LAB
# ─────────────────────────────────────────────────────────

@app.route("/evolution")
@require_auth
def evolution_page():
    return render_template("evolution.html", active_page="evolution")


@app.route("/api/evolution/analysis")
@require_auth
@limiter.limit(60)
def api_evolution_analysis():
    import evolution
    latest = evolution.load_latest({})
    policy = evolution.load_policy()
    if not latest:
        latest = evolution.analyze_trades(_account_trades()[0])
    latest["active_policy"] = policy
    latest["continuous"] = evolution.load_continuous_state()
    latest["automation_enabled"] = evolution.automation_enabled()
    latest["learning_plan"] = evolution.build_learning_plan(
        latest, policy, latest["continuous"]
    )
    return jsonify(latest)


@app.route("/api/evolution/memory")
@require_auth
@limiter.limit(60)
def api_evolution_memory():
    from decision_memory import memory_snapshot
    try:
        limit = int(request.args.get("limit", 50))
    except (TypeError, ValueError):
        return jsonify({"error": "limit must be an integer"}), 400
    return jsonify(memory_snapshot(limit))


@app.route("/api/evolution/run", methods=["POST"])
@require_auth
@limiter.limit(20)
def api_evolution_run():
    import evolution
    trades = _account_trades()[0]
    mode = engine.trading_mode if engine else "paper"
    report = evolution.continuous_evolve(trades, trading_mode=mode, force=True)
    if engine and (report.get("continuous") or {}).get("status") in ("updated", "rolled_back"):
        engine.reload_evolution_policy()
    return jsonify(report)


@app.route("/api/evolution/policy", methods=["POST"])
@require_admin_strict
@limiter.limit(20)
def api_evolution_policy():
    import evolution
    data = request.get_json(silent=True) or {}
    if "automatic" in data:
        automatic = evolution.set_automation_enabled(bool(data["automatic"]))
        if automatic:
            trades = _account_trades()[0]
            mode = engine.trading_mode if engine else "paper"
            report = evolution.continuous_evolve(trades, trading_mode=mode, force=True)
            saved = report.get("active_policy") or evolution.load_policy()
        else:
            saved = evolution.load_policy()
            saved["enabled"] = False
            saved = evolution.save_policy(saved)
        if engine:
            engine.reload_evolution_policy()
        return jsonify({"ok": True, "automatic": automatic, "policy": saved,
                        "continuous": evolution.load_continuous_state()})

    latest = evolution.load_latest({}) or evolution.analyze_trades(_account_trades()[0])
    policy = dict(latest.get("policy") or {})
    policy["enabled"] = bool(data.get("enabled", False))
    policy["paper_only"] = True
    saved = evolution.save_policy(policy)
    if engine:
        engine.reload_evolution_policy()
    return jsonify({"ok": True, "policy": saved})


_OPTIMIZER_CHOICE = {"conservative": "min_variance", "balanced": "balanced", "aggressive": "max_sharpe"}


@app.route("/api/optimizer/run", methods=["POST"])
@limiter.limit(30)
def api_optimizer_run():
    """Least-risk, balanced and best-Sharpe mixes of the symbols over the past two years."""
    from optimizer import MAX_SYMBOLS, diversification_score, efficient_frontier, get_returns_data, optimal_allocation
    data = request.get_json(silent=True) or {}
    try:
        raw = data.get("symbols", ["RELIANCE", "SBIN", "TCS", "HDFCBANK", "INFY"])
        if not isinstance(raw, list):
            raise ValueError("symbols must be a list")
        symbols = list(dict.fromkeys(validate_symbol(s) for s in raw))
        if not 2 <= len(symbols) <= MAX_SYMBOLS:
            raise ValueError(f"Choose between 2 and {MAX_SYMBOLS} symbols")
        capital = validate_capital(data.get("capital", 100000))
        choice = _OPTIMIZER_CHOICE.get(str(data.get("risk_tolerance", "balanced")))
        if choice is None:
            raise ValueError("risk_tolerance must be conservative, balanced or aggressive")
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    try:
        history = get_returns_data(symbols)
        if not history:
            return jsonify({"error": "Need at least 2 symbols with prices on the same days"}), 400
        names = history["symbols"]
        ef = efficient_frontier(history["returns"], per_year=history["per_year"])
        for key in _OPTIMIZER_CHOICE.values():
            ef[key]["weights"] = dict(zip(names, ef[key]["weights"]))
        recommended = ef[choice]
        return jsonify({
            "symbols": names, "missing": history["missing"], "start": history["start"], "end": history["end"], **ef,
            "recommended": recommended, "choice": choice,
            "allocation": optimal_allocation(capital, recommended["weights"], history["prices"]),
            "diversification": diversification_score(recommended["weights"], np.corrcoef(history["returns"].T)),
        })
    except Exception as e:
        log.exception("Optimizer run failed")
        return _internal_error(e)


# ─────────────────────────────────────────────────────────
# SJ ALGO DASHBOARD — Page + API
# ─────────────────────────────────────────────────────────

def _sj_news_context():
    """Return the current non-blocking news regime for SJ Algo surfaces."""
    from panic_sentinel import get_sentinel
    sentinel = get_sentinel()
    mode = getattr(engine, "trading_mode", "paper") if engine else "paper"
    return {
        "enabled": "SJ_ALGO" not in _disabled_strategies,
        "news_panic": sentinel.snapshot(),
        "entry_decision": sentinel.decision_for_new_entry(mode),
    }

@app.route("/sj")
@require_auth
def sj_algo_page():
    import sj_swing
    from dataclasses import asdict
    rules = asdict(sj_swing.SwingParams())
    defaults = {**rules, "rules": rules, "capital": cfg.SJ_SWING_CAPITAL,
                "cash_yield": cfg.SJ_SWING_CASH_YIELD, "universe_size": len(cfg.SJ_SWING_UNIVERSE)}
    return render_template("sj_algo.html", active_page="sj_algo", sj=defaults)


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if str(value).strip().lower() in ("1", "true", "yes", "on"):
        return True
    if str(value).strip().lower() in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"Expected true or false, got {value!r}")


def _sj_params(data: dict):
    """SwingParams from request overrides, validated."""
    import sj_swing
    from dataclasses import replace
    overrides = {}
    for key, cast in (("dip_threshold", float), ("slots", int), ("max_hold_days", int),
                      ("stop_atr", float), ("entry", str), ("confirm_upper_half", _as_bool),
                      ("min_breadth", int), ("panic_breadth", int), ("panic_slots", int), ("rank_by", str),
                      ("dip_lookback", int), ("exit_sma", int), ("trend_sma", int), ("market_sma", int)):
        if data.get(key) is not None:
            overrides[key] = cast(data[key])
    return replace(sj_swing.SwingParams(), **overrides).validate()


def _sj_run_options(data: dict) -> tuple:
    """(capital, rules, cash yield, cost multiplier) of a backtest request, or ValueError."""
    capital = validate_capital(data.get("capital", cfg.SJ_SWING_CAPITAL))
    cash_yield, cost_multiplier = float(data.get("cash_yield", 0.0)), float(data.get("cost_multiplier", 1.0))
    if not 0 <= cash_yield <= 0.15 or not 0 <= cost_multiplier <= 5:
        raise ValueError("cash_yield must be 0-0.15 and cost_multiplier 0-5")
    return capital, _sj_params(data), cash_yield, cost_multiplier


def _sj_history(completed=True, recent_max_age_sec=None):
    import sj_swing
    # Pages never wait for the recent-bars refresh; the scheduler's paper book does.
    hist = sj_swing.load_history(recent_max_age_sec=recent_max_age_sec, background_recent=True)
    return sj_swing.completed_only(hist) if completed else hist


@app.route("/api/sj/backtest", methods=["POST"])
@limiter.limit(30)
def api_sj_backtest():
    """SJ v2 (Quality Dip Reversal) backtest on real daily history."""
    import sj_swing
    data = request.get_json(silent=True) or {}
    try:
        capital, params, cash_yield, cost_multiplier = _sj_run_options(data)
        start = data.get("start")
        if start is not None:
            datetime.strptime(str(start), "%Y-%m-%d")
    except (TypeError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    try:
        history = _sj_history()
        stats = sj_swing.backtest(history, params, capital=capital, start=start,
                                  cash_yield=cash_yield, cost_multiplier=cost_multiplier)
    except ValueError as e:
        # The request asked for something the data cannot give, such as a start
        # date after the last bar: the caller's to fix, not an outage.
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        log.exception("SJ backtest failed")
        return jsonify({"error": f"SJ backtest unavailable: {e}"}), 503
    try:
        import tax
        stats["after_tax"] = tax.after_tax(stats)
    except Exception:
        log.exception("After-tax returns failed")
        stats["after_tax"] = None
    _remember_backtest("sj", stats)
    _record_sj_trial(params, start, stats)
    from dataclasses import asdict
    stats["passport"] = _issue_passport(
        "sj_backtest", history,
        {"params": asdict(params), "capital": capital, "start": start,
         "cash_yield": cash_yield, "cost_multiplier": cost_multiplier}, stats)
    return jsonify(stats)


@app.route("/api/sj/lab", methods=["GET", "POST"])
@limiter.limit(30)
def api_sj_lab():
    """The rules that can be mapped (GET), or the backtest over a grid of two of them (POST)."""
    import sj_lab
    if request.method == "GET":
        return jsonify({"axes": sj_lab.axes()})
    data = request.get_json(silent=True) or {}
    try:
        capital, params, cash_yield, cost_multiplier = _sj_run_options(data)
        result = sj_lab.explore(_sj_history(), str(data.get("x")), str(data.get("y")), params, capital,
                                cash_yield, cost_multiplier)
    except (TypeError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        log.exception("SJ lab failed")
        return jsonify({"error": f"SJ lab unavailable: {e}"}), 503
    tried = result.pop("tried")
    try:
        import honesty
        honesty.record_trials("SJ_SWING", tried)
    except Exception:
        log.exception("Could not record the lab's configurations")
    return jsonify(result)


def _issue_passport(kind, history, config, result, context=None):
    """Fingerprint a research result; a failure here never fails the research call."""
    try:
        import passport
        return passport.issue(kind, history, config, result, actor=session.get("user"), context=context)
    except Exception:
        log.exception("Could not issue a %s passport", kind)
        return None


def _record_sj_trial(params, start, stats):
    """Count a non-default rule set (or window) as one more configuration tried.

    The default rules are already among the research's recorded configurations.
    """
    import sj_swing
    from dataclasses import asdict
    if params == sj_swing.SwingParams() and start is None:
        return
    try:
        import honesty
        honesty.record_trial("SJ_SWING", {**asdict(params), "start": start}, stats.get("sharpe"),
                             len(stats.get("equity_curve") or []), stats.get("total_trades"))
    except Exception:
        log.exception("Could not record the SJ research trial")


_sj_scan_cache = [(None, None, None)]  # (key, frames, result), swapped atomically


def _sj_setups_payload():
    """Latest SJ v2 scan plus the news gate, or (None, error message).

    The SJ page polls setups, scan and ideas together; one scan per history
    refresh (and per minute, for the provisional flag) serves all three.
    """
    import copy
    import time
    import sj_swing
    try:
        history = _sj_history(completed=False, recent_max_age_sec=900)
        # load_history hands back the same frame objects until it refreshes
        # them; the cache keeps those frames alive so their ids stay unique.
        frames = tuple(history.items())
        key = (sj_swing.scan, tuple((sym, id(frame)) for sym, frame in frames), int(time.time() // 60))
        cached_key, _, result = _sj_scan_cache[0]
        if cached_key != key:
            result = sj_swing.scan(history)
            _sj_scan_cache[0] = (key, frames, result)
    except Exception as e:
        log.exception("SJ scan failed")
        return None, f"SJ scan unavailable: {e}"
    return {**copy.deepcopy(result), **_sj_news_context()}, None


@app.route("/api/sj/setups")
@limiter.limit(60)
def api_sj_setups():
    """Today's SJ v2 setups (provisional until the bar settles) and near misses."""
    data, error = _sj_setups_payload()
    if error:
        return jsonify({"error": error}), 503
    return jsonify(data)


@app.route("/api/sj/scan")
@limiter.limit(30)
def api_sj_scan():
    """Scanner-style rows: setups as BUY, near misses as WATCH."""
    data, error = _sj_setups_payload()
    if error:
        return jsonify({"results": [], "error": error}), 503
    rows = [{**r, "signal": "BUY"} for r in data.pop("setups")] + [{**r, "signal": "WATCH"} for r in data.pop("near")]
    return jsonify({"results": rows, **data})


@app.route("/internals")
@require_auth
def internals_page():
    return render_template("internals.html", active_page="internals")


@app.route("/api/internals")
@limiter.limit(60)
def api_internals():
    """What the stocks underneath NIFTY are doing: breadth, sectors and every stock SJ follows."""
    import market_internals
    try:
        history = _sj_history(completed=False, recent_max_age_sec=900)
    except Exception as e:
        return jsonify({"error": f"History unavailable: {e}"}), 503
    try:
        return jsonify(market_internals.report(history, request.args.get("range", "1y")))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/sj/ideas")
@limiter.limit(30)
def api_sj_ideas():
    """Today's setups as trade ideas; none while SJ_ALGO is switched off."""
    if "SJ_ALGO" in _disabled_strategies:
        # Skip the universe download: a disabled strategy has no ideas to offer.
        return jsonify({"ideas": [], **_sj_news_context()})
    data, error = _sj_setups_payload()
    if error:
        return jsonify({"ideas": [], "error": error}), 503
    data.pop("near")
    return jsonify({"ideas": data.pop("setups"), **data})


@app.route("/api/sj/book")
@limiter.limit(60)
def api_sj_book():
    """SJ v2 paper book: positions, pending orders, closed trades, equity."""
    import sj_swing
    history = sj_swing.cached_history()
    snap = sj_swing.get_book().snapshot(history)
    snap["orders"] = sj_swing.get_book().orders(history)
    snap["enabled"] = cfg.SJ_SWING_PAPER_ENABLED and "SJ_ALGO" not in _disabled_strategies
    snap["paper_enabled"] = cfg.SJ_SWING_PAPER_ENABLED
    try:
        import tax
        snap["tax"] = tax.book_estimate(snap.get("trades") or [])
    except Exception:
        log.exception("Paper-book tax estimate failed")
        snap["tax"] = None
    return jsonify(snap)


@app.route("/api/sj/brief")
@limiter.limit(60)
def api_sj_brief():
    """The evening brief as it stands now: orders for the next open, positions, market and events."""
    import evening_brief
    import sj_swing
    if not cfg.SJ_SWING_PAPER_ENABLED:
        return jsonify({"error": "The SJ paper book is switched off"}), 404
    try:
        history = _sj_history()
    except Exception as e:
        return jsonify({"error": f"History unavailable: {e}"}), 503
    news, book = _sj_news_context(), sj_swing.get_book()
    return jsonify(evening_brief.build(book, history, entries_allowed=news["enabled"] and news["entry_decision"]["allowed"],
                                       results=evening_brief.results_ahead(book, wait=False)))


_sj_validation_cache = {}


@app.route("/api/sj/validation")
@limiter.limit(20)
def api_sj_validation():
    """Robustness checks on the current data, plus the research snapshot."""
    import sj_swing
    try:
        hist = _sj_history()
    except Exception as e:
        return jsonify({"error": f"History unavailable: {e}", "research": sj_swing.RESEARCH_SNAPSHOT}), 503
    as_of = max(df.index[-1] for df in hist.values()).strftime("%Y-%m-%d")
    cached = _sj_validation_cache.get(as_of)
    if cached:
        return jsonify(cached)
    from dataclasses import asdict
    base = sj_swing.SwingParams()
    try:
        variants = sj_swing.stress_tests(hist, base)
        control = sj_swing.random_entry_control(hist)
        mkt = sj_swing.market(hist)
        start = mkt.date_strings[sj_swing.measure(mkt, base)["k0"]]
    except Exception as e:
        log.exception("SJ validation failed")
        return jsonify({"error": f"Validation unavailable: {e}", "research": sj_swing.RESEARCH_SNAPSHOT}), 503
    result = {"as_of": as_of, "start": start, "params": asdict(base), "variants": variants,
              "random_entry_control": control, "research": sj_swing.RESEARCH_SNAPSHOT}
    _sj_validation_cache.clear()
    _sj_validation_cache[as_of] = result
    return jsonify(result)


_sj_research_cache = {}


def _sj_research_payload(kind, data, build, version=None):
    """Default-rule reports are cached per data date (and `version`); custom rules run fresh."""
    import sj_swing
    try:
        params = _sj_params(data)
        capital = validate_capital(data.get("capital", cfg.SJ_SWING_CAPITAL))
    except (TypeError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    try:
        hist = _sj_history()
    except Exception as e:
        return jsonify({"error": f"History unavailable: {e}"}), 503
    as_of = max(df.index[-1] for df in hist.values()).strftime("%Y-%m-%d")
    default = params == sj_swing.SwingParams() and capital == cfg.SJ_SWING_CAPITAL
    key = (kind, as_of, version)
    if default and key in _sj_research_cache:
        return jsonify(_sj_research_cache[key])
    try:
        result = {"as_of": as_of, **build(hist, params, capital)}
    except Exception as e:
        log.exception("SJ %s failed", kind)
        return jsonify({"error": f"{kind.replace('_', ' ').capitalize()} unavailable: {e}"}), 503
    from dataclasses import asdict
    result["passport"] = _issue_passport(
        f"sj_{kind}", hist, {"params": asdict(params), "capital": capital}, result,
        context={"trials": version} if kind == "honesty" else None)
    if default:
        for old in [k for k in _sj_research_cache if k[0] == kind]:
            _sj_research_cache.pop(old, None)
        _sj_research_cache[key] = result
    return jsonify(result)


@app.route("/api/sj/ghost-ledger", methods=["GET", "POST"])
@limiter.limit(20)
def api_sj_ghost_ledger():
    """What each SJ v2 gate saved or cost: blocked setups followed to their exits."""
    import ghost_ledger
    data = (request.get_json(silent=True) or {}) if request.method == "POST" else {}
    return _sj_research_payload(
        "ghost_ledger", data,
        lambda hist, params, capital: ghost_ledger.sj_backtest_scorecard(hist, params, capital))


@app.route("/api/sj/honesty", methods=["GET", "POST"])
@limiter.limit(10)
def api_sj_honesty():
    """Backtest honesty score for SJ v2: how much of the backtest to believe."""
    import honesty
    import sj_swing
    data = (request.get_json(silent=True) or {}) if request.method == "POST" else {}

    def build(hist, params, capital):
        # The default rules share their stress variants with /api/sj/validation.
        cached = next(iter(_sj_validation_cache.values()), None) if params == sj_swing.SwingParams() else None
        return honesty.score_sj_swing(hist, params, capital,
                                      variants=cached["variants"] if cached else None,
                                      control=cached["random_entry_control"] if cached else None)
    # Each newly recorded trial lowers the deflated Sharpe, so it versions the cache.
    return _sj_research_payload("honesty", data, build, version=honesty.trial_stats("SJ_SWING")["configs"])


@app.route("/api/sj/event-stress")
@limiter.limit(20)
def api_sj_event_stress():
    """How the SJ book and its open positions fared on past days like an upcoming event.

    ?type= rbi_policy | union_budget | election_result; ?verified_only=1 drops
    event dates not confirmed against a public record.
    """
    import event_stress
    import sj_swing
    kind = request.args.get("type", "rbi_policy")
    if kind not in event_stress.EVENT_TYPES:
        return jsonify({"error": f"type must be one of {sorted(event_stress.EVENT_TYPES)}"}), 400
    try:
        verified_only = _as_bool(request.args.get("verified_only", False))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    try:
        hist = _sj_history()
    except Exception as e:
        return jsonify({"error": f"History unavailable: {e}"}), 503
    snap = sj_swing.get_book().snapshot(hist)
    positions = {sym: {"qty": p["qty"], "entry_price": p["entry_price"]} for sym, p in snap["positions"].items()}
    earnings = _earnings_within(list(positions), days=30)
    try:
        result = event_stress.study(hist, kind, positions, equity=snap["summary"]["equity"],
                                    backtest=sj_swing.backtest(hist), verified_only=verified_only,
                                    earnings=earnings)
    except Exception as e:
        log.exception("Event stress failed")
        return jsonify({"error": f"Event stress unavailable: {e}"}), 503
    result["upcoming"] = event_stress.upcoming(days=60)
    return jsonify(result)


def _earnings_within(symbols, days):
    """{symbol: date} for results due within `days`; empty when the earnings feed is unavailable."""
    if not symbols:
        return {}
    try:
        import sj_swing
        from economic_calendar import earnings_dates
        today = datetime.now().date()
        last = (today + timedelta(days=days)).isoformat()
        dates = earnings_dates([sj_swing.yahoo_ticker(sym) for sym in symbols])
        return {sym: day for sym in symbols
                if (day := dates.get(sj_swing.yahoo_ticker(sym))) and today.isoformat() <= day <= last}
    except Exception:
        log.warning("Earnings dates unavailable for the event stress test", exc_info=True)
        return {}


@app.route("/api/passports")
@limiter.limit(60)
def api_passports():
    """Recent research passports, newest first; ?kind= filters, ?limit= caps."""
    import passport
    kind = request.args.get("kind") or None
    if kind is not None and kind not in passport.RUNNERS:
        return jsonify({"error": f"kind must be one of {sorted(passport.RUNNERS)}"}), 400
    try:
        limit = int(request.args.get("limit", 30))
    except ValueError:
        return jsonify({"error": "limit must be an integer"}), 400
    return jsonify({"passports": passport.recent(kind, limit)})


_PASSPORT_ID = re.compile(r"^[0-9a-f]{16}$")


@app.route("/api/passports/<passport_id>")
@limiter.limit(60)
def api_passport(passport_id):
    """One research passport in full: data, rules, costs, code, engine and result hashes."""
    import passport
    if not _PASSPORT_ID.match(passport_id):
        return jsonify({"error": "Unknown passport"}), 404
    p = passport.get(passport_id)
    return (jsonify(p), 200) if p else (jsonify({"error": "Unknown passport"}), 404)


@app.route("/api/passports/<passport_id>/verify", methods=["POST"])
@limiter.limit(10)
def api_passport_verify(passport_id):
    """Rerun a passport on the same window of today's data and explain any drift."""
    import passport
    if not _PASSPORT_ID.match(passport_id) or passport.get(passport_id) is None:
        return jsonify({"error": "Unknown passport"}), 404
    try:
        history = _sj_history()
    except Exception as e:
        return jsonify({"error": f"History unavailable: {e}"}), 503
    try:
        return jsonify(passport.verify(passport_id, history))
    except Exception as e:
        log.exception("Passport verification failed")
        return jsonify({"error": f"Verification failed: {e}"}), 503


@app.route("/api/passports/diff")
@limiter.limit(30)
def api_passport_diff():
    """What differs between passports ?a= and ?b=: data, rules, costs, code, then results."""
    import passport
    a, b = request.args.get("a", ""), request.args.get("b", "")
    if not (_PASSPORT_ID.match(a) and _PASSPORT_ID.match(b)):
        return jsonify({"error": "a and b must be passport ids"}), 400
    try:
        return jsonify(passport.diff(a, b))
    except KeyError:
        return jsonify({"error": "Unknown passport"}), 404


@app.route("/api/ghost-ledger/live")
@limiter.limit(30)
def api_ghost_ledger_live():
    """The paper engine's gates graded from its completed counterfactual paths."""
    import ghost_ledger
    return jsonify(ghost_ledger.live_scorecard())


@app.route("/api/sj/news-panic")
@limiter.limit(60)
def api_sj_news_panic():
    """SJ-specific view of the shared, paper-only news risk gate."""
    return jsonify(_sj_news_context())


@app.route("/api/sj/chat", methods=["POST"])
@limiter.limit(30)
def api_sj_chat():
    """SJ Brain: answers about SJ v2 setups, the paper book and backtests."""
    data = request.get_json(silent=True) or {}
    msg = data.get("message")
    msg = msg.strip().lower()[:500] if isinstance(msg, str) else ""
    if not msg:
        return jsonify({"response": "Please type a message!"})
    try:
        return jsonify({"response": _sj_chat_process(msg)})
    except Exception as e:
        log.exception("SJ chat failed")
        return jsonify({"response": f"Error processing request: {html.escape(str(e))}"})


def _fmt_setup(r: dict) -> str:
    return (f"<code>{html.escape(r['symbol']):10s}</code> {r['dip_pct']:+.1f}% in 5d · "
            f"{r['depth_atr']:.1f} ATR deep · {r['vs_trend_sma_pct']:+.1f}% vs 200-DMA · ₹{r['price']:,.2f}")


def _sj_symbol_check(symbol: str) -> str:
    """Where one symbol stands against the SJ v2 rules."""
    import sj_swing
    import yfinance as yf
    from market_data import clean_history, resolve_ticker
    params = sj_swing.SwingParams()
    hist = _sj_history(completed=False)
    frame = hist.get(symbol)
    if frame is None:
        ticker, market = resolve_ticker(symbol)
        if market != "NSE":
            return f"SJ v2 trades NSE cash stocks only; <code>{html.escape(symbol)}</code> looks like {market}."
        frame = clean_history(yf.Ticker(ticker).history(period="2y", interval="1d"))
        if frame is None or frame.empty:
            return f"No daily data for <code>{html.escape(symbol)}</code>."
        frame.index = pd.to_datetime(frame.index.strftime("%Y-%m-%d"))
    panel = sj_swing.build_panel({symbol: frame, sj_swing.INDEX: hist[sj_swing.INDEX]}, params)
    k = len(panel.dates) - 1
    c, dip, sma = panel.C[k, 0], panel.dip[k, 0], panel.sma_trend[k, 0]
    checks = [
        (f"{params.dip_lookback}-day return {dip * 100:+.1f}% (needs ≤ {params.dip_threshold * 100:.0f}%)", dip <= params.dip_threshold),
        (f"Close ₹{c:,.2f} vs 200-DMA ₹{sma:,.2f}" if np.isfinite(sma) else "200-DMA not available yet", bool(np.isfinite(sma) and c > sma)),
        ("NIFTY 50 above its 200-DMA", bool(panel.market_ok[k])),
    ]
    when = panel.dates[k].strftime("%d %b %Y")
    if not sj_swing.bar_is_final(panel.dates[k]):
        when += ", intraday — final after 16:00 IST"
    lines = [f"<b>SJ v2 check — {html.escape(symbol)}</b> ({when})<br>"]
    lines += [f"{'✓' if ok else '✗'} {html.escape(text)}" for text, ok in checks]
    qualifies = all(ok for _, ok in checks)
    lines.append(f"<br><b>{html.escape(symbol)} {'qualifies as a setup' if qualifies else 'does not qualify today'}.</b>")
    if qualifies and params.stop_atr and np.isfinite(panel.atr[k, 0]):
        lines.append(f"Buy at the next open; disaster stop about ₹{c - params.stop_atr * panel.atr[k, 0]:,.2f}.")
    return "<br>".join(lines)


def _sj_chat_process(msg: str) -> str:
    import sj_swing
    if msg.startswith(("analyze ", "check ")):
        symbol = msg.split(None, 1)[1].strip().upper()
        try:
            symbol = validate_symbol(symbol)
        except ValueError as e:
            return html.escape(str(e))
        return _sj_symbol_check(symbol)

    if any(w in msg for w in ("setup", "scan", "best", "top", "pick", "idea", "signal")):
        sc = sj_swing.scan(_sj_history(completed=False, recent_max_age_sec=900))
        head = (f"<b>SJ v2 setups — {sc['as_of']}</b>{' (provisional until the bar settles at 16:00 IST)' if sc['provisional'] else ''}<br>"
                f"NIFTY 50 {'above' if sc['market']['regime_ok'] else 'below'} its 200-DMA · "
                f"{sc['market']['breadth_above_trend_pct']:.0f}% of the universe above their own<br><br>")
        if not sc["market"]["regime_ok"]:
            return head + "Market filter is off: SJ takes no new trades until NIFTY closes back above its 200-DMA."
        body = "<br>".join(_fmt_setup(r) for r in sc["setups"][:10]) or "No stock meets all three rules today."
        near = "<br>".join(_fmt_setup(r) for r in sc["near"][:5])
        return head + body + (f"<br><br><b>Close to triggering</b><br>{near}" if near else "")

    if "regime" in msg or "market" in msg:
        m = sj_swing.scan(_sj_history(completed=False, recent_max_age_sec=900))["market"]
        return (f"<b>Market regime</b><br>NIFTY 50 {m['close']:,.0f} vs 200-DMA {m['sma'] or 0:,.0f} → "
                f"<b>{'ON: new entries allowed' if m['regime_ok'] else 'OFF: no new entries'}</b><br>"
                f"{m['breadth_above_trend_pct']:.0f}% of the universe trades above its 200-DMA.")

    if any(w in msg for w in ("book", "position", "portfolio", "holding")):
        snap = sj_swing.get_book().snapshot(sj_swing.cached_history())
        sm = snap["summary"]
        rows = "<br>".join(f"<code>{html.escape(sym):10s}</code> {p['qty']} @ ₹{p['entry_price']:,.2f} · "
                           f"P&L ₹{p['unrealized_pnl']:+,.0f}" for sym, p in snap["positions"].items())
        return (f"<b>SJ paper book</b><br>Equity ₹{sm['equity']:,.0f} ({sm['return_pct']:+.2f}%) · cash ₹{sm['cash']:,.0f}<br>"
                f"{sm['open_positions']} open · {sm['closed_trades']} closed · win rate {sm['win_rate_pct']:.0f}%<br><br>"
                + (rows or "No open positions."))

    if "backtest" in msg or "performance" in msg or "stats" in msg or "summary" in msg:
        bt = _last_backtest("sj") or sj_swing.backtest(_sj_history())
        return (f"<b>SJ v2 backtest {bt['start']} → {bt['end']}</b><br>"
                f"CAGR {bt['cagr_pct']:.1f}% · Sharpe {bt['sharpe']:.2f} · Max DD {bt['max_drawdown_pct']:.1f}%<br>"
                f"{bt['total_trades']} trades · win {bt['win_rate_pct']:.0f}% · avg {bt['avg_trade_pct']:+.2f}% · t {bt['t_stat']:.1f}<br>"
                f"NIFTY buy & hold: CAGR {bt['benchmark'].get('cagr_pct', 0):.1f}% · Max DD {bt['benchmark'].get('max_drawdown_pct', 0):.1f}%<br><br>"
                "See the <b>Validation</b> tab for cost, entry and parameter stress tests.")

    if "monte" in msg or "carlo" in msg or "simulation" in msg:
        bt = _last_backtest("sj")
        if not bt or not bt.get("trade_history"):
            return "Run a backtest first, then try Monte Carlo."
        from monte_carlo import run_monte_carlo
        mc = run_monte_carlo([t["pnl"] for t in bt["trade_history"]], initial_capital=bt["initial_capital"], num_simulations=500)
        if mc.get("error"):
            return html.escape(mc["error"])
        return (f"<b>Monte Carlo (500 reshuffles of {len(bt['trade_history'])} trades)</b><br>"
                f"Expected return {mc.get('expected_return_pct', 0):.1f}% · P(profit) {mc.get('prob_profit_pct', 0):.0f}% · "
                f"mean max DD {mc.get('mean_max_drawdown', 0):.1f}% · worst case {mc.get('worst_case', 0):.1f}%")

    if "risk" in msg or "rule" in msg or "explain" in msg or "how" in msg or "why" in msg or "strategy" in msg:
        p = sj_swing.SwingParams()
        r = sj_swing.RESEARCH_SNAPSHOT
        wf = r["walk_forward"]
        why = (f"walk-forward {wf['years']}: {wf['trades']} trades, {wf['avg_trade_pct']:+.2f}% each, t {wf['t_stat']:.1f}. ")
        tested = r["cost_aware_threshold"]["per_threshold"].get(f"{p.dip_threshold * 100:.0f}%")
        if tested:
            why = (f"with full delivery costs on a ₹1 lakh book this threshold made {tested['avg_trade_pct']:+.2f}% per trade "
                   f"over {tested['trades']} trades, Sharpe {tested['sharpe']}, max drawdown {tested['max_dd_pct']}%. "
                   "Random entry days under the same filters lose money. ")
        sizing = r.get("sizing_study")
        if sizing and p.panic_breadth:
            why += (f"Sell-off sizing lifted the backtest from {sizing['equal_slots']['cagr_pct']}% to "
                    f"{sizing['sell_off_sizing']['cagr_pct']}% a year for about the same drawdown. ")
        unseen = r.get("replication", {}).get("unseen_years")
        if unseen:
            why += (f"On {unseen['years']}, years that never shaped the rules, they made {unseen['avg_trade_pct']:+.2f}% "
                    f"a trade over {unseen['trades']} trades. ")
        return ("<b>SJ v2 — Quality Dip Reversal</b><br>"
                f"Buy when a stock falls {abs(p.dip_threshold) * 100:.0f}%+ in {p.dip_lookback} days but stays above its "
                f"{p.trend_sma}-day average, and NIFTY 50 is above its own. Sell at the next open after a close above the "
                f"{p.exit_sma}-day average, after {p.max_hold_days} sessions, or on a {p.stop_atr:.0f}-ATR stop. "
                f"Up to {p.slots} positions, {'biggest falls' if p.rank_by == 'fall' else 'deepest dips in ATRs'} first, "
                f"1/{p.slots} of equity each"
                + (f" (1/{min(p.panic_slots, p.slots)} on a sell-off day, when {p.panic_breadth}+ stocks qualify together)"
                   if p.panic_breadth else "") + ".<br><br>"
                f"<b>Why:</b> {why}"
                f"SJ v1 intraday lost {abs(r['v1_intraday']['avg_net_r'])}R per trade after costs, so it was retired.")

    return ("<b>SJ Brain commands</b><br>"
            "<code>setups</code> — today's SJ v2 candidates<br>"
            "<code>analyze RELIANCE</code> — check one stock against the rules<br>"
            "<code>regime</code> — market filter status<br>"
            "<code>book</code> — paper positions and P&L<br>"
            "<code>backtest</code> — 10-year results<br>"
            "<code>monte carlo</code> — reshuffle the backtest trades<br>"
            "<code>explain</code> — how and why SJ v2 works")


# ─────────────────────────────────────────────────────────
# SJ ALGO — ADVANCED ANALYTICS API ENDPOINTS
# ─────────────────────────────────────────────────────────

@app.route("/api/sj/trade-history")
@limiter.limit(60)
def api_sj_trade_history():
    """This user's last SJ v2 backtest (stats, daily equity and trades)."""
    state = _last_backtest("sj")
    if not state:
        return jsonify({"trades": [], "trade_history": []})
    return jsonify({**state, "trades": state.get("trade_history", [])})


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sj_trades_input(data: dict) -> tuple:
    """(trades, capital) from a risk or Monte Carlo request, or ValueError.

    The page posts the backtest's own trade list back, but the route is open
    to any signed-in caller, so the shape is checked before any maths runs.
    """
    trades = data.get("trades", [])
    if not trades:
        raise ValueError("No trades provided")
    if not isinstance(trades, list) or len(trades) > 20000:
        raise ValueError("trades must be a list of at most 20,000 trades")
    if not all(isinstance(t, dict) and _finite_number(t.get("pnl", 0)) for t in trades):
        raise ValueError("every trade must be an object with a numeric pnl")
    capital = data.get("capital", 5000)
    if not _finite_number(capital) or not 0 < capital <= 1e12:
        raise ValueError("capital must be a positive number")
    return trades, float(capital)


@app.route("/api/sj/risk-analysis", methods=["POST"])
@limiter.limit(30)
def api_sj_risk_analysis():
    """Risk figures of one trade list: VaR, CVaR, Kelly, drawdown and risk score."""
    data = request.get_json(silent=True) or {}
    try:
        trades, capital = _sj_trades_input(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    equity = data.get("equity", [])
    if not isinstance(equity, list) or not all(_finite_number(v) for v in equity):
        equity = []

    import risk_analytics as ra
    pnls = [t.get("pnl", 0) for t in trades]
    wins, losses = [p for p in pnls if p > 0], [-p for p in pnls if p < 0]
    var = ra.calculate_var(pnls, 0.95, capital=capital)
    return jsonify({
        "var_analysis": {**var, "cvar_amount": ra.calculate_cvar(pnls, 0.95)},
        "kelly": ra.kelly_criterion(len(wins) / len(pnls), sum(wins) / len(wins) if wins else 0,
                                    sum(losses) / len(losses) if losses else 0),
        "drawdown": ra.drawdown_analysis(equity) if len(equity) >= 2 else None,
        "risk_score": ra.risk_score(trades, capital),
    })


@app.route("/api/sj/monte-carlo", methods=["POST"])
@limiter.limit(20)
def api_sj_monte_carlo():
    """Run Monte Carlo simulation + walk-forward validation on trade history."""
    data = request.get_json(silent=True) or {}
    try:
        trades, capital = _sj_trades_input(data)
        sims = data.get("simulations", 1000)
        if isinstance(sims, bool) or not isinstance(sims, (int, float)) or sims != int(sims):
            raise ValueError("simulations must be a whole number")
        sims = max(100, min(int(sims), 3000))
    except (ValueError, OverflowError) as e:
        return jsonify({"error": str(e)}), 400

    pnls = [t.get("pnl", 0) for t in trades]

    result = {}

    # Monte Carlo
    try:
        from monte_carlo import run_monte_carlo
        mc = run_monte_carlo(pnls, initial_capital=capital, num_simulations=sims)
        result.update(mc)
    except Exception as e:
        log.exception("SJ Monte Carlo failed")
        return _internal_error(e, "Monte Carlo failed")

    # Walk-Forward Validation
    try:
        from monte_carlo import run_walk_forward
        wf = run_walk_forward(trades, initial_capital=capital)
        result["walk_forward"] = wf
    except Exception as e:
        result["walk_forward"] = {"error": str(e)}

    return jsonify(result)


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=cfg.WEBHOOK_PORT, debug=False)
