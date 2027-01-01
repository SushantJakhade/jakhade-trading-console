"""Production security: CSRF, session hardening, account lockout, password policy,
security headers fallback (when not behind Nginx)."""
import os
import re
import time
import secrets
import threading
from datetime import timedelta
from flask import session, request, abort

from paths import is_production


# ── Env-driven config ─────────────────────────────────────
def _bool(v, d=False):
    if v is None:
        return d
    return str(v).strip().lower() in ("1", "true", "yes", "on")


FLASK_ENV = os.environ.get("FLASK_ENV", "production").strip().lower()
IS_PROD = is_production()
CSRF_ENABLED = _bool(os.environ.get("CSRF_ENABLED"), True)
SESSION_MAX_AGE_SEC = int(os.environ.get("SESSION_MAX_AGE_SEC", 28800))
SESSION_COOKIE_SECURE = _bool(os.environ.get("SESSION_COOKIE_SECURE"), IS_PROD)
LOCKOUT_THRESHOLD = int(os.environ.get("ACCOUNT_LOCKOUT_THRESHOLD", 5))
LOCKOUT_MINUTES = int(os.environ.get("ACCOUNT_LOCKOUT_MINUTES", 15))
PASSWORD_MIN_LENGTH = int(os.environ.get("PASSWORD_MIN_LENGTH", 10))

# Pages still use inline <script> blocks and on* handlers, so scripts need
# 'unsafe-inline'. Everything else is limited to this origin plus the two CDNs
# the templates load (lightweight-charts from unpkg, Google Fonts).
CONTENT_SECURITY_POLICY = "; ".join([
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline' https://unpkg.com",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src 'self' https://fonts.gstatic.com data:",
    "img-src 'self' data: blob:",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'self'",
])

_lock = threading.Lock()


# ── Password policy ──────────────────────────────────────
_pw_rules = [
    (lambda p: len(p) >= PASSWORD_MIN_LENGTH, f"min {PASSWORD_MIN_LENGTH} chars"),
    (lambda p: bool(re.search(r"[A-Z]", p)), "uppercase letter"),
    (lambda p: bool(re.search(r"[a-z]", p)), "lowercase letter"),
    (lambda p: bool(re.search(r"[0-9]", p)), "digit"),
    (lambda p: bool(re.search(r"[^A-Za-z0-9]", p)), "symbol"),
]


def validate_password(pw):
    """Return list of failed-rule messages. Empty = OK."""
    if not isinstance(pw, str):
        return ["not a string"]
    return [msg for ok, msg in _pw_rules if not ok(pw)]


# ── Account lockout ──────────────────────────────────────
# Failed logins are counted in SQLite so every gunicorn worker sees the same
# totals. Two counters apply: one per (username, client IP), which is what a
# normal brute-force attempt hits, and a looser one per username across all
# IPs, which stops a distributed attack without letting a single client lock
# the real owner out.
ACCOUNT_LOCKOUT_GLOBAL_FACTOR = int(os.environ.get("ACCOUNT_LOCKOUT_GLOBAL_FACTOR", 10))


def lockout_username(username):
    """The key lockout counts under: same normalisation as authenticate()."""
    return (username or "").strip().lower()[:64] if isinstance(username, str) else ""


def _keys(username, ip):
    name = lockout_username(username)
    return f"u:{name}|ip:{ip or 'unknown'}", f"u:{name}"


def _window_start():
    return time.time() - LOCKOUT_MINUTES * 60


def record_login(username, ok, ip=None):
    import database
    per_ip, per_user = _keys(username, ip)
    now = time.time()
    with _lock, database.get_connection() as conn:
        conn.execute("DELETE FROM login_attempts WHERE ts < ?", (_window_start(),))
        if ok:
            conn.execute("DELETE FROM login_attempts WHERE lock_key IN (?, ?)", (per_ip, per_user))
        else:
            conn.executemany("INSERT INTO login_attempts (lock_key, ts, ok) VALUES (?, ?, 0)",
                             [(per_ip, now), (per_user, now)])


def _oldest_failure_if_locked(username, ip):
    import database
    per_ip, per_user = _keys(username, ip)
    start = _window_start()
    with _lock, database.get_connection() as conn:
        for key, limit in ((per_ip, LOCKOUT_THRESHOLD),
                           (per_user, LOCKOUT_THRESHOLD * ACCOUNT_LOCKOUT_GLOBAL_FACTOR)):
            row = conn.execute("SELECT COUNT(*), MIN(ts) FROM login_attempts "
                               "WHERE lock_key = ? AND ok = 0 AND ts >= ?", (key, start)).fetchone()
            if row[0] >= limit:
                return row[1]
    return None


def is_locked_out(username, ip=None):
    return _oldest_failure_if_locked(username, ip) is not None


def lockout_remaining_min(username, ip=None):
    oldest = _oldest_failure_if_locked(username, ip)
    if oldest is None:
        return 0
    remaining = (oldest + LOCKOUT_MINUTES * 60) - time.time()
    return max(0, int(remaining / 60) + 1)


def reset_lockouts():
    """Clear every lockout counter (tests and admin recovery)."""
    import database
    with _lock, database.get_connection() as conn:
        conn.execute("DELETE FROM login_attempts")


# ── CSRF ─────────────────────────────────────────────────
_CSRF_KEY = "_csrf_token"
_CSRF_HEADER = "X-CSRF-Token"
_CSRF_FORM = "csrf_token"
_CSRF_EXEMPT_PREFIXES = ("/login",)  # login form issues its own token check path


def csrf_token():
    tok = session.get(_CSRF_KEY)
    if not tok:
        tok = secrets.token_urlsafe(32)
        session[_CSRF_KEY] = tok
    return tok


def _csrf_verify(req):
    sent = req.headers.get(_CSRF_HEADER) or req.form.get(_CSRF_FORM)
    expected = session.get(_CSRF_KEY)
    if not expected or not sent:
        return False
    return secrets.compare_digest(sent, expected)


# ── Apply to Flask app ───────────────────────────────────
def init_app(app):
    # Session cookie hardening
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=SESSION_COOKIE_SECURE,
        PERMANENT_SESSION_LIFETIME=timedelta(seconds=SESSION_MAX_AGE_SEC),
    )

    # Expose CSRF helpers to templates
    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.before_request
    def _before():
        # Extend authenticated sessions without creating cookies for probes.
        if "user" in session:
            session.permanent = True
        # CSRF on state-changing requests
        if not CSRF_ENABLED:
            return
        if request.method not in ("POST", "PUT", "PATCH", "DELETE"):
            return
        path = request.path
        # Skip for login (auth isn't established yet; login uses plain form)
        # and health (external probes)
        if (path.startswith("/login") or path == "/api/health"
                or path.startswith("/api/webhooks/dhan/")):
            return
        if not _csrf_verify(request):
            abort(403, description="CSRF token missing or invalid")

    @app.after_request
    def _after(resp):
        # Security headers (fallback when Nginx isn't in front)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        resp.headers.setdefault("Permissions-Policy",
                                "geolocation=(), microphone=(), camera=()")
        resp.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        if IS_PROD and SESSION_COOKIE_SECURE:
            resp.headers.setdefault("Strict-Transport-Security",
                                    "max-age=31536000; includeSubDomains")
        return resp

    return app
