"""Rate limiting + input validation middleware for Jakhade Trading Console."""

import html
import os
import re
import time
from functools import wraps
from flask import request, jsonify


# ─────────────────────────────────────────────────────────
# RATE LIMITER  (token-bucket, in-memory, per-IP)
# ─────────────────────────────────────────────────────────

class RateLimiter:
    """Lightweight in-memory token-bucket rate limiter.

    Usage::

        limiter = RateLimiter(app)

        @app.route("/api/foo")
        @limiter.limit(60)          # 60 requests per minute
        def foo(): ...
    """

    MAX_BUCKETS = 10_000

    def __init__(self, app=None):
        self._buckets: dict[str, dict] = {}  # key -> {tokens, last}
        self._app = app

    def _prune(self, now: float) -> None:
        """Drop buckets idle long enough to have refilled, so memory stays bounded."""
        stale = [k for k, b in self._buckets.items() if now - b["last"] > 120]
        for k in stale:
            self._buckets.pop(k, None)
        if len(self._buckets) >= self.MAX_BUCKETS:
            for k in sorted(self._buckets, key=lambda k: self._buckets[k]["last"])[: self.MAX_BUCKETS // 2]:
                self._buckets.pop(k, None)

    # -- decorator ----------------------------------------------------------

    def limit(self, requests_per_minute: int | None = None):
        """Return a Flask decorator that enforces *requests_per_minute*."""
        default_rpm = int(os.environ.get("RATE_LIMIT_PER_MINUTE", 60))
        rpm = requests_per_minute if requests_per_minute is not None else default_rpm

        def decorator(fn):
            @wraps(fn)
            def wrapper(*args, **kwargs):
                ip = request.remote_addr or "unknown"
                # Separate bucket per (ip, endpoint)
                bucket_key = f"{ip}:{request.endpoint}"
                now = time.monotonic()

                bucket = self._buckets.get(bucket_key)
                if bucket is None:
                    if len(self._buckets) >= self.MAX_BUCKETS:
                        self._prune(now)
                    bucket = {"tokens": float(rpm), "last": now}
                    self._buckets[bucket_key] = bucket

                # Refill tokens based on elapsed time
                elapsed = now - bucket["last"]
                bucket["tokens"] = min(
                    float(rpm),
                    bucket["tokens"] + elapsed * (rpm / 60.0),
                )
                bucket["last"] = now

                if bucket["tokens"] < 1.0:
                    # How many seconds until 1 token is available
                    retry_after = int((1.0 - bucket["tokens"]) / (rpm / 60.0)) + 1
                    return jsonify({
                        "error": "Rate limit exceeded",
                        "retry_after": retry_after,
                    }), 429

                bucket["tokens"] -= 1.0
                return fn(*args, **kwargs)

            return wrapper
        return decorator


# ─────────────────────────────────────────────────────────
# INPUT VALIDATORS
# ─────────────────────────────────────────────────────────

_SYMBOL_RE = re.compile(r"^[A-Za-z0-9\.\-\^]{1,20}$")


def validate_symbol(sym: str) -> str:
    """Return cleaned uppercase symbol or raise ValueError."""
    if not isinstance(sym, str):
        raise ValueError("Symbol must be a string")
    sym = sym.strip().upper()
    if not sym:
        raise ValueError("Symbol is required")
    if not _SYMBOL_RE.match(sym):
        raise ValueError(
            "Invalid symbol: only letters, digits, '.', '-', '^' allowed (max 20 chars)"
        )
    return sym


def validate_capital(val) -> float:
    """Return float capital between 100 and 10,000,000 or raise ValueError."""
    try:
        capital = float(val)
    except (TypeError, ValueError):
        raise ValueError("Capital must be a number")
    if capital < 100 or capital > 10_000_000:
        raise ValueError("Capital must be between 100 and 10,000,000")
    return capital


def validate_days(val) -> int:
    """Return int days between 1 and 365 or raise ValueError."""
    try:
        days = int(val)
    except (TypeError, ValueError):
        raise ValueError("Days must be an integer")
    if days < 1 or days > 365:
        raise ValueError("Days must be between 1 and 365")
    return days


def validate_simulations(val) -> int:
    """Return int simulations between 100 and 10,000 or raise ValueError."""
    try:
        sims = int(val)
    except (TypeError, ValueError):
        raise ValueError("Simulations must be an integer")
    if sims < 100 or sims > 10_000:
        raise ValueError("Simulations must be between 100 and 10,000")
    return sims


def sanitize_text(text: str, max_len: int = 1000) -> str:
    """Strip and HTML-escape text, truncating to *max_len* characters."""
    if not isinstance(text, str):
        return ""
    text = text.strip()[:max_len]
    return html.escape(text)
