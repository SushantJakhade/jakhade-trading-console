"""
Centralized logging configuration for Jakhade Trading Console.

Usage:
    from logger import setup_logging, get_logger

    setup_logging()  # Call once at app startup
    logger = get_logger("dashboard")  # Returns jtc.dashboard logger
    logger.info("Dashboard loaded")
"""

import json
import logging
import logging.handlers
import os
import re
import sys
import time
import uuid

# Request-id context (populated by Flask before_request)
try:
    from flask import g, has_request_context
except ImportError:
    def has_request_context():
        return False
    g = None


# ANSI color codes for terminal output
_COLORS = {
    logging.DEBUG:    "\033[36m",    # Cyan
    logging.INFO:     "\033[32m",    # Green
    logging.WARNING:  "\033[33m",    # Yellow
    logging.ERROR:    "\033[31m",    # Red
    logging.CRITICAL: "\033[1;31m",  # Bold Red
}
_RESET = "\033[0m"


class ColoredFormatter(logging.Formatter):
    """Formatter that adds ANSI color codes based on log level."""

    def __init__(self, fmt=None, datefmt=None):
        super().__init__(fmt=fmt, datefmt=datefmt)

    def format(self, record):
        color = _COLORS.get(record.levelno, "")
        record.color = color
        record.reset = _RESET
        return super().format(record)


class JsonFormatter(logging.Formatter):
    """Structured JSON log lines for prod log aggregators."""
    def format(self, record):
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "module": getattr(record, "module_name", record.module),
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        if has_request_context() and g is not None:
            rid = getattr(g, "request_id", None)
            if rid:
                payload["rid"] = rid
            user = getattr(g, "user", None)
            if user:
                payload["user"] = user
        return json.dumps(payload, default=str)


def setup_logging(log_level=None, log_file=None):
    """Initialize logging. Honors LOG_LEVEL + LOG_FORMAT env vars."""
    from paths import data_path
    log_file = log_file or data_path("trading_console.log")
    install_secret_redaction()
    log_level = log_level or os.environ.get("LOG_LEVEL", "INFO")
    fmt_kind = os.environ.get("LOG_FORMAT", "text").lower()

    logger = logging.getLogger("jtc")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    if logger.handlers:
        return logger

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    if fmt_kind == "json":
        console_handler.setFormatter(JsonFormatter())
    else:
        console_handler.setFormatter(ColoredFormatter(
            fmt="%(color)s[%(asctime)s] [%(levelname)s] [%(module_name)s]%(reset)s %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
    console_handler.addFilter(_ModuleNameFilter())
    console_handler.addFilter(_REDACTION)
    logger.addHandler(console_handler)

    # ── File handler (rotating: 5 MB max, 3 backups) ──
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    if fmt_kind == "json":
        file_handler.setFormatter(JsonFormatter())
    else:
        file_handler.setFormatter(logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(module_name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
    file_handler.addFilter(_ModuleNameFilter())
    file_handler.addFilter(_REDACTION)
    logger.addHandler(file_handler)

    return logger


# The Dhan postback authenticates with a secret in its URL path, and access
# logs print request paths. Mask that segment wherever the path is logged.
_SECRET_PATH = re.compile(r"(/api/webhooks/dhan/)[^\s\"'?/]+")


def redact_secrets(text: str) -> str:
    return _SECRET_PATH.sub(r"\1[redacted]", text)


class _SecretRedactionFilter(logging.Filter):
    def filter(self, record):
        try:
            message = record.getMessage()
        except Exception:
            return True
        cleaned = redact_secrets(message)
        if cleaned != message:
            record.msg, record.args = cleaned, ()
        return True


_REDACTION = _SecretRedactionFilter()


def install_secret_redaction():
    """Attach the redaction filter to the access loggers (idempotent)."""
    for name in ("werkzeug", "gunicorn.access"):
        target = logging.getLogger(name)
        if _REDACTION not in target.filters:
            target.addFilter(_REDACTION)


class _ModuleNameFilter(logging.Filter):
    """Extracts the child logger name (e.g. 'dashboard' from 'jtc.dashboard')."""

    def filter(self, record):
        name = record.name
        if "." in name:
            record.module_name = name.split(".", 1)[1]
        else:
            record.module_name = name
        return True


def new_request_id():
    return uuid.uuid4().hex[:12]


def get_logger(name):
    """
    Return a child logger under the 'jtc' namespace.

    Args:
        name: Module identifier (e.g. "dashboard", "engine", "market_data").

    Returns:
        logging.Logger: Logger instance named 'jtc.<name>'.
    """
    return logging.getLogger(f"jtc.{name}")
