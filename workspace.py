"""
Dashboard workspace layouts.

A user either keeps the classic dashboard or switches to a custom
workspace: an ordered list of widgets, each with a width, a height and a
small per-widget config (symbol, metric, interval...). Layouts are stored
per user in the user_settings table and validated here, so the browser can
never persist an unknown widget type or an unchecked symbol.
"""

import copy
import re

from database import get_setting, set_setting
from middleware import validate_symbol

LAYOUT_VERSION = 1
MAX_WIDGETS = 30
MAX_WATCHLIST = 12
WIDTHS = ("s", "m", "l", "xl", "full")
HEIGHTS = ("short", "medium", "tall")

KPI_METRICS = ("capital", "pnl", "win_rate", "profit_factor", "drawdown", "open_positions")
CHART_INTERVALS = ("15m", "1h", "1d", "1wk")
HEATMAP_GROUPS = ("nse_stocks", "us_stocks", "crypto", "sectors")

# type -> {config key: validator}
WIDGET_TYPES = {
    "portfolio_summary": {},
    "kpi": {"metric": KPI_METRICS},
    "equity": {},
    "positions": {},
    "trades": {},
    "sj_brief": {},
    "signals": {},
    "strategies": {},
    "market_overview": {},
    "movers": {},
    "sectors": {},
    "heatmap": {"group": HEATMAP_GROUPS},
    "watchlist": {"symbols": "symbols"},
    "mini_chart": {"symbol": "symbol", "interval": CHART_INTERVALS},
    "stock_snapshot": {"symbol": "symbol"},
    "analyst_view": {"symbol": "symbol"},
    "risk_summary": {},
    "news": {},
    "calendar": {},
}

_ID_RE = re.compile(r"^[a-z0-9-]{1,24}$")


def _w(wid, wtype, width, height, **config):
    return {"id": wid, "type": wtype, "w": width, "h": height, "config": config}


# Starting points modelled on how different desks read a screen.
PRESETS = {
    "portfolio_manager": {
        "label": "Portfolio Manager",
        "description": "Capital, drawdown and exposure first; markets and risk alongside.",
        "widgets": [
            _w("pm-kpis", "portfolio_summary", "full", "short"),
            _w("pm-equity", "equity", "xl", "medium"),
            _w("pm-risk", "risk_summary", "m", "medium"),
            _w("pm-positions", "positions", "l", "medium"),
            _w("pm-sectors", "sectors", "l", "medium"),
            _w("pm-news", "news", "l", "medium"),
            _w("pm-calendar", "calendar", "l", "medium"),
        ],
    },
    "active_trader": {
        "label": "Active Trader",
        "description": "Live tape, a working chart, signals and open risk.",
        "widgets": [
            _w("at-overview", "market_overview", "full", "short"),
            _w("at-chart", "mini_chart", "xl", "tall", symbol="^NSEI", interval="15m"),
            _w("at-watch", "watchlist", "m", "tall",
               symbols=["RELIANCE", "HDFCBANK", "INFY", "TCS", "SBIN", "BTC-USD"]),
            _w("at-positions", "positions", "l", "medium"),
            _w("at-signals", "signals", "l", "medium"),
            _w("at-movers", "movers", "m", "medium"),
            _w("at-trades", "trades", "xl", "medium"),
        ],
    },
    "research_analyst": {
        "label": "Research Analyst",
        "description": "Company fundamentals, street view and sector context.",
        "widgets": [
            _w("ra-snapshot", "stock_snapshot", "l", "tall", symbol="RELIANCE"),
            _w("ra-chart", "mini_chart", "l", "tall", symbol="RELIANCE", interval="1d"),
            _w("ra-analyst", "analyst_view", "m", "medium", symbol="RELIANCE"),
            _w("ra-heatmap", "heatmap", "xl", "medium", group="nse_stocks"),
            _w("ra-sectors", "sectors", "l", "medium"),
            _w("ra-calendar", "calendar", "l", "medium"),
        ],
    },
    "risk_officer": {
        "label": "Risk Officer",
        "description": "Drawdown, concentration and headline risk.",
        "widgets": [
            _w("ro-dd", "kpi", "s", "short", metric="drawdown"),
            _w("ro-capital", "kpi", "s", "short", metric="capital"),
            _w("ro-pnl", "kpi", "s", "short", metric="pnl"),
            _w("ro-open", "kpi", "s", "short", metric="open_positions"),
            _w("ro-risk", "risk_summary", "l", "tall"),
            _w("ro-news", "news", "l", "tall"),
            _w("ro-positions", "positions", "full", "medium"),
        ],
    },
}

DEFAULT_PRESET = "portfolio_manager"


def default_layout() -> dict:
    return {
        "version": LAYOUT_VERSION,
        "mode": "classic",
        "widgets": copy.deepcopy(PRESETS[DEFAULT_PRESET]["widgets"]),
    }


def _clean_config(wtype: str, config) -> dict:
    if not isinstance(config, dict):
        config = {}
    clean = {}
    for key, rule in WIDGET_TYPES[wtype].items():
        value = config.get(key)
        if value is None:
            continue
        if rule == "symbol":
            clean[key] = validate_symbol(value)
        elif rule == "symbols":
            if not isinstance(value, list):
                raise ValueError("watchlist symbols must be a list")
            symbols = []
            for sym in value[:MAX_WATCHLIST]:
                sym = validate_symbol(sym)
                if sym not in symbols:
                    symbols.append(sym)
            clean[key] = symbols
        elif value in rule:
            clean[key] = value
        else:
            raise ValueError(f"Invalid {key} for {wtype}: {value!r}")
    return clean


def validate_layout(layout) -> dict:
    """Return a normalized copy of `layout` or raise ValueError."""
    if not isinstance(layout, dict):
        raise ValueError("Layout must be an object")
    mode = layout.get("mode", "classic")
    if mode not in ("classic", "custom"):
        raise ValueError("mode must be classic or custom")
    widgets = layout.get("widgets", [])
    if not isinstance(widgets, list):
        raise ValueError("widgets must be a list")
    if len(widgets) > MAX_WIDGETS:
        raise ValueError(f"At most {MAX_WIDGETS} widgets")
    clean, seen = [], set()
    for widget in widgets:
        if not isinstance(widget, dict):
            raise ValueError("Each widget must be an object")
        wtype = widget.get("type")
        if wtype not in WIDGET_TYPES:
            raise ValueError(f"Unknown widget type: {wtype!r}")
        wid = str(widget.get("id", ""))
        if not _ID_RE.match(wid) or wid in seen:
            raise ValueError(f"Invalid or duplicate widget id: {wid!r}")
        seen.add(wid)
        width = widget.get("w", "m")
        height = widget.get("h", "medium")
        if width not in WIDTHS or height not in HEIGHTS:
            raise ValueError(f"Invalid size for widget {wid}")
        clean.append({"id": wid, "type": wtype, "w": width, "h": height,
                      "config": _clean_config(wtype, widget.get("config"))})
    return {"version": LAYOUT_VERSION, "mode": mode, "widgets": clean}


def _key(username: str) -> str:
    return f"workspace_layout:{username}"


def load_layout(username: str) -> dict:
    stored = get_setting(_key(username)) if username else None
    if stored:
        try:
            return validate_layout(stored)
        except ValueError:
            pass  # an older or hand-edited layout falls back to the default
    return default_layout()


def save_layout(username: str, layout) -> dict:
    clean = validate_layout(layout)
    set_setting(_key(username), clean)
    return clean


def presets_payload() -> dict:
    return {name: {"label": p["label"], "description": p["description"], "widgets": p["widgets"]}
            for name, p in PRESETS.items()}
