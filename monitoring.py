"""Process/DB/engine metrics for production monitoring."""
import os
import time
import threading
from datetime import datetime

_START_TIME = time.time()
_REQ_COUNT = 0
_REQ_LOCK = threading.Lock()
_ERR_COUNT = 0


def incr_request():
    global _REQ_COUNT
    with _REQ_LOCK:
        _REQ_COUNT += 1


def incr_error():
    global _ERR_COUNT
    with _REQ_LOCK:
        _ERR_COUNT += 1


def _proc_stats():
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF)
        # ru_maxrss: KB on Linux, bytes on macOS
        rss_mb = ru.ru_maxrss / 1024 if os.uname().sysname == "Darwin" else ru.ru_maxrss / 1024
        return {
            "cpu_user_sec": round(ru.ru_utime, 2),
            "cpu_sys_sec": round(ru.ru_stime, 2),
            "rss_mb": round(rss_mb / 1024, 2),  # convert to MB
        }
    except Exception:
        return {}


def _db_stats():
    try:
        from database import get_connection
        out = {}
        with get_connection() as conn:
            for t in ("trades", "journal_notes", "equity_snapshots", "backtest_results"):
                try:
                    out[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                except Exception:
                    out[t] = None
        from database import DB_PATH
        path = str(DB_PATH)
        if os.path.exists(path):
            out["size_mb"] = round(os.path.getsize(path) / 1024 / 1024, 2)
        return out
    except Exception as e:
        return {"error": str(e)}


def _engine_stats(engine):
    if engine is None:
        return {"running": False}
    try:
        state = engine.rm.state
        return {
            "running": True,
            "trades": len(state.trade_history),
            "open_positions": len(state.positions),
            "equity": round(float(getattr(engine, "equity", 0)), 2),
            "symbols": len(getattr(engine, "symbols", [])),
        }
    except Exception as e:
        return {"running": True, "error": str(e)}


def snapshot(engine=None):
    uptime = time.time() - _START_TIME
    return {
        "timestamp": datetime.now().isoformat(),
        "uptime_sec": round(uptime, 1),
        "uptime_human": _fmt_uptime(uptime),
        "requests_total": _REQ_COUNT,
        "errors_total": _ERR_COUNT,
        "process": _proc_stats(),
        "db": _db_stats(),
        "engine": _engine_stats(engine),
    }


def _fmt_uptime(s):
    d, s = divmod(int(s), 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if d:
        return f"{d}d {h}h {m}m"
    if h:
        return f"{h}h {m}m"
    return f"{m}m {s}s"
