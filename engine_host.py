"""
Start the trading engine inside the web process.

Used by run_paper.py and by gunicorn (gunicorn.conf.py), so a deployment runs
the same thing as a local launch: the paper engine, the scheduler (SJ paper
book, backups, equity snapshots, evening brief) and the price-alert watcher.

The engine keeps its portfolio in memory and rewrites paper_state.json, so two
of them on one data directory would overwrite each other. A lock file allows
one per data directory; the kernel releases it when the process ends, however
it ends.
"""

import fcntl
import os
import time

import config as cfg
from logger import get_logger
from paths import data_path

log = get_logger("engine_host")

LOCK_FILE = data_path("engine.lock")
_lock_handle = None          # keeps the lock for the life of the process


class EngineAlreadyRunning(RuntimeError):
    """Another process already runs the engine on this data directory."""


def acquire_lock(wait_sec: float = 0) -> None:
    """Take the engine lock, waiting up to `wait_sec` for a process that is stopping."""
    global _lock_handle
    if _lock_handle is not None:
        raise EngineAlreadyRunning("The engine is already running in this process.")
    handle = open(LOCK_FILE, "a+")
    deadline = time.monotonic() + wait_sec
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if time.monotonic() >= deadline:
                handle.seek(0)
                pid = handle.read().strip() or "unknown"
                handle.close()
                raise EngineAlreadyRunning(
                    f"The trading engine is already running on this data directory (process {pid}). "
                    "Stop it first, or set JTC_DATA_DIR to a different directory.") from None
            time.sleep(0.5)
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    _lock_handle = handle


def release_lock() -> None:
    global _lock_handle
    if _lock_handle is not None:
        _lock_handle.close()
        _lock_handle = None


def start(capital=None, symbols=None, timeframe=None, poll_interval=None, paper_only=False, lock_wait_sec=0):
    """Create the engine, connect the dashboard and start every background job.

    `paper_only` refuses live mode: a web server restarting by itself must
    never be what puts real orders on. Raises EngineAlreadyRunning.
    """
    import dashboard
    import scheduler
    from paper_trader import PaperTradingEngine

    if paper_only and cfg.TRADING_MODE != "paper":
        raise RuntimeError("The web server only runs the engine in paper mode. Set TRADING_MODE=paper, "
                           "or start live mode by hand with run_paper.py.")
    acquire_lock(lock_wait_sec)
    try:
        engine = PaperTradingEngine(capital=capital, symbols=symbols, timeframe=timeframe,
                                    poll_interval=poll_interval,
                                    trading_mode="paper" if paper_only else None)
        dashboard.init_engine(engine)
        engine.start(blocking=False)
    except Exception:
        release_lock()
        raise
    try:
        scheduler.start(engine_ref=[engine], notify=dashboard.alert_mgr.notify)
    except Exception as e:
        log.error(f"scheduler start failed: {e}")
    log.info(f"Trading engine running [{engine.trading_mode.upper()}]")
    return engine
