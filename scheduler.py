"""Background scheduler: weekly NSE refresh, daily DB backup, hourly equity snap,
and the SJ v2 paper book every 5 minutes, with its alerts and evening brief."""
import json
import os
import time
import threading
from datetime import datetime
from logger import get_logger
from paths import data_path

log = get_logger("scheduler")

_STATE_FILE = data_path("scheduler_state.json")
_BACKFILL_ENABLED = os.environ.get("HISTORY_BACKFILL_ENABLED", "true").lower() in ("1", "true", "yes", "on")
_BACKFILL_GROUPS = [g.strip() for g in os.environ.get("HISTORY_BACKFILL_GROUPS", "").split(",") if g.strip()]
_BACKFILL_INTERVALS = [i.strip() for i in os.environ.get("HISTORY_BACKFILL_INTERVALS", "1d").split(",") if i.strip()]
_BACKFILL_MAX_SYMBOLS = os.environ.get("HISTORY_BACKFILL_MAX_SYMBOLS", "").strip()
_BACKFILL_MAX_SYMBOLS = int(_BACKFILL_MAX_SYMBOLS) if _BACKFILL_MAX_SYMBOLS.isdigit() else None


def _load_state():
    if os.path.exists(_STATE_FILE):
        try:
            with open(_STATE_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_state(s):
    tmp = _STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(s, f)
    os.replace(tmp, _STATE_FILE)


def _refresh_nse():
    try:
        from symbol_search import _refresh_nse_stocks
        n = _refresh_nse_stocks()
        if not n:
            log.error("NSE list refresh returned no symbols; will retry")
            return False
        log.info(f"NSE list refreshed: {n} symbols")
        return True
    except Exception as e:
        log.error(f"NSE refresh failed: {e}")
        return False


def _backup_db():
    try:
        from backup import create_backup
        result = create_backup()
        if result.get("ok"):
            log.info(f"DB backed up: {result['filename']}")
            return True
        log.error(f"DB backup failed: {result.get('error')}")
        return False
    except Exception as e:
        log.error(f"DB backup failed: {e}")
        return False


def _snapshot_equity(engine):
    try:
        if engine is None:
            return
        from database import save_equity_snapshot
        save_equity_snapshot(
            float(getattr(engine, "equity", 0)),
            float(getattr(engine, "drawdown_pct", 0) or 0),
        )
    except Exception as e:
        log.error(f"Equity snap failed: {e}")


def _backfill_market_history():
    try:
        if not _BACKFILL_ENABLED:
            return True
        from market_history_service import backfill_market_groups
        result = backfill_market_groups(
            group_names=_BACKFILL_GROUPS or None,
            intervals=_BACKFILL_INTERVALS,
            max_symbols_per_group=_BACKFILL_MAX_SYMBOLS,
        )
        log.info(
            f"Market history backfill done: symbols={result['symbols_processed']} "
            f"ok={result['successful']} failed={result['failed']}"
        )
        return True
    except Exception as e:
        log.error(f"Market history backfill failed: {e}")
        return False


def _run_continuous_evolution(engine):
    """Learn from newly closed paper trades and hot-reload policy changes."""
    if engine is None:
        return None
    try:
        import evolution
        trades = engine.get_trades()
        report = evolution.continuous_evolve(
            trades,
            trading_mode=getattr(engine, "trading_mode", "paper"),
        )
        if getattr(engine, "trading_mode", "paper") == "paper":
            from decision_memory import autopsy_new_losses
            inserted = autopsy_new_losses(trades)
            if inserted:
                log.warning("Loss Autopsy created %s new evidence record(s)", inserted)
        action = (report.get("continuous") or {}).get("status")
        if action in ("updated", "rolled_back"):
            engine.reload_evolution_policy()
            log.warning("Continuous evolution %s: %s", action,
                        report["continuous"].get("reason"))
        return report
    except Exception as exc:
        log.exception("Continuous evolution failed: %s", exc)
        return None


_FILLS = {"buy": ("trade_open", "SJ bought"), "sell": ("trade_close", "SJ sold"), "adjust": ("system", "SJ adjusted")}


def _report_fills(events, notify):
    """One alert per paper-book trade, or a single one after a long absence."""
    fills = [e for e in events if e.kind in _FILLS]
    if len(fills) > 8:
        notify("trade_close", f"SJ paper book caught up with {len(fills)} trades",
               ", ".join(f"{_FILLS[e.kind][1][3:]} {e.symbol}" for e in fills[-12:]) + ". The SJ page lists them all.")
        return
    for event in fills:
        kind, lead = _FILLS[event.kind]
        notify(kind, f"{lead} {event.symbol}", event.detail)


def _send_brief(book, history, now, entries_allowed, notify, state):
    """Tomorrow's orders to the bell, once per session, after the close is decided and before the next open."""
    import config as cfg
    import evening_brief
    session = book.state["last_close_processed"]
    if not cfg.SJ_SWING_EVENING_BRIEF or state.get("last_brief") == session or not evening_brief.is_due(book, now):
        return
    brief = evening_brief.build(book, history, now, entries_allowed, evening_brief.results_ahead(book))
    notify("brief", brief["title"], evening_brief.as_message(brief))
    state["last_brief"] = session
    _save_state(state)


def _sj_swing_tick(engine, notify=None, state=None):
    """Advance the SJ v2 paper book: fill opens, check stops, act on settled closes."""
    import config as cfg
    if not cfg.SJ_SWING_PAPER_ENABLED:
        return None
    try:
        import sj_swing
        now = sj_swing.now_ist()
        minutes = now.hour * 60 + now.minute
        recent = None
        if now.weekday() < 5 and minutes >= 9 * 60 + 15:
            # Refresh the last sessions every 15 min while the bar forms; once it
            # settles, anything fetched before the settle time counts as stale.
            since_settle = (minutes - sj_swing.SETTLED_MIN) * 60
            recent = 900 if since_settle < 0 else max(60, since_settle)
        history = sj_swing.load_history(recent_max_age_sec=recent)
        allow = engine is None or "SJ_ALGO" not in getattr(engine, "_disabled_strategies", set())
        if allow:
            from panic_sentinel import get_sentinel
            mode = getattr(engine, "trading_mode", "paper") if engine else "paper"
            allow = get_sentinel().decision_for_new_entry(mode)["allowed"]
        book = sj_swing.get_book()
        events = book.step(history, now=now, allow_new_entries=allow)
        for event in events:
            log.info("SJ v2 paper: %s", event)
        if notify:
            _report_fills(events, notify)
            _send_brief(book, history, now, allow, notify, state if state is not None else {})
        return events
    except Exception as exc:
        log.exception("SJ v2 paper book tick failed: %s", exc)
        return None


def _loop(engine_ref, notify=None):
    state = _load_state()
    while True:
        now = datetime.now()
        # NSE refresh: weekly (Monday 06:00)
        last_nse = state.get("last_nse")
        if not last_nse or (now - datetime.fromisoformat(last_nse)).days >= 7:
            if _refresh_nse():
                state["last_nse"] = now.isoformat()
                _save_state(state)
        # DB backup: daily 02:00
        last_bkp = state.get("last_backup")
        if not last_bkp or (now - datetime.fromisoformat(last_bkp)).days >= 1:
            if _backup_db():
                state["last_backup"] = now.isoformat()
                _save_state(state)
        # Historical data backfill: daily
        last_hist = state.get("last_history_backfill")
        if _BACKFILL_ENABLED and (not last_hist or (now - datetime.fromisoformat(last_hist)).days >= 1):
            if _backfill_market_history():
                state["last_history_backfill"] = now.isoformat()
                _save_state(state)
        # Equity snap: hourly
        last_eq = state.get("last_equity")
        if not last_eq or (now - datetime.fromisoformat(last_eq)).total_seconds() >= 3600:
            _snapshot_equity(engine_ref[0] if engine_ref else None)
            state["last_equity"] = now.isoformat()
            _save_state(state)
        _run_continuous_evolution(engine_ref[0] if engine_ref else None)
        _sj_swing_tick(engine_ref[0] if engine_ref else None, notify, state)
        time.sleep(300)  # check every 5 min


def start(engine_ref=None, notify=None):
    """engine_ref: list-of-one holding engine (so updates propagate).
    notify(kind, title, message): where the SJ book's trades and brief go."""
    t = threading.Thread(target=_loop, args=(engine_ref, notify), daemon=True, name="scheduler")
    t.start()
    log.info("Scheduler started")
    return t
