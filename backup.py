"""
Jakhade Trading Console — Backup & Export System
CSV exports + automatic database backups
"""

import csv
import io
import os
import sqlite3
import threading
import time
from datetime import datetime


# ─────────────────────────────────────────────────────────
# CSV EXPORT FUNCTIONS
# ─────────────────────────────────────────────────────────

def export_trades_csv(trades: list) -> str:
    """Return CSV string with headers: Date,Symbol,Side,Strategy,Entry,Exit,Qty,P&L,Status"""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Date", "Symbol", "Side", "Strategy", "Entry", "Exit", "Qty", "P&L", "Status"])

    for t in trades:
        writer.writerow([
            t.get("entry_time", t.get("entry", t.get("date", ""))),
            t.get("symbol", ""),
            t.get("side", ""),
            t.get("strategy", ""),
            t.get("entry_price", t.get("entry", "")),
            t.get("exit_price", t.get("exit", "")),
            t.get("qty", t.get("quantity", "")),
            t.get("pnl", 0),
            t.get("status", "CLOSED"),
        ])

    return output.getvalue()


def export_backtest_csv(stats: dict, trades: list) -> str:
    """Return CSV with summary section + trade details."""
    output = io.StringIO()
    writer = csv.writer(output)

    # Summary section
    writer.writerow(["=== BACKTEST SUMMARY ==="])
    writer.writerow([])
    for key, value in stats.items():
        if key not in ("trade_history", "equity_curve", "strategy_breakdown"):
            writer.writerow([key, value])

    writer.writerow([])
    writer.writerow(["=== TRADE DETAILS ==="])
    writer.writerow(["Date", "Symbol", "Side", "Strategy", "Entry", "Exit", "Qty", "P&L", "Status"])

    for t in trades:
        writer.writerow([
            t.get("entry_time", t.get("entry", t.get("date", ""))),
            t.get("symbol", ""),
            t.get("side", ""),
            t.get("strategy", ""),
            t.get("entry_price", t.get("entry", "")),
            t.get("exit_price", t.get("exit", "")),
            t.get("qty", t.get("quantity", "")),
            t.get("pnl", 0),
            t.get("status", "CLOSED"),
        ])

    return output.getvalue()


def export_analytics_csv(analytics: dict) -> str:
    """Return CSV with all analytics metrics."""
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["=== PORTFOLIO ANALYTICS ==="])
    writer.writerow([])

    # Scalar metrics
    writer.writerow(["Metric", "Value"])
    skip_keys = {"equity_curve", "drawdown_curve", "daily_pnl", "strategy_breakdown",
                 "streaks", "pnl_distribution"}
    for key, value in analytics.items():
        if key not in skip_keys:
            writer.writerow([key, value])

    # Daily P&L section
    daily_pnl = analytics.get("daily_pnl", {})
    if daily_pnl:
        writer.writerow([])
        writer.writerow(["=== DAILY P&L ==="])
        writer.writerow(["Date", "P&L"])
        for date, pnl in sorted(daily_pnl.items()):
            writer.writerow([date, round(pnl, 2)])

    # Strategy breakdown
    breakdown = analytics.get("strategy_breakdown", {})
    if breakdown:
        writer.writerow([])
        writer.writerow(["=== STRATEGY BREAKDOWN ==="])
        writer.writerow(["Strategy", "Trades", "Win Rate", "Total P&L", "Profit Factor", "Avg P&L"])
        for strat, data in breakdown.items():
            writer.writerow([
                strat,
                data.get("trades", 0),
                data.get("win_rate", 0),
                data.get("total_pnl", 0),
                data.get("profit_factor", 0),
                data.get("avg_pnl", 0),
            ])

    return output.getvalue()


# ─────────────────────────────────────────────────────────
# BACKUP FUNCTIONS
# ─────────────────────────────────────────────────────────

BACKUP_KEEP = int(os.environ.get("BACKUP_KEEP", "14") or 14)


def _default_db_path() -> str:
    from database import DB_PATH
    return str(DB_PATH)


def _default_backup_dir() -> str:
    from paths import data_path
    return data_path("backups")


def _sqlite_copy(src_path: str, dst_path: str) -> None:
    """Copy one SQLite database into another through SQLite's backup API.

    Unlike a file copy this sees pages still in the write-ahead log and never
    catches a half-written transaction, so it is safe while the app runs.
    """
    src = sqlite3.connect(src_path)
    try:
        dst = sqlite3.connect(dst_path)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()


def _quick_check(path: str) -> bool:
    conn = sqlite3.connect(path)
    try:
        return conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    finally:
        conn.close()


def create_backup(db_path=None, backup_dir=None, keep=BACKUP_KEEP):
    """Consistent online copy of the database; keeps the newest `keep` backups."""
    db_path = str(db_path or _default_db_path())
    backup_dir = backup_dir or _default_backup_dir()
    if not os.path.exists(db_path):
        return {"ok": False, "error": f"Database not found: {db_path}"}
    os.makedirs(backup_dir, exist_ok=True)

    base_name, ext = os.path.splitext(os.path.basename(db_path))
    backup_name = f"{base_name}_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}{ext}"
    backup_path = os.path.join(backup_dir, backup_name)
    partial = backup_path + ".part"
    try:
        _sqlite_copy(db_path, partial)
        conn = sqlite3.connect(partial)
        try:
            conn.execute("PRAGMA journal_mode=DELETE")   # a single self-contained file
        finally:
            conn.close()
        if not _quick_check(partial):
            return {"ok": False, "error": "Backup copy failed its integrity check"}
        os.replace(partial, backup_path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)

    backups = sorted(
        (f for f in os.listdir(backup_dir) if f.startswith(base_name + "_") and f.endswith(ext)),
        key=lambda f: os.path.getmtime(os.path.join(backup_dir, f)),
    )
    for old in backups[:-keep] if keep and keep > 0 else []:
        os.remove(os.path.join(backup_dir, old))

    size_mb = round(os.path.getsize(backup_path) / (1024 * 1024), 2)
    return {
        "ok": True,
        "filename": backup_name,
        "size_mb": size_mb,
        "created_at": datetime.now().isoformat(),
    }


def list_backups(backup_dir=None) -> list:
    """Return list of {filename, size_mb, created_at}."""
    backup_dir = backup_dir or _default_backup_dir()
    if not os.path.exists(backup_dir):
        return []

    result = []
    for f in sorted(os.listdir(backup_dir), reverse=True):
        fpath = os.path.join(backup_dir, f)
        if os.path.isfile(fpath) and not f.endswith(".part"):
            stat = os.stat(fpath)
            result.append({
                "filename": f,
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "created_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            })

    return result


def restore_backup(filename, backup_dir=None, db_path=None):
    """Write a backup back into the live database through SQLite.

    Going through SQLite (instead of copying the file over the database)
    keeps the write-ahead log and any open connections consistent.
    """
    backup_dir = backup_dir or _default_backup_dir()
    db_path = str(db_path or _default_db_path())
    backup_path = os.path.join(backup_dir, os.path.basename(filename))

    if not os.path.isfile(backup_path):
        return {"ok": False, "error": f"Backup not found: {filename}"}
    if not _quick_check(backup_path):
        return {"ok": False, "error": f"Backup failed its integrity check: {filename}"}

    _sqlite_copy(backup_path, db_path)
    return {
        "ok": True,
        "restored_from": os.path.basename(filename),
        "restored_at": datetime.now().isoformat(),
    }


def auto_backup_schedule(interval_hours=24):
    """Start background thread that runs create_backup periodically."""
    def _backup_loop():
        while True:
            time.sleep(interval_hours * 3600)
            try:
                result = create_backup()
                if result.get("ok"):
                    print(f"[backup] Auto-backup created: {result['filename']}")
                else:
                    print(f"[backup] Auto-backup failed: {result.get('error')}")
            except Exception as e:
                print(f"[backup] Auto-backup error: {e}")

    t = threading.Thread(target=_backup_loop, daemon=True, name="auto-backup")
    t.start()
    return t
