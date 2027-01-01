"""
SQLite database layer for the Jakhade Trading Console.
Replaces JSON file storage with proper relational database.
"""

import sqlite3
import json
import threading
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path

from paths import DATA_DIR, data_path

DB_PATH = Path(data_path("trading_console.db"))

# ---------------------------------------------------------------------------
# Connection helper
# ---------------------------------------------------------------------------

_initialized = set()
_init_lock = threading.Lock()


def _ensure_schema():
    """Create the schema the first time a database file is used.

    This replaces creating it at import time, so importing a module that uses
    the database no longer writes to it.
    """
    key = str(DB_PATH)
    if key in _initialized:
        return
    with _init_lock:
        if key in _initialized:
            return
        _initialized.add(key)        # first: init_db() itself opens a connection
        try:
            Path(key).parent.mkdir(parents=True, exist_ok=True)
            init_db()
        except Exception:
            _initialized.discard(key)
            raise


@contextmanager
def get_connection():
    """Yield a sqlite3 connection with row_factory and WAL mode."""
    _ensure_schema()
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Schema / init
# ---------------------------------------------------------------------------

def init_db():
    """Create all tables if they do not already exist."""
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS dhan_order_events (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                event_hash          TEXT NOT NULL UNIQUE,
                dhan_client_id      TEXT NOT NULL,
                order_id            TEXT NOT NULL,
                correlation_id      TEXT,
                order_status        TEXT NOT NULL,
                transaction_type    TEXT,
                trading_symbol      TEXT,
                security_id         TEXT,
                quantity            REAL,
                filled_qty          REAL,
                traded_price       REAL,
                order_update_time   TEXT,
                payload_json        TEXT NOT NULL,
                received_at         TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_dhan_events_order_time
                ON dhan_order_events(order_id, received_at);

            CREATE TABLE IF NOT EXISTS audit_events (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id      TEXT NOT NULL,
                actor           TEXT NOT NULL,
                method          TEXT NOT NULL,
                route           TEXT NOT NULL,
                status_code     INTEGER NOT NULL,
                remote_addr     TEXT,
                created_at      TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_audit_actor_time
                ON audit_events(actor, created_at);
            CREATE INDEX IF NOT EXISTS idx_audit_request
                ON audit_events(request_id);

            CREATE TABLE IF NOT EXISTS signal_decisions (
                id                      INTEGER PRIMARY KEY AUTOINCREMENT,
                fingerprint             TEXT NOT NULL UNIQUE,
                signal_time             TEXT NOT NULL,
                symbol                  TEXT NOT NULL,
                strategy                TEXT NOT NULL,
                side                    TEXT NOT NULL,
                entry_price             REAL NOT NULL,
                stop_loss               REAL,
                target_1                REAL,
                target_2                REAL,
                confidence              REAL NOT NULL,
                signal_reason           TEXT,
                decision                TEXT NOT NULL,
                decision_reason         TEXT,
                policy_version          INTEGER,
                size_multiplier         REAL NOT NULL DEFAULT 1,
                horizon_bars            INTEGER NOT NULL DEFAULT 8,
                bars_observed           INTEGER NOT NULL DEFAULT 0,
                last_observed_at        TEXT,
                last_price              REAL,
                mfe_pct                 REAL NOT NULL DEFAULT 0,
                mae_pct                 REAL NOT NULL DEFAULT 0,
                counterfactual_pnl_pct  REAL,
                outcome                 TEXT NOT NULL DEFAULT 'pending',
                completed_at            TEXT,
                created_at              TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_signal_decisions_pending
                ON signal_decisions(outcome, symbol, signal_time);
            CREATE INDEX IF NOT EXISTS idx_signal_decisions_strategy
                ON signal_decisions(strategy, created_at);

            CREATE TABLE IF NOT EXISTS loss_autopsies (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_fingerprint   TEXT NOT NULL UNIQUE,
                symbol              TEXT NOT NULL,
                strategy            TEXT NOT NULL,
                side                TEXT NOT NULL,
                actual_pnl          REAL NOT NULL,
                exit_reason         TEXT,
                primary_cause       TEXT NOT NULL,
                diagnosis           TEXT NOT NULL,
                evidence_json       TEXT NOT NULL,
                alternatives_json   TEXT NOT NULL,
                created_at          TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_loss_autopsies_strategy
                ON loss_autopsies(strategy, created_at);

            CREATE TABLE IF NOT EXISTS news_panic_events (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                fingerprint     TEXT NOT NULL UNIQUE,
                title           TEXT NOT NULL,
                source          TEXT NOT NULL,
                url             TEXT,
                published_at    TEXT NOT NULL,
                severity        TEXT NOT NULL,
                score           INTEGER NOT NULL,
                terms_json      TEXT,
                created_at      TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_news_panic_events_time
                ON news_panic_events(published_at DESC);

            CREATE TABLE IF NOT EXISTS stress_runs (
                id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                model_version TEXT NOT NULL,
                result_json TEXT NOT NULL,
                result_hash TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_stress_owner_time ON stress_runs(owner, created_at);

            CREATE TABLE IF NOT EXISTS trades (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol          TEXT NOT NULL,
                side            TEXT NOT NULL CHECK(side IN ('LONG','SHORT')),
                strategy        TEXT,
                entry_price     REAL,
                exit_price      REAL,
                quantity         REAL,
                pnl             REAL,
                entry_time      TEXT,
                exit_time       TEXT,
                sl_price        REAL,
                target1_price   REAL,
                target2_price   REAL,
                status          TEXT NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN','CLOSED')),
                created_at      TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS journal_notes (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_id        INTEGER NOT NULL REFERENCES trades(id) ON DELETE CASCADE,
                notes           TEXT,
                lessons         TEXT,
                tags            TEXT,           -- JSON array string
                rating          INTEGER CHECK(rating BETWEEN 1 AND 5),
                created_at      TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS equity_snapshots (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp       TEXT NOT NULL DEFAULT (datetime('now')),
                capital         REAL NOT NULL,
                drawdown_pct    REAL
            );

            CREATE TABLE IF NOT EXISTS backtest_results (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                name            TEXT NOT NULL,
                config_json     TEXT,
                total_trades    INTEGER,
                win_rate        REAL,
                total_return_pct REAL,
                sharpe          REAL,
                max_drawdown    REAL,
                trade_data_json TEXT,
                created_at      TEXT NOT NULL DEFAULT (datetime('now'))
            );

            -- Every distinct configuration a user backtested, so the honesty
            -- score can deflate a Sharpe ratio for the search behind it.
            CREATE TABLE IF NOT EXISTS research_trials (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                strategy        TEXT NOT NULL,
                config_hash     TEXT NOT NULL,
                config_json     TEXT NOT NULL,
                sharpe          REAL,
                observations    INTEGER,
                total_trades    INTEGER,
                runs            INTEGER NOT NULL DEFAULT 1,
                first_seen_at   TEXT NOT NULL DEFAULT (datetime('now')),
                last_seen_at    TEXT NOT NULL DEFAULT (datetime('now')),
                UNIQUE(strategy, config_hash)
            );

            -- Fingerprints of research results (passport.py): data, rules,
            -- costs and code hashes, so any result can be rerun and checked.
            CREATE TABLE IF NOT EXISTS research_passports (
                id              TEXT PRIMARY KEY,
                kind            TEXT NOT NULL,
                actor           TEXT,
                passport_json   TEXT NOT NULL,
                result_sha256   TEXT NOT NULL,
                runs            INTEGER NOT NULL DEFAULT 1,
                mismatch        INTEGER NOT NULL DEFAULT 0,
                created_at      TEXT NOT NULL DEFAULT (datetime('now')),
                last_seen_at    TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_research_passports_seen
                ON research_passports(kind, last_seen_at);

            CREATE TABLE IF NOT EXISTS agent_runs (
                id                    TEXT PRIMARY KEY,
                symbol                TEXT NOT NULL,
                ticker                TEXT,
                market                TEXT,
                status                TEXT NOT NULL,
                stage                 TEXT,
                created_by            TEXT,
                created_at            TEXT NOT NULL,
                updated_at            TEXT NOT NULL,
                finished_at           TEXT,
                params_json           TEXT,
                state_json            TEXT,
                usage_json            TEXT,
                ticket_json           TEXT,
                cost_usd              REAL NOT NULL DEFAULT 0,
                rating                TEXT,
                action                TEXT,
                confidence            REAL,
                horizon_days          INTEGER,
                price_at_decision     REAL,
                decision_date         TEXT,
                benchmark             TEXT,
                error                 TEXT,
                settled_at            TEXT,
                raw_return_pct        REAL,
                benchmark_return_pct  REAL,
                alpha_pct             REAL,
                outcome               TEXT,
                reflection            TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_agent_runs_created ON agent_runs(created_at);
            CREATE INDEX IF NOT EXISTS idx_agent_runs_symbol ON agent_runs(symbol, created_at);

            CREATE TABLE IF NOT EXISTS alerts (
                seq                 INTEGER PRIMARY KEY AUTOINCREMENT,
                id                  TEXT NOT NULL UNIQUE,
                type                TEXT NOT NULL,
                title               TEXT NOT NULL,
                message             TEXT NOT NULL,
                created_at          TEXT NOT NULL,
                read                INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_alerts_read ON alerts(read);

            CREATE TABLE IF NOT EXISTS login_attempts (
                lock_key        TEXT NOT NULL,
                ts              REAL NOT NULL,
                ok              INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_login_attempts_key_ts ON login_attempts(lock_key, ts);

            CREATE TABLE IF NOT EXISTS user_settings (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                key             TEXT NOT NULL UNIQUE,
                value           TEXT,
                updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS market_data_batches (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol          TEXT NOT NULL,
                market_type     TEXT NOT NULL,
                timeframe       TEXT NOT NULL,
                period_label    TEXT,
                source          TEXT NOT NULL,
                row_count       INTEGER NOT NULL DEFAULT 0,
                first_ts        TEXT,
                last_ts         TEXT,
                checksum        TEXT,
                status          TEXT NOT NULL DEFAULT 'completed',
                error           TEXT,
                fetched_at      TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS market_ohlcv (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol          TEXT NOT NULL,
                market_type     TEXT NOT NULL,
                timeframe       TEXT NOT NULL,
                ts              TEXT NOT NULL,
                open            REAL NOT NULL,
                high            REAL NOT NULL,
                low             REAL NOT NULL,
                close           REAL NOT NULL,
                volume          REAL NOT NULL DEFAULT 0,
                source          TEXT NOT NULL,
                adjusted        INTEGER NOT NULL DEFAULT 1,
                batch_id        INTEGER REFERENCES market_data_batches(id) ON DELETE SET NULL,
                created_at      TEXT NOT NULL DEFAULT (datetime('now')),
                UNIQUE(symbol, timeframe, ts, source)
            );

            -- Useful indexes
            CREATE INDEX IF NOT EXISTS idx_trades_symbol   ON trades(symbol);
            CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy);
            CREATE INDEX IF NOT EXISTS idx_trades_status   ON trades(status);
            CREATE INDEX IF NOT EXISTS idx_equity_ts       ON equity_snapshots(timestamp);
            CREATE INDEX IF NOT EXISTS idx_settings_key    ON user_settings(key);
            CREATE INDEX IF NOT EXISTS idx_market_ohlcv_lookup
                ON market_ohlcv(symbol, timeframe, ts);
            CREATE INDEX IF NOT EXISTS idx_market_batches_lookup
                ON market_data_batches(symbol, timeframe, fetched_at);
        """)


# ---------------------------------------------------------------------------
# Trades
# ---------------------------------------------------------------------------

def save_trade(trade_dict: dict) -> int:
    """Insert or update a trade. Returns the trade row id.

    If trade_dict contains an 'id' key that already exists, the row is updated.
    Otherwise a new row is inserted.
    """
    fields = (
        "symbol", "side", "strategy", "entry_price", "exit_price",
        "quantity", "pnl", "entry_time", "exit_time",
        "sl_price", "target1_price", "target2_price", "status",
    )

    # Normalise common key aliases coming from the existing JSON blobs
    td = dict(trade_dict)
    if "entry" in td and "entry_price" not in td:
        td["entry_price"] = td.pop("entry")
    if "exit" in td and "exit_price" not in td:
        td["exit_price"] = td.pop("exit")
    if "stop_loss" in td and "sl_price" not in td:
        td["sl_price"] = td.pop("stop_loss")
    if "target_1" in td and "target1_price" not in td:
        td["target1_price"] = td.pop("target_1")
    if "target_2" in td and "target2_price" not in td:
        td["target2_price"] = td.pop("target_2")

    # Default status
    if "status" not in td:
        td["status"] = "CLOSED" if td.get("exit_price") is not None else "OPEN"

    existing_id = td.get("id")

    with get_connection() as conn:
        if existing_id:
            set_clause = ", ".join(f"{f} = ?" for f in fields)
            values = [td.get(f) for f in fields]
            values.append(existing_id)
            conn.execute(
                f"UPDATE trades SET {set_clause} WHERE id = ?", values
            )
            return existing_id
        else:
            cols = ", ".join(fields)
            placeholders = ", ".join("?" for _ in fields)
            values = [td.get(f) for f in fields]
            cur = conn.execute(
                f"INSERT INTO trades ({cols}) VALUES ({placeholders})", values
            )
            return cur.lastrowid


def get_trades(limit: int = 500, strategy: str = None, side: str = None) -> list:
    """Return trades as a list of dicts, newest first."""
    query = "SELECT * FROM trades WHERE 1=1"
    params: list = []
    if strategy:
        query += " AND strategy = ?"
        params.append(strategy)
    if side:
        query += " AND side = ?"
        params.append(side)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Journal notes
# ---------------------------------------------------------------------------

def save_journal_note(trade_id: int, notes: str, lessons: str,
                      tags: list | str | None, rating: int) -> int:
    """Insert a journal note linked to a trade. Returns the note id."""
    if isinstance(tags, list):
        tags = json.dumps(tags)
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO journal_notes
               (trade_id, notes, lessons, tags, rating, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (trade_id, notes, lessons, tags, rating, now, now),
        )
        return cur.lastrowid


def get_journal_notes() -> list:
    """Return all journal notes joined with their trade symbol, newest first."""
    query = """
        SELECT j.*, t.symbol, t.side, t.strategy, t.pnl
        FROM journal_notes j
        LEFT JOIN trades t ON j.trade_id = t.id
        ORDER BY j.id DESC
    """
    with get_connection() as conn:
        rows = conn.execute(query).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        if d.get("tags"):
            try:
                d["tags"] = json.loads(d["tags"])
            except (json.JSONDecodeError, TypeError):
                pass
        results.append(d)
    return results


# ---------------------------------------------------------------------------
# Equity snapshots
# ---------------------------------------------------------------------------

def save_equity_snapshot(capital: float, drawdown_pct: float):
    """Record a point-in-time equity snapshot."""
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO equity_snapshots (timestamp, capital, drawdown_pct) VALUES (?, ?, ?)",
            (now, capital, drawdown_pct),
        )


def get_equity_curve() -> list:
    """Return full equity curve as list of dicts, oldest first."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM equity_snapshots ORDER BY timestamp ASC"
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Historical market data
# ---------------------------------------------------------------------------

def save_market_data_batch(symbol: str, market_type: str, timeframe: str,
                           period_label: str, source: str,
                           row_count: int = 0, first_ts: str | None = None,
                           last_ts: str | None = None, checksum: str | None = None,
                           status: str = "completed", error: str | None = None) -> int:
    """Persist a historical-data ingest batch and return its id."""
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO market_data_batches
               (symbol, market_type, timeframe, period_label, source,
                row_count, first_ts, last_ts, checksum, status, error, fetched_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                symbol, market_type, timeframe, period_label, source,
                row_count, first_ts, last_ts, checksum, status, error,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        return cur.lastrowid


def save_market_ohlcv(symbol: str, market_type: str, timeframe: str,
                      rows: list[dict], source: str = "yfinance",
                      adjusted: bool = True, batch_id: int | None = None) -> int:
    """Upsert OHLCV rows for a symbol/timeframe. Returns row count processed."""
    if not rows:
        return 0
    with get_connection() as conn:
        conn.executemany(
            """INSERT INTO market_ohlcv
               (symbol, market_type, timeframe, ts, open, high, low, close,
                volume, source, adjusted, batch_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(symbol, timeframe, ts, source) DO UPDATE SET
                   market_type=excluded.market_type,
                   open=excluded.open,
                   high=excluded.high,
                   low=excluded.low,
                   close=excluded.close,
                   volume=excluded.volume,
                   adjusted=excluded.adjusted,
                   batch_id=excluded.batch_id""",
            [
                (
                    symbol,
                    market_type,
                    timeframe,
                    row["ts"],
                    row["open"],
                    row["high"],
                    row["low"],
                    row["close"],
                    row.get("volume", 0),
                    source,
                    1 if adjusted else 0,
                    batch_id,
                )
                for row in rows
            ],
        )
    return len(rows)


def get_latest_market_data_batch(symbol: str, timeframe: str, source: str = "yfinance",
                                 period_label: str | None = None):
    """Return latest batch metadata for symbol/timeframe/source."""
    query = """SELECT * FROM market_data_batches
               WHERE symbol = ? AND timeframe = ? AND source = ?"""
    params = [symbol, timeframe, source]
    if period_label is not None:
        query += " AND period_label = ?"
        params.append(period_label)
    query += " ORDER BY fetched_at DESC, id DESC LIMIT 1"
    with get_connection() as conn:
        row = conn.execute(query, params).fetchone()
    return dict(row) if row else None


def get_market_ohlcv(symbol: str, timeframe: str, source: str = "yfinance",
                     batch_id: int | None = None, start_ts: str | None = None,
                     end_ts: str | None = None, limit: int | None = None) -> list:
    """Read OHLCV rows oldest-first with optional batch/time filters."""
    query = """SELECT ts, open, high, low, close, volume, source, adjusted, batch_id
               FROM market_ohlcv
               WHERE symbol = ? AND timeframe = ? AND source = ?"""
    params = [symbol, timeframe, source]
    if batch_id is not None:
        query += " AND batch_id = ?"
        params.append(batch_id)
    if start_ts is not None:
        query += " AND ts >= ?"
        params.append(start_ts)
    if end_ts is not None:
        query += " AND ts <= ?"
        params.append(end_ts)
    query += " ORDER BY ts ASC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_latest_market_timestamp(symbol: str, timeframe: str, source: str = "yfinance"):
    """Return most recent stored timestamp string for a symbol/timeframe/source."""
    with get_connection() as conn:
        row = conn.execute(
            """SELECT ts FROM market_ohlcv
               WHERE symbol = ? AND timeframe = ? AND source = ?
               ORDER BY ts DESC LIMIT 1""",
            (symbol, timeframe, source),
        ).fetchone()
    return row["ts"] if row else None


# ---------------------------------------------------------------------------
# Backtest results
# ---------------------------------------------------------------------------

def save_backtest(name: str, config: dict, stats: dict, trades: list) -> int:
    """Persist a backtest run. Returns the backtest row id."""
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO backtest_results
               (name, config_json, total_trades, win_rate,
                total_return_pct, sharpe, max_drawdown, trade_data_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                name,
                json.dumps(config) if config else None,
                stats.get("total_trades"),
                stats.get("win_rate"),
                stats.get("total_return_pct"),
                stats.get("sharpe"),
                stats.get("max_drawdown"),
                json.dumps(trades) if trades else None,
            ),
        )
        return cur.lastrowid


def get_backtests() -> list:
    """Return all saved backtests, newest first."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM backtest_results ORDER BY id DESC"
        ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        for key in ("config_json", "trade_data_json"):
            if d.get(key):
                try:
                    d[key] = json.loads(d[key])
                except (json.JSONDecodeError, TypeError):
                    pass
        results.append(d)
    return results


# ---------------------------------------------------------------------------
# User settings (key/value store)
# ---------------------------------------------------------------------------

def get_setting(key: str, default=None):
    """Retrieve a single setting value by key."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT value FROM user_settings WHERE key = ?", (key,)
        ).fetchone()
    if row is None:
        return default
    val = row["value"]
    # Try to deserialise JSON values transparently
    try:
        return json.loads(val)
    except (json.JSONDecodeError, TypeError):
        return val


def set_setting(key: str, value):
    """Upsert a setting. Values are stored as JSON strings."""
    serialized = json.dumps(value) if not isinstance(value, str) else value
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO user_settings (key, value, updated_at)
               VALUES (?, ?, ?)
               ON CONFLICT(key) DO UPDATE SET value=excluded.value,
                                              updated_at=excluded.updated_at""",
            (key, serialized, now),
        )


# ---------------------------------------------------------------------------
# Operational audit trail
# ---------------------------------------------------------------------------

def save_audit_event(event: dict) -> int:
    """Persist request metadata without bodies, query strings, or credentials."""
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO audit_events
               (request_id, actor, method, route, status_code, remote_addr)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                str(event.get("request_id", ""))[:128],
                str(event.get("actor", "unknown"))[:64],
                str(event.get("method", ""))[:12],
                str(event.get("route", ""))[:256],
                int(event.get("status_code", 0)),
                str(event.get("remote_addr", ""))[:64] or None,
            ),
        )
        return cur.lastrowid


def get_audit_events(limit: int = 100) -> list:
    """Return newest operational events with a bounded result size."""
    limit = max(1, min(int(limit), 500))
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT id, request_id, actor, method, route, status_code,
                      remote_addr, created_at
               FROM audit_events ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# JSON migration
# ---------------------------------------------------------------------------

_JSON_DIR = Path(DATA_DIR)


def migrate_from_json():
    """Read existing JSON state files and import their data into SQLite.

    Handles:
      - portfolio_state.json  (trade_history → trades table, positions → open trades)
      - paper_state.json      (same structure as portfolio_state)
      - trade_journal.json    (if it exists)

    This function is idempotent — it skips migration if trades already exist.
    """
    init_db()

    with get_connection() as conn:
        count = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    if count > 0:
        print("[migrate] Trades table already has data — skipping migration.")
        return

    imported_trades = 0

    for filename in ("portfolio_state.json", "paper_state.json"):
        filepath = _JSON_DIR / filename
        if not filepath.exists():
            continue

        try:
            data = json.loads(filepath.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[migrate] Could not read {filename}: {exc}")
            continue

        # --- closed trades from trade_history ---
        for t in data.get("trade_history", []):
            trade = {
                "symbol": t.get("symbol"),
                "side": t.get("side"),
                "strategy": t.get("strategy"),
                "entry_price": t.get("entry"),
                "exit_price": t.get("exit"),
                "quantity": t.get("quantity"),
                "pnl": t.get("pnl"),
                "entry_time": t.get("entry_time"),
                "exit_time": t.get("exit_time"),
                "sl_price": t.get("stop_loss"),
                "target1_price": t.get("target_1"),
                "target2_price": t.get("target_2"),
                "status": "CLOSED",
            }
            save_trade(trade)
            imported_trades += 1

        # --- open positions ---
        positions = data.get("positions", {})
        for sym, p in positions.items():
            trade = {
                "symbol": p.get("symbol", sym),
                "side": p.get("side"),
                "strategy": p.get("strategy"),
                "entry_price": p.get("entry_price"),
                "quantity": p.get("quantity"),
                "sl_price": p.get("stop_loss"),
                "target1_price": p.get("target_1"),
                "target2_price": p.get("target_2"),
                "entry_time": p.get("entry_time"),
                "status": "OPEN",
            }
            save_trade(trade)
            imported_trades += 1

        # --- equity snapshot from portfolio capital ---
        capital = data.get("capital")
        peak = data.get("peak_capital")
        if capital is not None:
            dd_pct = 0.0
            if peak and peak > 0:
                dd_pct = round((peak - capital) / peak * 100, 4)
            save_equity_snapshot(capital, dd_pct)

        print(f"[migrate] Imported from {filename}")

    # --- trade_journal.json (if present) ---
    journal_path = _JSON_DIR / "trade_journal.json"
    if journal_path.exists():
        try:
            journal_data = json.loads(journal_path.read_text())
            entries = journal_data if isinstance(journal_data, list) else journal_data.get("entries", [])
            for entry in entries:
                trade_id = entry.get("trade_id", 1)
                save_journal_note(
                    trade_id=trade_id,
                    notes=entry.get("notes", ""),
                    lessons=entry.get("lessons", ""),
                    tags=entry.get("tags"),
                    rating=entry.get("rating"),
                )
            print(f"[migrate] Imported {len(entries)} journal entries")
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[migrate] Could not read trade_journal.json: {exc}")

    print(f"[migrate] Done — {imported_trades} trades imported into SQLite.")

