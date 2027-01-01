"""Regression tests for platform fixes: WAL-safe backups, research runs that
leave operating state alone, per-run risk limits, the data directory, log
redaction of the Dhan postback secret and admin-only broker events."""

import io
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import backup
import config as cfg
from risk_manager import RiskManager

HERE = os.path.dirname(os.path.abspath(__file__))


class BackupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.db = os.path.join(self.tmp, "trading_console.db")
        self.backups = os.path.join(self.tmp, "backups")
        self.live = sqlite3.connect(self.db)
        self.addCleanup(self.live.close)
        self.live.execute("PRAGMA journal_mode=WAL")
        self.live.execute("PRAGMA wal_autocheckpoint=0")   # keep commits in the -wal file
        self.live.execute("CREATE TABLE t (v INTEGER)")
        self.live.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(50)])
        self.live.commit()

    def rows(self, path):
        conn = sqlite3.connect(path)
        try:
            return conn.execute("SELECT COUNT(*) FROM t").fetchone()[0]
        finally:
            conn.close()

    def test_backup_includes_commits_still_in_the_wal(self):
        self.assertGreater(os.path.getsize(self.db + "-wal"), 0)
        result = backup.create_backup(self.db, self.backups)
        self.assertTrue(result["ok"], result)
        copy = os.path.join(self.backups, result["filename"])
        self.assertEqual(self.rows(copy), 50)
        self.assertFalse(os.path.exists(copy + "-wal"))
        self.assertFalse(any(f.endswith(".part") for f in os.listdir(self.backups)))

    def test_backups_are_pruned_to_keep(self):
        for i in range(4):
            name = f"trading_console_2020-01-0{i + 1}_000000.db"
            shutil.copy(self.db, os.path.join(os.makedirs(self.backups, exist_ok=True) or self.backups, name))
            os.utime(os.path.join(self.backups, name), (1_600_000_000 + i, 1_600_000_000 + i))
        backup.create_backup(self.db, self.backups, keep=2)
        names = sorted(os.listdir(self.backups))
        self.assertEqual(len(names), 2)
        self.assertIn("trading_console_2020-01-04_000000.db", names)

    def test_restore_goes_through_sqlite_and_rejects_traversal(self):
        result = backup.create_backup(self.db, self.backups)
        self.live.execute("DELETE FROM t")
        self.live.commit()
        self.assertEqual(self.rows(self.db), 0)
        restored = backup.restore_backup(result["filename"], self.backups, self.db)
        self.assertTrue(restored["ok"], restored)
        self.assertEqual(self.live.execute("SELECT COUNT(*) FROM t").fetchone()[0], 50)
        self.assertFalse(backup.restore_backup("../trading_console.db", self.backups, self.db)["ok"])

    def test_missing_database_is_reported(self):
        self.assertFalse(backup.create_backup(os.path.join(self.tmp, "none.db"), self.backups)["ok"])


class EquitySnapshotJobTests(unittest.TestCase):
    def test_hourly_snapshot_is_persisted(self):
        from pathlib import Path
        from types import SimpleNamespace
        import database
        import scheduler
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        with patch.object(database, "DB_PATH", Path(tmp) / "snap.db"):
            scheduler._snapshot_equity(SimpleNamespace(equity=101234.5, drawdown_pct=1.25))
            rows = database.get_equity_curve()
        self.assertEqual([(r["capital"], r["drawdown_pct"]) for r in rows], [(101234.5, 1.25)])


class ResearchIsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cwd = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, self.cwd)

    def test_backtests_leave_state_files_and_config_alone(self):
        from backtest import run_backtest
        from multiframe_backtest import _run_single_tf, resample_ohlcv
        from backtest import generate_nse_data
        with open("portfolio_state.json", "w") as f:
            f.write('{"keep": true}')
        limits = (cfg.MAX_OPEN_TRADES, cfg.MAX_POSITION_PCT, cfg.RISK_PER_TRADE_PCT)
        stats = run_backtest(initial_capital=100000, days=5, symbols=["RELIANCE"], verbose=False, strategy="sj")
        self.assertEqual(stats["data_source"], "synthetic")
        self.assertEqual((cfg.MAX_OPEN_TRADES, cfg.MAX_POSITION_PCT, cfg.RISK_PER_TRADE_PCT), limits)
        data = {"RELIANCE": resample_ohlcv(generate_nse_data("RELIANCE", 2500, days=5, seed=1), 1)}
        _run_single_tf(data, ["RELIANCE"], 100000, "15m")
        self.assertEqual(sorted(os.listdir(".")), ["portfolio_state.json"])
        with open("portfolio_state.json") as f:
            self.assertEqual(f.read(), '{"keep": true}')

    def test_real_data_with_mismatched_bars_is_aligned_not_crashed(self):
        # Regression: symbols with different bar counts were walked with the
        # first symbol's length and raised IndexError (HTTP 500 in the UI).
        import backtest

        def fake_fetch(symbol, days=60):
            d = backtest.generate_nse_data(symbol, 1000, days=6, candles_per_day=25, seed=len(symbol))
            if symbol == "SBIN":                      # a few missing bars
                keep = [i for i in range(len(d["closes"])) if i % 17]
                for key in ("closes", "highs", "lows", "opens", "volumes"):
                    d[key] = d[key][keep]
                d["timestamps"] = [d["timestamps"][i] for i in keep]
            return d

        with patch("backtest.fetch_real_data", side_effect=fake_fetch):
            stats = backtest.run_backtest(initial_capital=100000, days=6, symbols=["RELIANCE", "SBIN"],
                                          verbose=False, use_real_data=True)
        self.assertNotIn("error", stats)
        self.assertEqual(stats["data_source"], "yahoo")

    def test_per_run_limits_override_config_only_for_that_manager(self):
        rm = RiskManager(initial_capital=100000, state_file=None, limits={"MAX_OPEN_TRADES": 1})
        self.assertEqual(rm._limit("MAX_OPEN_TRADES"), 1)
        self.assertEqual(RiskManager(initial_capital=100000, state_file=None)._limit("MAX_OPEN_TRADES"),
                         cfg.MAX_OPEN_TRADES)
        with self.assertRaises(ValueError):
            RiskManager(state_file=None, limits={"LEVERAGE": 5})


class DataDirTests(unittest.TestCase):
    def test_runtime_files_follow_jtc_data_dir(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        data_dir = os.path.join(tmp, "fresh", "data")      # does not exist yet
        code = ("import auth, database, scheduler, sj_swing, symbol_search, config as cfg, risk_manager, inspect\n"
                "paths = [auth.USERS_FILE, database.DB_PATH, cfg.PAPER_STATE_FILE, cfg.PAPER_LOG_FILE,\n"
                "         scheduler._STATE_FILE, sj_swing.BOOK_FILE, sj_swing.CACHE_DIR, symbol_search.NSE_STOCKS_FILE,\n"
                "         inspect.signature(risk_manager.RiskManager).parameters['state_file'].default]\n"
                "print('PATHS', '|'.join(map(str, paths)))\n"
                "with database.get_connection() as conn:\n"
                "    print('TABLES', conn.execute(\"SELECT COUNT(*) FROM sqlite_master WHERE type='table'\").fetchone()[0])\n")
        out = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True,
                             env={**os.environ, "JTC_DATA_DIR": data_dir}, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = dict(line.split(" ", 1) for line in out.stdout.splitlines() if line.startswith(("PATHS", "TABLES")))
        paths = lines["PATHS"].split("|")
        self.assertEqual(len(paths), 9)
        for path in paths:
            self.assertTrue(os.path.realpath(path).startswith(os.path.realpath(data_dir)), path)
        # Importing modules created no database; the first connection built the schema there.
        self.assertGreater(int(lines["TABLES"]), 5)
        self.assertTrue(os.path.exists(os.path.join(data_dir, "trading_console.db")))


class KillSwitchTests(unittest.TestCase):
    """TRADING_MODE=paper in the environment must force paper; nothing in the
    environment may turn live trading on."""

    def mode(self, configured, env_value):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        for module in ("paths.py", "market_calendar.py"):
            shutil.copy(os.path.join(HERE, module), tmp)
        with open(os.path.join(HERE, "config.py")) as f:
            source = f.read()
        marker = 'TRADING_MODE = "paper"          # Change to "live" when ready'
        self.assertIn(marker, source)
        with open(os.path.join(tmp, "config.py"), "w") as f:
            f.write(source.replace(marker, f'TRADING_MODE = "{configured}"'))
        env = {k: v for k, v in os.environ.items() if k not in ("TRADING_MODE", "JTC_DATA_DIR")}
        if env_value is not None:
            env["TRADING_MODE"] = env_value
        out = subprocess.run([sys.executable, "-c", "import config; print(config.TRADING_MODE)"],
                             cwd=tmp, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout.strip()

    def test_environment_can_force_paper_but_never_live(self):
        self.assertEqual(self.mode("live", "paper"), "paper")
        self.assertEqual(self.mode("live", " PAPER "), "paper")
        self.assertEqual(self.mode("live", None), "live")
        self.assertEqual(self.mode("paper", "live"), "paper")


class LogRedactionTests(unittest.TestCase):
    def test_postback_secret_is_masked_in_access_logs(self):
        import logger
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        access = logging.getLogger("werkzeug")
        access.addHandler(handler)
        self.addCleanup(access.removeHandler, handler)
        previous = access.level
        access.setLevel(logging.INFO)
        self.addCleanup(access.setLevel, previous)
        logger.install_secret_redaction()
        access.info('%s "%s" %s', "10.0.0.1", "POST /api/webhooks/dhan/very-secret-token HTTP/1.1", 200)
        line = stream.getvalue()
        self.assertNotIn("very-secret-token", line)
        self.assertIn("/api/webhooks/dhan/[redacted]", line)
        self.assertEqual(logger.redact_secrets("/api/health"), "/api/health")


class DefaultDenyRouteMatrixTests(unittest.TestCase):
    """Every registered route, every method, called without a session."""

    PUBLIC_API = {"api_health", "execution.dhan_postback"}
    PUBLIC_PAGES = {"static", "login", "logout", "favicon", "page_asset"}

    @classmethod
    def setUpClass(cls):
        from dashboard import app
        app.config["TESTING"] = True
        cls.app = app

    @staticmethod
    def sample_url(rule):
        import re
        def fill(match):
            converter = match.group(1) or ""
            return "1" if converter.startswith(("int", "float")) else "x"
        return re.sub(r"<(?:(\w+)(?:\([^)]*\))?:)?\w+>", fill, rule.rule)

    def test_anonymous_requests_are_denied_everywhere(self):
        client = self.app.test_client()
        checked, leaks = 0, []
        for rule in self.app.url_map.iter_rules():
            url = self.sample_url(rule)
            for method in sorted(rule.methods - {"HEAD", "OPTIONS"}):
                is_api = rule.rule.startswith("/api/")
                if (rule.endpoint in self.PUBLIC_API) if is_api else (rule.endpoint in self.PUBLIC_PAGES):
                    continue
                response = client.open(url, method=method, json={} if method != "GET" else None)
                checked += 1
                if is_api:
                    ok = response.status_code in (401, 403)
                else:
                    ok = response.status_code in (401, 403) or (
                        response.status_code == 302 and "/login" in response.headers.get("Location", ""))
                if not ok:
                    leaks.append(f"{method} {rule.rule} -> {response.status_code}")
        self.assertGreater(checked, 50)   # the loop really ran over the app
        self.assertEqual(leaks, [])


class BrokerLedgerAccessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.mkdtemp()
        import auth
        cls._orig_users_file = auth.USERS_FILE
        auth.USERS_FILE = os.path.join(cls._tmpdir, "users.json")
        auth.create_user("admin", "admin123", role="admin")
        auth.create_user("viewer", "viewer123", role="user")
        from dashboard import app
        app.config["TESTING"] = True
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls):
        import auth
        auth.USERS_FILE = cls._orig_users_file
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

    def login_as(self, name, role):
        with self.client.session_transaction() as s:
            s.clear()
            s["user"], s["role"], s["_csrf_token"] = name, role, "t"

    def test_order_events_are_admin_only(self):
        with patch("execution_control.recent_order_events", return_value=[]):
            self.login_as("viewer", "user")
            self.assertEqual(self.client.get("/api/execution/events").status_code, 403)
            self.login_as("admin", "admin")
            self.assertEqual(self.client.get("/api/execution/events").status_code, 200)

    def test_session_from_before_a_password_change_is_rejected(self):
        import auth
        self.login_as("viewer", "user")
        self.assertEqual(self.client.get("/api/sj/news-panic").status_code, 200)
        auth.update_user_password("viewer", "viewer-NEW-123!")
        self.assertEqual(self.client.get("/api/sj/news-panic").status_code, 401)


if __name__ == "__main__":
    unittest.main()
