"""The deployed server must trade: gunicorn runs the engine, exactly once."""

import os
import runpy
import shutil
import signal
import socket
import subprocess
import sys
import time

import pytest
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def gunicorn_settings(monkeypatch, **env):
    for name in ("JTC_RUN_ENGINE", "WEB_CONCURRENCY", "WEB_THREADS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return runpy.run_path(os.path.join(ROOT, "gunicorn.conf.py"))


def test_engine_mode_never_has_two_portfolios(monkeypatch):
    conf = gunicorn_settings(monkeypatch, WEB_CONCURRENCY="6")
    assert conf["RUN_ENGINE"] and conf["workers"] == 1 and conf["max_requests"] == 0 and conf["threads"] >= 8
    conf = gunicorn_settings(monkeypatch, WEB_CONCURRENCY="6", JTC_RUN_ENGINE="false")
    assert not conf["RUN_ENGINE"] and conf["workers"] == 6 and conf["max_requests"] > 0


def test_second_engine_on_the_same_data_is_refused(tmp_path, monkeypatch):
    import engine_host

    monkeypatch.setattr(engine_host, "LOCK_FILE", str(tmp_path / "engine.lock"))
    monkeypatch.setattr(engine_host, "_lock_handle", None)
    holder = subprocess.Popen(
        [sys.executable, "-c", "import fcntl,sys,time\nf=open(sys.argv[1],'a+')\nfcntl.flock(f,fcntl.LOCK_EX)\n"
         "f.write('4242');f.flush();print('held',flush=True);time.sleep(60)", str(tmp_path / "engine.lock")],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(engine_host.EngineAlreadyRunning, match="4242"):
            engine_host.acquire_lock()
    finally:
        holder.kill()
        holder.wait()
    engine_host.acquire_lock(wait_sec=5)          # a killed process leaves nothing behind
    engine_host.release_lock()


def test_web_server_refuses_to_start_live_trading(monkeypatch):
    import config as cfg
    import engine_host

    monkeypatch.setattr(cfg, "TRADING_MODE", "live")
    monkeypatch.setattr(engine_host, "acquire_lock", lambda *a: pytest.fail("must refuse before starting"))
    with pytest.raises(RuntimeError, match="paper mode"):
        engine_host.start(paper_only=True)


@pytest.mark.slow
def test_gunicorn_runs_the_engine_and_recovers_from_a_crash(tmp_path):
    gunicorn = shutil.which("gunicorn") or os.path.join(os.path.dirname(sys.executable), "gunicorn")
    if not os.path.exists(gunicorn):
        if os.environ.get("JTC_REQUIRE_GUNICORN"):
            pytest.fail("gunicorn is required here (JTC_REQUIRE_GUNICORN is set) but not installed")
        pytest.skip("gunicorn not installed")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "JTC_DATA_DIR": str(tmp_path), "FLASK_ENV": "production", "TRADING_MODE": "paper",
           "FLASK_SECRET_KEY": "engine-boot-test-secret", "DEFAULT_ADMIN_PASSWORD": "Engine-Boot-Passw0rd!",
           "HISTORY_BACKFILL_ENABLED": "false", "PANIC_SENTINEL_ENABLED": "false",
           "HOST": "127.0.0.1", "PORT": str(port), "WEB_CONCURRENCY": "4"}
    env.pop("JTC_RUN_ENGINE", None)
    if sys.platform == "darwin":
        env["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"      # Apple libraries abort in forked workers

    def wait_until_trading(proc, not_pid=None):
        deadline = time.time() + 60
        while time.time() < deadline and proc.poll() is None:
            try:
                health = requests.get(f"http://127.0.0.1:{port}/api/health", timeout=2).json()
                pid = int((tmp_path / "engine.lock").read_text() or 0)
                if health["engine_running"] and pid != not_pid:
                    return pid
            except (requests.RequestException, OSError, ValueError):
                pass
            time.sleep(0.5)
        return None

    log_file = tmp_path / "server.out"
    with open(log_file, "w") as out:
        proc = subprocess.Popen([gunicorn, "-c", "gunicorn.conf.py", "dashboard:app"], cwd=ROOT, env=env,
                                stdout=out, stderr=subprocess.STDOUT)
        try:
            first = wait_until_trading(proc)
            assert first, log_file.read_text()[-3000:]
            os.kill(first, signal.SIGKILL)                       # the worker dies without cleaning up
            assert wait_until_trading(proc, not_pid=first), log_file.read_text()[-3000:]
        finally:
            proc.terminate()
            assert proc.wait(timeout=45) == 0
    text = log_file.read_text()
    assert text.count("Scheduler started") >= 2 and "NOT started" not in text and "Worker failed to boot" not in text
