"""Resilience and performance: data-feed outages, broker failures, concurrency and latency budgets."""

import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

pytestmark = [pytest.mark.perf]

MARKET_ENDPOINTS = [
    "/api/market/overview", "/api/market/movers", "/api/market/sectors",
    "/api/market/quote/RELIANCE", "/api/market/history/RELIANCE", "/api/chart/RELIANCE",
    "/api/research/RELIANCE", "/api/quotes?symbols=RELIANCE,TCS", "/api/heatmap", "/api/scanner/real",
    "/api/multiframe/RELIANCE", "/api/symbol/validate?symbol=RELIANCE",
]


@pytest.fixture
def cold_caches(monkeypatch):
    import market_data
    import research

    monkeypatch.setattr(market_data, "_cache", {})
    monkeypatch.setattr(research, "_cache", {})


@pytest.mark.parametrize("mode", ["error", "empty", "nan"])
@pytest.mark.parametrize("path", MARKET_ENDPOINTS)
def test_market_endpoints_degrade_gracefully_when_yahoo_misbehaves(admin_client, fake_yf, cold_caches, mode, path):
    fake_yf.mode = mode
    resp = admin_client.get(path)
    assert resp.status_code < 500 or resp.status_code in (502, 503), f"{path} [{mode}] -> {resp.status_code}"
    if resp.mimetype == "application/json":
        assert "NaN" not in resp.get_data(as_text=True)


def test_fake_feed_is_actually_exercised(admin_client, fake_yf, cold_caches):
    for path in MARKET_ENDPOINTS:
        admin_client.get(path)
    assert fake_yf.calls > 0, "endpoints never reached yfinance; the resilience tests above are vacuous"


def test_app_still_healthy_after_a_feed_outage(admin_client, fake_yf, cold_caches):
    fake_yf.mode = "error"
    for path in MARKET_ENDPOINTS:
        admin_client.get(path)
    assert admin_client.get("/api/health").status_code == 200


@pytest.mark.parametrize("failure", [requests.Timeout, requests.ConnectionError])
def test_broker_check_maps_network_failures_to_a_clear_error(monkeypatch, failure):
    import broker_connection

    def boom(*a, **k):
        raise failure("simulated")

    monkeypatch.setattr(broker_connection.requests, "get", boom)
    with pytest.raises(broker_connection.ConnectionError, match="could not be reached"):
        broker_connection.check_credentials({"client_id": "1234567890", "access_token": "x" * 32})


@pytest.mark.parametrize("status,msg", [(401, "rejected"), (403, "rejected"), (429, "rate limit"),
                                        (500, "failed"), (503, "failed")])
def test_broker_check_maps_http_failures(monkeypatch, status, msg):
    import broker_connection

    class R:
        status_code = status

        def json(self):
            return {}

    monkeypatch.setattr(broker_connection.requests, "get", lambda *a, **k: R())
    with pytest.raises(broker_connection.ConnectionError, match=msg):
        broker_connection.check_credentials({"client_id": "1234567890", "access_token": "x" * 32})


def test_telegram_outage_does_not_raise(monkeypatch):
    import alerts

    def boom(*a, **k):
        raise requests.ConnectionError("telegram down")

    attempts = []

    class InlineThread:
        def __init__(self, target, daemon=None):
            self.target = target

        def start(self):
            attempts.append(1)
            self.target()

    monkeypatch.setattr(alerts.requests, "post", boom)
    monkeypatch.setattr(alerts.threading, "Thread", InlineThread)
    alerts.TelegramBot("t", "c").send("hello")
    assert attempts == [1]


def test_concurrent_postbacks_store_each_event_once(app, fresh_db):
    import database
    from execution_control import normalize_order_event, save_order_event

    database.init_db()
    payloads = [{"dhanClientId": "1234567890", "orderId": f"o-{i % 20}", "orderStatus": "TRADED",
                 "quantity": 1, "tradedPrice": 100.0} for i in range(200)]

    def store(p):
        return save_order_event(normalize_order_event(p))

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(store, payloads))
    assert sum(1 for _, dup in results if not dup) == 20
    with database.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM dhan_order_events").fetchone()[0] == 20


def test_parallel_requests_all_succeed(app, sign_in, credentials):
    errors, lock = [], threading.Lock()

    def worker():
        c = sign_in(credentials["user"][0])
        for path in ("/api/health", "/api/metrics", "/api/status", "/api/trades"):
            code = c.get(path).status_code
            if code >= 500 and code != 503:
                with lock:
                    errors.append((path, code))

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


_SAVE_LOOP = """
import os, sys
os.environ["JTC_DATA_DIR"] = sys.argv[1]
import auth
for i in range(200):
    auth._save_users({"u%s" % os.getpid(): {"i": i}})
"""


def test_users_file_survives_concurrent_writers_across_processes(tmp_path):
    import os
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = {**os.environ, "FLASK_ENV": "testing", "DEFAULT_ADMIN_PASSWORD": "Concurrent-Passw0rd!"}
    procs = [subprocess.Popen([sys.executable, "-c", _SAVE_LOOP, str(tmp_path)], cwd=root, env=env,
                              stderr=subprocess.PIPE, text=True) for _ in range(6)]
    errors = [p.communicate(timeout=120)[1] for p in procs]
    assert all(p.returncode == 0 for p in procs), "\n".join(e[-800:] for e in errors if e)
    import json
    json.loads((tmp_path / "users.json").read_text())
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]


def test_gunicorn_master_bootstraps_schema_and_admin(tmp_path):
    import os
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = {**os.environ, "JTC_DATA_DIR": str(tmp_path), "FLASK_ENV": "production",
           "DEFAULT_ADMIN_USERNAME": "boot_admin", "DEFAULT_ADMIN_PASSWORD": "Boot-Admin-Passw0rd!"}
    code = "import runpy; runpy.run_path('gunicorn.conf.py')['on_starting'](None)"
    proc = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True,
                          timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (tmp_path / "trading_console.db").exists()
    assert "boot_admin" in (tmp_path / "users.json").read_text()


@pytest.mark.slow
def test_gunicorn_cold_boot_with_many_workers(tmp_path):
    """Fresh data dir + several workers used to race on schema creation and users.json."""
    import os
    import shutil
    import socket
    import subprocess
    import sys

    gunicorn = shutil.which("gunicorn") or os.path.join(os.path.dirname(sys.executable), "gunicorn")
    if not os.path.exists(gunicorn):
        if os.environ.get("JTC_REQUIRE_GUNICORN"):
            pytest.fail("gunicorn is required here (JTC_REQUIRE_GUNICORN is set) but not installed")
        pytest.skip("gunicorn not installed")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = {**os.environ, "JTC_DATA_DIR": str(tmp_path), "FLASK_ENV": "production",
           "FLASK_SECRET_KEY": "cold-boot-test-secret", "DEFAULT_ADMIN_PASSWORD": "Cold-Boot-Passw0rd!",
           "HOST": "127.0.0.1", "PORT": str(port), "WEB_CONCURRENCY": "6"}
    proc = subprocess.Popen([gunicorn, "-c", "gunicorn.conf.py", "dashboard:app"], cwd=root, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 60
        ok = False
        while time.time() < deadline and proc.poll() is None:
            try:
                ok = requests.get(f"http://127.0.0.1:{port}/api/health", timeout=2).status_code == 200
            except requests.RequestException:
                pass
            if ok:
                break
            time.sleep(0.5)
        time.sleep(2)  # let every worker finish booting
        assert ok and proc.poll() is None, "server did not come up"
    finally:
        proc.terminate()
        log = proc.communicate(timeout=30)[0]
    assert "Traceback" not in log and "Worker failed to boot" not in log, log[-3000:]


@pytest.mark.slow
def test_health_latency_budget(client):
    samples = []
    for _ in range(200):
        t0 = time.perf_counter()
        assert client.get("/api/health").status_code == 200
        samples.append(time.perf_counter() - t0)
    p95 = statistics.quantiles(samples, n=20)[-1]
    assert p95 < 0.05, f"p95 {p95 * 1000:.1f} ms"


@pytest.mark.slow
def test_ten_year_swing_backtest_finishes_within_budget():
    import sj_swing
    from marketdata import swing_history

    hist = swing_history(symbols=50, n=2500, seed=3)
    t0 = time.perf_counter()
    r = sj_swing.backtest(hist, capital=1_000_000)
    elapsed = time.perf_counter() - t0
    assert r["total_trades"] > 0
    assert elapsed < 30, f"backtest took {elapsed:.1f}s"
