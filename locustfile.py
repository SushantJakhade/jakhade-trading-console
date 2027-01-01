"""Load profile for the dashboard. Run only against a staging or paper-mode server.

    JTC_LOAD_USER=admin JTC_LOAD_PASSWORD=... locust -f locustfile.py --headless \
        -H http://127.0.0.1:5050 -u 50 -r 10 -t 2m --csv perf/locust

`make test-perf-load` wraps this and fails when the thresholds below are missed.
"""

import os

import requests
from locust import HttpUser, between, events, task

P95_MS = float(os.environ.get("JTC_LOAD_P95_MS", 800))
MAX_FAIL_RATIO = float(os.environ.get("JTC_LOAD_MAX_FAIL_RATIO", 0.01))


_SESSION_COOKIES = {}
_ENGINE = {"running": False}


@events.test_start.add_listener
def _sign_in_once(environment, **_):
    # /login allows 10 attempts a minute per IP, so users share one session.
    s = requests.Session()
    resp = s.post(f"{environment.host}/login", allow_redirects=False,
                  data={"username": os.environ.get("JTC_LOAD_USER", "admin"),
                        "password": os.environ.get("JTC_LOAD_PASSWORD", "")})
    if resp.status_code != 302:
        raise RuntimeError(f"load-test sign-in failed: HTTP {resp.status_code}")
    _SESSION_COOKIES.update(s.cookies.get_dict())
    # A dashboard-only server (gunicorn dashboard:app) has no engine; its
    # engine endpoints answer 503 by design, so leave them out of the profile.
    _ENGINE["running"] = bool(s.get(f"{environment.host}/api/health").json().get("engine"))


class Trader(HttpUser):
    wait_time = between(0.5, 2)

    def on_start(self):
        self.client.cookies.update(_SESSION_COOKIES)

    def _get(self, path, name=None):
        # 429 is the per-IP limiter working: all load here comes from one IP.
        with self.client.get(path, name=name or path, catch_response=True) as resp:
            if resp.status_code == 429:
                resp.success()

    @task(5)
    def dashboard_poll(self):
        paths = ["/api/alerts", "/api/metrics"]
        if _ENGINE["running"]:
            paths += ["/api/status", "/api/trades", "/api/equity"]
        for path in paths:
            self._get(path)

    @task(3)
    def pages(self):
        for path in ("/", "/risk", "/journal"):
            self._get(path)

    @task(2)
    def market(self):
        self._get("/api/market/overview")
        self._get("/api/chart/RELIANCE", name="/api/chart/[symbol]")

    @task(1)
    def health(self):
        self._get("/api/health")


@events.quitting.add_listener
def _enforce_thresholds(environment, **_):
    total = environment.stats.total
    if total.num_requests == 0:
        environment.process_exit_code = 1
        return
    p95 = total.get_response_time_percentile(0.95)
    if total.fail_ratio > MAX_FAIL_RATIO or p95 > P95_MS:
        print(f"LOAD GATE FAILED: p95={p95:.0f}ms (max {P95_MS:.0f}), "
              f"fail_ratio={total.fail_ratio:.3%} (max {MAX_FAIL_RATIO:.1%})")
        environment.process_exit_code = 1
