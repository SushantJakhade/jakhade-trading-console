"""Gunicorn production config."""
import multiprocessing
import os

# Loopback by default (systemd behind nginx). The Docker image sets HOST=0.0.0.0
# because the container port is only published on the host's loopback.
bind = f"{os.environ.get('HOST', '127.0.0.1')}:{os.environ.get('PORT', '5050')}"
# JTC_RUN_ENGINE (default on) runs the paper engine and scheduler in the web
# process, as run_paper.py does. The portfolio, toggles and last backtests are in
# that process's memory, so there is exactly one worker, with more threads.
# With JTC_RUN_ENGINE=false this is a dashboard-only server with several workers.
RUN_ENGINE = os.environ.get("JTC_RUN_ENGINE", "true").strip().lower() not in ("0", "false", "no", "off")
workers = 1 if RUN_ENGINE else int(os.environ.get("WEB_CONCURRENCY", max(2, multiprocessing.cpu_count())))
worker_class = "gthread"
threads = int(os.environ.get("WEB_THREADS", 16 if RUN_ENGINE else 4))
timeout = int(os.environ.get("WEB_TIMEOUT", 120))
graceful_timeout = 30
keepalive = 5
# Recycle dashboard-only workers to limit memory leaks; never the engine's worker.
max_requests = 0 if RUN_ENGINE else 1000
max_requests_jitter = 0 if RUN_ENGINE else 100
accesslog = "-"                  # stdout (captured by Docker/systemd)
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info").lower()
# Avoid double-logging when using structured logger inside app
access_log_format = '%(h)s %(l)s %(u)s %(t)s "%(r)s" %(s)s %(b)s %(M)sms'
preload_app = False              # threads do not survive a fork: start them in the worker
proc_name = "jtc"
control_socket_disable = True    # unused, and its default path is read-only in the container


def on_starting(server):
    # Create the schema and bootstrap admin once in the master. Otherwise every
    # worker races on a fresh data dir ("database is locked", users.json clash).
    import database
    database.init_db()
    import auth  # noqa: F401  (import runs ensure_default_admin)


def post_worker_init(worker):
    # Price alerts need someone watching prices. Every worker offers; the first
    # to take the lock does it, and another takes over if that worker goes away.
    import dashboard
    if RUN_ENGINE:
        import engine_host
        try:
            # A replacement worker may start while the old one is still stopping.
            engine_host.start(paper_only=True, lock_wait_sec=graceful_timeout + 5)
        except RuntimeError as exc:
            # Keep the dashboard up; /api/health reports engine_running: false.
            worker.log.error("Trading engine NOT started: %s", exc)
    dashboard.start_price_alerts()


def worker_exit(server, worker):
    import sys
    dashboard = sys.modules.get("dashboard")
    if dashboard is not None and dashboard.engine is not None:
        dashboard.engine.stop()


# Trust X-Forwarded-* only from the local nginx. docker-compose overrides this
# because its loopback-only port mapping already limits who can connect.
forwarded_allow_ips = os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1")
secure_scheme_headers = {"X-FORWARDED-PROTO": "https"}
