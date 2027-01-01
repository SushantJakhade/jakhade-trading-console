# Jakhade Trading Console — Production Deployment

## Quickstart (Docker)

To try it on your own machine, `./quickstart.sh` does all of this. By hand, for a server:

```bash
cp .env.example .env
make secret  # copy output → FLASK_SECRET_KEY in .env
# set DEFAULT_ADMIN_PASSWORD (strong) for first-run admin
mkdir -p backups && sudo chown 1000:1000 backups   # the container user writes backups here
make docker-up
curl -fsS http://localhost:5050/api/health
```

The image runs with a read-only root filesystem. Everything the app writes
goes to the `jtc_data` volume mounted at `/app/data` (`JTC_DATA_DIR`), and the
daily database backups also appear in `./backups` on the host. `.env` is passed
at runtime and is excluded from the image by `.dockerignore`.

Behind TLS:

```bash
docker compose --profile proxy up -d  # uses nginx.conf
```

## Bare-metal (systemd)

```bash
sudo useradd --system --home /opt/jtc --shell /usr/sbin/nologin jtc
sudo mkdir -p /opt/jtc && sudo chown jtc:jtc /opt/jtc
sudo -u jtc git clone https://github.com/SushantJakhade/jakhade-trading-console.git /opt/jtc
cd /opt/jtc
sudo -u jtc python3.11 -m venv venv
sudo -u jtc ./venv/bin/pip install -r requirements.txt
sudo -u jtc cp .env.example .env  # edit with secrets
sudo cp jtc.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now jtc
sudo systemctl status jtc
```

The unit keeps the code read-only and gives the service a state directory,
`/var/lib/jtc` (`StateDirectory=jtc`, `JTC_DATA_DIR=/var/lib/jtc`). Upgrading an
install that kept its state next to the code: stop the service, then move it.

```bash
sudo systemctl stop jtc
sudo mkdir -p /var/lib/jtc
cd /opt/jtc && sudo mv trading_console.db* users.json paper_state.json scheduler_state.json \
  sj_swing_state.json backups /var/lib/jtc/ 2>/dev/null
sudo chown -R jtc:jtc /var/lib/jtc && sudo systemctl start jtc
```

## Trading engine

Docker and systemd run the paper engine, scheduler (SJ paper book, backups, evening
brief) and price alerts inside gunicorn's single worker. Check it after each deploy:

```bash
curl -s http://localhost:5050/api/health   # "engine_running": true
```

If it is `false`, the log line `Trading engine NOT started` says why. The usual causes
are a `run_paper.py` still running on the same data directory (`engine.lock` allows
one engine per directory) or `TRADING_MODE` set to live: the web server runs paper
mode only. `JTC_RUN_ENGINE=false` turns the engine off and allows several workers
(`WEB_CONCURRENCY`).

## Data directory

`JTC_DATA_DIR` decides where runtime state lives: `trading_console.db`,
`users.json`, `paper_state.json`, `scheduler_state.json`, `sj_swing_state.json`,
price alerts, calendar caches, `nse_stocks.json`, `.cache/` (SJ v2 price history),
`backups/` and the log files. Unset, it is the code directory, as before. The
directory is created on start if it does not exist.

Logs: `journalctl -u jtc -f`

## TLS (Let's Encrypt + Nginx)

```bash
sudo apt install nginx certbot python3-certbot-nginx
sudo cp nginx.conf /etc/nginx/sites-available/jtc
sudo ln -s /etc/nginx/sites-available/jtc /etc/nginx/sites-enabled/
sudo certbot --nginx -d trading.example.com
sudo systemctl reload nginx
```

## First-run checklist

- [ ] `FLASK_SECRET_KEY` ≥ 64 chars, set via `make secret`
- [ ] `FLASK_ENV=production`, `DEBUG=false` (Docker Compose and `jtc.service` pin production regardless of `.env`)
- [ ] `BROKER_ENCRYPTION_KEY` set (separate from `FLASK_SECRET_KEY`) before saving Dhan credentials
- [ ] `TRUSTED_PROXY_HOPS=1` when nginx is in front (Compose and `jtc.service` set it)
- [ ] gunicorn port reachable only from the host (Compose publishes `127.0.0.1:5050`)
- [ ] `LIVE_TRADING_CONFIRM` unset; live mode stays off until it is deliberately enabled
- [ ] `market_calendar.NSE_HOLIDAYS` has next year's NSE holiday circular (update each December)
- [ ] `SESSION_COOKIE_SECURE=true` (behind HTTPS)
- [ ] `DEFAULT_ADMIN_PASSWORD` strong; rotate after first login
- [ ] `.env` chmod 600, owner jtc
- [ ] `users.json` → 600 automatically after first write
- [ ] `TRADING_MODE=paper` until 14+ days of paper validation
- [ ] Dhan tokens stored only in `.env`, never in code
- [ ] Telegram bot for trade alerts, price alerts and the SJ evening brief

## Monitoring

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | liveness (unauth); alert when `engine_running` is not `true` |
| `GET /api/metrics` | JSON snapshot (auth) |
| `GET /api/metrics/prom` | Prometheus text exposition |
| `GET /report` | HTML perf report → print to PDF |
| `GET /report.csv` | CSV trade export |

Prometheus scrape:

```yaml
- job_name: jtc
  scrape_interval: 30s
  static_configs:
    - targets: ["localhost:5050"]
  metrics_path: /api/metrics/prom
```

## Backups

- Daily DB snapshot: `$JTC_DATA_DIR/backups/trading_console_YYYY-MM-DD_HHMMSS.db`, taken
  with SQLite's online backup API (safe while the app runs; includes pages still in
  the WAL) and integrity-checked; keeps the newest `BACKUP_KEEP` (default 14)
- Weekly NSE stock list refresh (auto)
- Hourly equity snapshot into `equity_snapshots` table
- Off-site: `rclone sync $JTC_DATA_DIR/backups/ remote:jtc-backups/` nightly cron

## Rotating admin password

```bash
make admin-reset
```

## Zero-downtime deploy (Docker)

```bash
git pull
docker compose build app
docker compose up -d --no-deps app  # rolling restart
docker compose logs -f app
```

## Emergency

- Kill switch: `TRADING_MODE=paper` in `.env` (or the service environment) + restart
  → paper mode even if `config.py` says live. The environment can only force paper.
- Stop engine: `systemctl stop jtc` (positions kept in DB)
- Restore DB: stop the service, then write the backup back through SQLite (a plain
  `cp` over the database can mix with a newer `-wal` file):

  ```bash
  sudo systemctl stop jtc
  sudo -u jtc env JTC_DATA_DIR=/var/lib/jtc ./venv/bin/python -c \
    "from backup import restore_backup; print(restore_backup('trading_console_<ts>.db'))"
  sudo systemctl start jtc
  ```

## Security notes

- CSRF enforced on all state-changing requests (header `X-CSRF-Token`)
- Account lockout: 5 failed logins / 15 min
- Password policy: ≥10 chars, upper/lower/digit/symbol
- Session: 8h rolling, HttpOnly, SameSite=Lax, Secure in prod
- Rate limit: 60 req/min default, 30 req/min market data
- Security headers set by app + Nginx (HSTS, CSP baseline, X-Frame-Options)
# Dhan Connection Setup

Administrators can open `/broker` to test and save a Dhan client ID and access
token. Validation calls Dhan's read-only `/v2/profile` endpoint and verifies the
returned account ID. Tokens are never returned by the settings API.

Saved tokens are encrypted in SQLite. Keep `FLASK_SECRET_KEY` stable across
workers and restarts, or set a separate strong `BROKER_ENCRYPTION_KEY` in the
server environment. Changing the encryption secret requires reconnecting the
account. Back up the secret separately from the database. HTTPS remains required
for a remote deployment.

This page configures and verifies an account only. It does not activate the live
engine or submit orders. An explicitly started live engine loads the saved
connection before falling back to environment or legacy configuration credentials,
and validates it with Dhan before creating the order adapter. The legacy live
adapter requires the optional `dhanhq` package. Fill tracking and broker position
reconciliation remain required before dashboard-controlled live trading can be enabled.

The scrolling quote feed uses delayed Yahoo Finance daily snapshots, with a
per-worker background refresh and stale-data labels. It is not a Dhan streaming
market feed.

Administrators can use Settings → Team Access to create user or administrator
logins and reset passwords. Public signup is disabled. New passwords must meet
the configured policy (`PASSWORD_MIN_LENGTH`, uppercase, lowercase, digit, and
symbol). Users can change their own password from Settings → Account.
