.PHONY: help install dev test test-all test-trading test-security test-api test-perf test-e2e test-perf-load coverage audit qa lint run run-paper docker-build docker-up docker-down backup backfill-history secret admin-reset clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Install Python deps (runtime + test/QA tooling)
	pip install -r requirements-dev.txt -c constraints.txt

dev: ## Run Flask dev server (no engine)
	FLASK_ENV=development DEBUG=true python -c "from dashboard import app; app.run(host='127.0.0.1', port=5050, debug=True)"

run-paper: ## Run paper trading engine + dashboard
	python run_paper.py

run: ## Run production server via gunicorn
	gunicorn -c gunicorn.conf.py dashboard:app

test: ## Run the original regression tests
	python -m pytest tests.py test_stress_lab.py test_broker_ticker.py test_execution_control.py test_trading_fixes.py test_chart_data_fixes.py test_research_workspace.py test_sj_swing.py test_platform_fixes.py -v

test-all: ## Every suite except browser e2e
	python -m pytest -n auto -m "not e2e"

test-trading: ## Strategy, backtest, cost and risk correctness
	python -m pytest tests/trading -m trading

test-security: ## Auth, CSRF, secrets and hardening
	python -m pytest tests/security -m security

test-api: ## Route inventory, page renders, API contracts
	python -m pytest tests/api -m api

test-perf: ## Resilience, concurrency and latency budgets
	python -m pytest tests/perf -m perf

test-e2e: ## Browser flows; needs JTC_E2E_URL and JTC_E2E_PASSWORD
	python -m pytest tests/e2e -m e2e

test-perf-load: ## Locust load test; needs JTC_LOAD_PASSWORD and a running paper server on :5050
	locust -f locustfile.py --headless -H $${JTC_LOAD_HOST:-http://127.0.0.1:5050} -u 50 -r 10 -t 2m

coverage: ## Full suite with the coverage gate from .coveragerc
	python -m pytest -n auto -m "not e2e" --cov --cov-report=term --cov-report=html

BANDIT_EXCLUDE = ./tests,./.venv,./venv

audit: ## Static security scan (fails on high severity) + dependency CVEs
	bandit -q -r . -x $(BANDIT_EXCLUDE) -ll --exit-zero
	bandit -q -r . -x $(BANDIT_EXCLUDE) -lll
	pip-audit -r constraints.txt

qa: lint audit coverage ## Release gate: lint, audit, all suites with coverage

lint: ## Lint
	ruff check .

docker-build: ## Build Docker image
	docker build -t jtc:latest .

docker-up: ## Start stack
	docker compose up -d --build

docker-down: ## Stop stack
	docker compose down

docker-logs: ## Tail app logs
	docker compose logs -f app

backup: ## Trigger DB backup
	python -c "import scheduler; scheduler._backup_db()"

backfill-history: ## Incremental historical data backfill
	python backfill_history.py --groups nse_stocks us_stocks us_etfs --intervals 1d

secret: ## Generate a Flask secret key
	@python -c "import secrets; print(secrets.token_hex(32))"

admin-reset: ## Create an admin, or set a new password for an existing one (prompts)
	@python -c "import getpass, sys; from dotenv import load_dotenv; load_dotenv(); import auth; from security import validate_password; \
	u = input('username: ').strip(); p = getpass.getpass('new password: '); \
	e = validate_password(p) or ([] if p == getpass.getpass('again: ') else ['passwords differ']); \
	e and sys.exit('Not changed: ' + ', '.join(e)); \
	auth.update_user_password(u, p) if auth.get_user(u) else auth.create_user(u, p, 'admin'); print('OK')"

clean: ## Remove caches + temp
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; \
	find . -type f -name '*.pyc' -delete; \
	rm -rf .pytest_cache .ruff_cache
