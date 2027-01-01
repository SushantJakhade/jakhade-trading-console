# Jakhade Trading Console
## Complete Software Manual

| Document Control | Value |
| --- | --- |
| Documentation edition | 1.0 |
| Reviewed | 2026-09-11 |
| Product | Jakhade Trading Console (JTC) |
| Intended readers | Users, administrators, engineers, analysts, operators |
| Evidence | Source inspection; verification details in Section 15 |

**Executive assessment:** JTC combines a broad research interface with a local
paper engine and initial broker administration. Several security and consistency
gaps prevent treating it as a production brokerage platform. This manual describes
what exists, what it means, and what must be verified before expanding its use.

Return to [README](../README.md). Supporting references:
[API](API_REFERENCE.md) | [Configuration](CONFIGURATION_REFERENCE.md).

## Contents

1. [Product Scope](#1-product-scope)
2. [Capability Map](#2-capability-map)
3. [First Installation](#3-first-installation)
4. [Runtime Commands](#4-runtime-commands)
5. [User Handbook](#5-user-handbook)
6. [Architecture](#6-architecture)
7. [Market Data](#7-market-data)
8. [Strategies and Risk](#8-strategies-and-risk)
9. [Stress Model](#9-stress-model)
10. [Broker and Execution](#10-broker-and-execution)
11. [Storage](#11-storage)
12. [Security](#12-security)
13. [Deployment](#13-deployment)
14. [Operations and Recovery](#14-operations-and-recovery)
15. [Verification](#15-verification)
16. [Troubleshooting](#16-troubleshooting)
17. [Development Guide](#17-development-guide)
18. [Release Gates and Roadmap](#18-release-gates-and-roadmap)
19. [Glossary](#19-glossary)
20. [Documentation Maintenance](#20-documentation-maintenance)

## 1. Product Scope

JTC is a server-rendered web application for examining markets, generating
rule-based signals, simulating trades, reviewing portfolio behavior, and preparing
broker connectivity. It uses Flask, Jinja templates, browser JavaScript, NumPy,
Pandas, Yahoo Finance access through yfinance, SQLite, and local JSON files.

Its strongest current use case is a controlled research workspace with a single
paper engine. It is not a separate portfolio platform for each login. Most trading
data and runtime settings are shared across users.

### Interpretation Rules

- **Implemented** means executable code exists, not that it is fault-tolerant.
- **Staged** means preparatory functionality exists without a complete downstream workflow.
- **Proposed** means future work, not something users can enable today.
- Signal confidence is a rule-derived score, not a calibrated probability of profit.
- Backtests, Monte Carlo outputs, and stress results are model outputs, not forecasts.
- Return targets in older comments and launcher banners are not verified performance claims.
- No claim of novelty, regulatory approval, guaranteed returns, or independent security certification is made.

## 2. Capability Map

| Area | Current Capability | Important Boundary |
| --- | --- | --- |
| Dashboard | Portfolio, positions, signals, watchlist, strategy controls | Needs an attached engine for operating state |
| Paper engine | Polling, signal aggregation, simulated positions and exits | Single-process state; not broker fills |
| Strategy lab | Eight base technical strategies | Indicators and assumptions require independent evaluation |
| SJ Algo | v2 daily dip-reversal swing strategy: setups, paper book, backtest, stress tests, rule-based chat | Backtest universe is today's index members (survivorship bias); chat is rule-based, not a connected LLM |
| Backtest | Generated or fetched price histories and statistics | Generated prices only exercise the code; use real data to judge a strategy |
| Edge audit | Ghost ledger grades every gate by the trades it blocked; honesty score grades how far to trust a backtest | Ghosts overlap and use a fixed notional; the walk-forward check reads the research notes rather than re-running |
| Research passport | Data, rule, charge and code fingerprints on every SJ research result; verify and compare | Verify reruns on today's data for the same dates; it cannot restore re-adjusted Yahoo prices |
| Event-day stress | Past RBI, Budget and election sessions replayed for NIFTY, the SJ backtest and the open book | Scenarios are history, not forecasts; the RBI list needs a yearly update from the RBI schedule |
| After-tax returns | SJ backtest and paper book after Indian capital-gains or business-income tax | Ignores basic exemption, rebates, other income and advance-tax interest; not tax advice |
| Monte Carlo | Resampling of trade outcomes | Conditional on the supplied sample, not predictive certainty |
| Market views | Scanner, sector heatmap, market internals, quote/history, multi-timeframe direction | Provider delays and unavailable symbols; they describe the market and are not tested signals |
| Analytics | Portfolio metrics, journal, reports, CSV exports | Mixed JSON/SQLite/runtime sources can disagree |
| Optimizer | Exact long-only least-risk and best-Sharpe mixes of the past two years, with share counts | Past returns are not a forecast; currency moves are not in the returns |
| Stress lab | Deterministic hypothetical shocks and saved replay | Linear, single-currency model; no option repricing |
| Accounts | Admin provisioning, roles, password changes/resets | No public signup, MFA, invitations, or session revocation |
| Dhan setup | Profile validation and encrypted stored credentials | No live activation button or completed order lifecycle |
| Control room | Readiness checklist and received order-event ledger | Checklist is advisory, not an execution interlock |
| Operations | Health endpoint, metrics, logging, deployment templates | Health is shallow; see Deployment before exposing it to a network |

## 3. First Installation

The quickest route is Docker: run `./quickstart.sh` from the repository root. It
writes a private `.env` with random secrets, builds the image and starts the console
on [http://localhost:5050](http://localhost:5050). The steps below are for running
from source.

### From Source

Use Python 3.11, the version CI tests. There is no Node or frontend build step.
Internet access is needed for dependencies and market data; no broker account is
required for paper use.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -c constraints.txt
./quickstart.sh --env-only      # writes .env with random secrets and an admin password
python run_paper.py --port 5050
```

`--env-only` never overwrites an existing `.env`. The first start creates the
administrator from `DEFAULT_ADMIN_USERNAME` and `DEFAULT_ADMIN_PASSWORD`; once the
account exists those two values are not used again. Change the password in Settings,
then clear `DEFAULT_ADMIN_PASSWORD`. Existing passwords cannot be recovered from
their hashes; `make admin-reset` sets a new one.

`SESSION_COOKIE_SECURE=false` in the generated file is only for plain HTTP on your
own machine. Set it to `true` behind HTTPS. Many trading values are set in `config.py`,
not the environment: see the [configuration reference](CONFIGURATION_REFERENCE.md).

The launcher listens on `127.0.0.1` unless `HOST` says otherwise. Confirm that
`/api/health` reports `"engine_running": true`. Stop with Ctrl+C. One data directory
runs one engine: a second launcher on the same data exits with a message.

## 4. Runtime Commands

| Task | Command | Behavior |
| --- | --- | --- |
| Engine and dashboard | `python run_paper.py --port 5050` | Starts engine, scheduler, Flask development server |
| Explicit dotenv ordering | First-start command above | Loads environment before application imports |
| Different virtual capital | `python run_paper.py --capital 50000 --port 5050` | Existing persisted state can override starting capital |
| Select symbols/timeframe | `python run_paper.py --symbols RELIANCE SBIN --tf 1h --poll 60 --port 5050` | Restricts current engine inputs |
| Dashboard development | `make dev` | Debug Flask server on 5050; no engine attachment |
| Production server | `make run` | Gunicorn with the paper engine and scheduler in one worker; `JTC_RUN_ENGINE=false` for dashboard only |
| Dependencies | `make install` | Installs application and test/lint packages |
| Tests | `make test` | Runs the root regression files; `make test-all` runs every suite except browser tests |
| Lint | `make lint` | ruff; a blocking gate in CI |
| Limited history fetch | `python backfill_history.py --groups nse_stocks --intervals 1d --limit 2` | Fetches and writes historical bars |
| One-symbol history | `python backfill_history.py --symbols RELIANCE --intervals 1d 1h` | Fetches full/incremental provider windows |

Port precedence is `PORT` environment > `--port` > `config.WEBHOOK_PORT` (5000).
The sample environment and Makefile commonly use 5050. Set `PORT=5051` to override
a configured 5050 when a port is occupied. The `--demo` flag is parsed but not used
to select a different engine data path; do not rely on it for offline isolation.

## 5. User Handbook

### Navigation

| Screen | Route | Typical Workflow |
| --- | --- | --- |
| Dashboard | `/` | Review engine status, positions, signals, and watchlist |
| Strategy lab | `/strategies` | Inspect strategy definitions and toggle participation |
| Backtest lab | `/backtest` | Select research inputs and inspect simulated outcomes |
| SJ Algo | `/sj` | Today's SJ v2 setups, the SJ paper book, backtests, validation stress tests, the research log and rule-based chat |
| Journal | `/journal` | Add notes, lessons, tags, and ratings to reviewed trades |
| Analytics | `/analytics` | Inspect aggregate performance and equity behavior |
| Risk | `/risk` | Review risk calculations and position-sizing estimates |
| Stress lab | `/stress-lab` | Model shocks, inspect attribution, save and replay scenarios |
| Scanner | `/scanner` | Review engine-derived or fetched market candidates |
| Heatmap | `/heatmap` | Day, week and month moves of 119 NSE stocks by sector, US stocks, coins and NSE sector indices |
| Market internals | `/internals` | Breadth, new highs and lows, and sector strength under NIFTY |
| Multi-timeframe | `/multiframe` | See whether trend, MACD and RSI point the same way on four timeframes |
| Optimizer | `/optimizer` | Explore portfolio allocations and diversification |
| Calendar | `/calendar` | Review recurring/earnings/custom events |
| Settings | `/settings` | Change own password; admins provision team access |
| Broker | `/broker` | Admin-only Dhan credential management |
| Control room | `/control-room` | Admin-only checklist and order-event display |
| Report | `/report` | Read a consolidated report; `/report.csv` exports it |

The console can be installed as an app from the browser's address bar. It needs a
connection; there is no offline copy.

Page-level authentication does not imply that every backing API is authenticated.
See Section 12 and the endpoint inventory before exposing any screen publicly.

### Daily Paper Session

1. Start one paper engine and confirm the expected symbols and timeframe.
2. Check data freshness and provider failures before interpreting signals.
3. Review open positions, daily-loss status, and available sizing.
4. Use strategy toggles deliberately; these are runtime controls, not a durable configuration deployment.
5. Review closed trades and add journal notes during or after the session.
6. Export needed reports and stop the engine cleanly before state maintenance.

No trade may be opened when calculated integer quantity is zero. That is valid
behavior for small capital or expensive instruments, not necessarily a strategy bug.
Market observation and simulated execution do not establish real-world fill quality.

### Team Accounts

An administrator opens Settings -> Team Access, chooses a username, password, and
`user` or `admin` role, then creates the account. Share initial passwords using a
secure channel. Users sign in and change their own password in Settings by entering
the current password and matching new-password fields.

Usernames are normalized to lowercase during creation, contain 3-32 characters,
and match `[a-z0-9][a-z0-9_.-]{2,31}`. Login should use the stored lowercase name.
The default password policy requires at least 10 characters, uppercase, lowercase,
a digit, and a symbol. Admin reset does not require the old password.

There is no public registration, email verification, self-service forgotten-password
flow, or mandatory password change after an admin reset. Password changes sign
the account out of its other sessions. The reset UI currently uses a browser prompt,
so its password entry is not a masked password field.

### Research Workflow

Run backtests in an isolated research copy, not alongside an operating portfolio.
Select generated versus real data explicitly. The general backtest API defaults
to generated data. With real data requested, failed symbols are excluded and an
all-symbol failure returns an error; it does not automatically replace that run
with synthetic prices.

Record capital, symbols, strategy, data source/window, configuration, and software
revision with each interpretation. Inspect sample size, drawdown, and sensitivity
to fees/slippage before treating a result as useful.

### AI Trading Desk (`/agents`, mnemonic `DESK`)

A multi-agent research desk modelled on TradingAgents (Tauric Research,
Apache-2.0) and run on Claude or Gemini. Set `GEMINI_API_KEY` (free tier) or
`ANTHROPIC_API_KEY` in `.env` and restart.
One run, about a dozen model calls and one to three minutes:

1. The console builds a point-in-time case file: daily technicals, NIFTY or S&P
   regime and India VIX, fundamentals and analyst consensus, three weeks of company
   headlines, the news sentinel, and the book's holding in the symbol.
2. Technical, Fundamentals, News, and Sentiment & Positioning analysts report in
   parallel. There is no social-media feed; positioning comes from proxies.
3. Bull and Bear researchers debate, the Research Manager rates the case, the
   Trader proposes entry, stop and target, and Aggressive, Conservative and Neutral
   risk analysts argue. The Portfolio Manager decides on a five-tier scale using
   lessons from the desk's settled past calls.
4. The execution desk applies fixed rules: 1% of capital at risk per idea
   (`AGENTS_RISK_PER_IDEA_PCT`), at most 20% in one position, stops between 0.5 and
   4 ATR, no trade below 1R reward/risk and half size below 1.5R, delivery costs.
   It never shorts cash shares: a bearish call is AVOID, TRIM or EXIT.

The output is research. Nothing is ordered. Use **Settle due** (or the next run)
to score decisions whose horizon has passed against their benchmark; the
scorecard shows hit rate and average alpha by rating, which is the evidence for
whether to trust the desk. Spending is capped by `AGENTS_DAILY_BUDGET_USD`,
`AGENTS_DAILY_RUNS_PER_USER` and `AGENTS_MAX_CONCURRENT`. Runs are visible to every
signed-in user.

## 6. Architecture

### Current System

```mermaid
flowchart TD
    Browser[Browser: Jinja pages and JavaScript] --> Flask[Flask dashboard]
    Flask --> Auth[JSON users and session controls]
    Flask --> Research[Backtest, analytics, optimizer, stress]
    Flask --> Broker[Broker and control blueprints]
    Flask --> Data[Market-data services]
    Launcher[run_paper.py] --> Engine[PaperTradingEngine thread]
    Launcher --> Flask
    Launcher --> Scheduler[Scheduler thread]
    Engine --> Signals[Indicators and signal aggregation]
    Signals --> Risk[RiskManager]
    Risk --> JSON[Paper state JSON]
    Research --> SQLite[(SQLite)]
    Data --> SQLite
    Data --> Yahoo[Yahoo Finance]
    Broker --> Dhan[Dhan profile API]
    Postback[Dhan-compatible postback] --> Broker
    Broker --> SQLite
    Scheduler --> SQLite
```

### Process Model

`engine_host.start` constructs one engine, registers it with `dashboard.init_engine`
and starts the scheduler and engine threads. `run_paper.py` calls it and serves Flask
without the reloader; Gunicorn calls it in its worker, in paper mode only. A lock file
(`engine.lock`) allows one engine per data directory.
The module-level `dashboard.engine` starts as `None`.

Multiple Gunicorn workers also have separate caches, rate limiters, counters, and
runtime sets. A separately started engine cannot share its Python object with
those workers. A message/API boundary or shared service is needed for that design.

### Module Ownership

| Module | Responsibility |
| --- | --- |
| `dashboard.py` | Flask app, most routes, page rendering, application glue |
| `run_paper.py` | Combined launcher and shutdown handlers |
| `engine_host.py` | Starts engine and scheduler for both launchers; one-engine lock |
| `paper_trader.py` | Data polling, engine loop, simulated lifecycle, legacy live hook |
| `risk_manager.py` | Position sizing, positions/exits, daily state, JSON persistence |
| `config.py` | Trading constants, strategy parameters, market groups |
| `indicators.py`, `strategies.py`, `sj_algo.py` | Technical calculations and signal rules |
| `sj_engine.py`, `sj_swing.py`, `sj_research.py` | Vectorised daily engine; SJ v2 rules, price cache, backtest and paper book; CLI that reproduces its research |
| `sj_lab.py`, `market_internals.py`, `evening_brief.py` | Rule maps, breadth and sectors, the message after each close |
| `market_calendar.py`, `json_store.py`, `page_assets.py` | Holidays and scheduled events; safe small JSON files; cached page scripts and styles |
| `indicator_windows.py` | Indicators for every trailing window at once, used by the intraday backtests |
| `backtest.py`, `multiframe_backtest.py` | Historical/generated research execution |
| `risk_analytics.py`, `monte_carlo.py`, `optimizer.py` | Analytical models |
| `market_data.py`, `market_history_service.py` | Quote/overview access and stored OHLCV |
| `symbol_search.py`, `economic_calendar.py` | Symbol lookup and calendar construction |
| `stress_lab.py`, `stress_routes.py` | Pure stress model and authenticated snapshots |
| `broker_connection.py`, `dhan_client.py` | Connection administration and legacy SDK adapter |
| `execution_control.py` | Advisory readiness and postback normalization/storage |
| `auth.py`, `security.py`, `middleware.py` | Accounts, sessions, CSRF, validation, rate limits |
| `database.py` | SQLite schema, queries, JSON migration |
| `alerts.py`, `reports.py`, `backup.py` | Notifications, reporting, exports, backup helpers |
| `scheduler.py`, `monitoring.py`, `logger.py` | Scheduled tasks, process metrics, logging |
| `templates/`, `static/ticker.js` | Server-rendered UI and ticker animation |

## 7. Market Data

Configured groups include NSE stocks, US stocks, US ETFs, crypto, and indices.
Default active groups are `nse_stocks` and `crypto`. The configuration supports
NSE/BSE suffix conversion and pass-through US/crypto/index symbols. Unknown symbols
can fall back to NSE heuristics; validate market classification rather than blindly
appending exchange suffixes.

### Top Ticker

The top strip displays Yahoo Finance snapshots derived from daily histories, not a
live Dhan WebSocket feed. The overview serves cached data immediately while a
single-flight background refresh runs per process. Refresh attempts are spaced at
30 seconds, with stale classification after 90 seconds. A five-thread fetch pool
collects the configured overview instruments.

The browser maintains stable items for an unchanged instrument set, updates text,
duplicates the group for scrolling, and uses fixed item widths. It pauses when the
tab is hidden and respects reduced-motion preferences. Request timeout and retry
handling are independent of animation. Slow scrolling and stale quotes are different
problems and should be diagnosed separately.

### Stored History

`market_history_service.py` persists ingest metadata and OHLCV rows. Default windows
are 6 months for daily bars, 30 days for hourly/30-minute bars, and 5 days for
15/5-minute bars. Incremental requests use shorter windows once stored bars exist.
These are code defaults, not guarantees of provider availability or completeness.

The history API accepts `period`, `interval`, and `refresh`. Without refresh, it may
reuse a matching batch indefinitely; there is no universal freshness SLA. Overlapping
upserts move a bar's batch reference to the newer batch, so old batch membership
does not represent an immutable historical dataset.

The CLI `--source` is a storage label, not an automatic provider switch. The default
provider still uses yfinance unless a different provider is injected in code.

### Data Quality Boundaries

There is no comprehensive corporate-action audit, symbol-master reconciliation, or
guaranteed complete intraday history. `market_data.resolve_ticker` is the one place that
decides which exchange a symbol belongs to. `market_calendar.py` holds the published NSE
holidays, Fed and US statistics dates and computes NYSE holidays; add the new NSE circular
each December. Research converts accounts filed in another currency (Infosys, HCL Tech) at
today's rate and says so, and leaves them blank when no rate is available. Do not interpret INR-labelled mixed-market totals
as converted multi-currency accounting.

## 8. Strategies and Risk

The base strategy family includes Opening Range Breakout, VWAP/SuperTrend/RSI
confluence, RSI divergence/momentum, Bollinger squeeze, MACD/volume, mean reversion,
EMA/ATR scalping, and ADX/volume momentum breakout. SJ Algo v2 (`sj_swing.py`) is a
separate daily swing strategy for NSE cash stocks: buy a 5-day drop of 8% or more in a
stock above its 200-day average while NIFTY 50 is above its own, sell at the next open
after the first close above the 5-day average, after 10 sessions, or on a 3-ATR stop.
A position is 1/15 of equity, or 1/6 on a sell-off day when 8 or more stocks qualify
together (`SJ_SWING_PANIC_BREADTH`, `SJ_SWING_PANIC_SLOTS`); those days carry most of
the edge. When more stocks qualify than there is room for, the biggest percentage falls
are bought first (`SJ_SWING_RANK_BY`). `SJ_SWING_MIN_BREADTH = 8` trades sell-off days
only. It keeps its own paper book (`sj_swing_state.json`), advanced by the scheduler, with
delivery charges (STT both sides, stamp duty, DP charge). New entries pause when
`SJ_ALGO` is disabled on the Strategies page or the news sentinel reports PANIC.
The older intraday SJ engine (`sj_algo.py`: trend-pullback, momentum-breakout and
extreme-reversal modes) lost money after costs on real 15-minute data and remains only
in `backtest.py` for reference.

Strategy settings given in minutes hold on every bar length: the opening range is the
first 15 minutes on 5 and 15-minute bars, and one bar on longer ones. A symbol without
volume never passes a volume check. Prices are rounded to the paisa from 10 up and to five
significant digits below, so rules work the same on a coin at $0.13.

Defaults are engineering inputs, not recommended trading settings. General risk
defaults are 4% risk per trade, 60% maximum position value, three open trades, and
6% maximum daily loss. Paper starting capital is 100,000 while general research
starting capital is 1,000. SJ constants differ; see the configuration reference.

### Quantity Model

For valid inputs, the shared risk manager approximately computes:

```text
scale = COMPOUND_MULTIPLIER ^ compound_level
risk_amount = capital * RISK_PER_TRADE_PCT * scale * (0.6 + 0.8 * confidence)
stop_distance = max(1.5 * ATR, 0.015 * price), when ATR > 0
stop_distance = 0.02 * price, otherwise
position_value = min(risk_amount / (stop_distance / price),
                     capital * MAX_POSITION_PCT)
quantity = floor(position_value / price)
```

Invalid/nonfinite inputs or unaffordable integer positions return zero. The sizing
stop distance is an estimate and need not equal the strategy's exact stop. The
position cap is not a complete broker margin or aggregate-exposure model.

The manager supports stop/target logic, partial profit-taking, trailing stops,
a day-end exit, and daily-loss controls. A simulated stop is not a guarantee
against gaps, slippage, disconnected clients, or unavailable liquidity.

Paper state writes use a temporary file, flush/fsync, and atomic replace. Existing
corrupt risk state raises an error rather than silently restoring fresh capital.
This improves crash behavior but is not cross-process locking or transactional
coordination with SQLite.

### Continuous Evolution and Decision Memory

The paper engine records every generated strategy candidate once per symbol,
strategy, side, price, and market timestamp. Candidate decisions distinguish
taken trades from policy blocks, operator-disabled strategies, risk/position
blocks, zero sizing, and lower-ranked eligible signals. The ledger contains no
broker credentials and is not written by the live-mode memory helpers.

Pending candidates are followed on each new candle for up to eight observations.
The system stores direction-adjusted maximum favorable excursion, maximum adverse
excursion, terminal shadow return, and whether the configured stop or second target
was observed. Same-candle polling is deduplicated. If stop and target both appear
inside one OHLC bar, the result is marked ambiguous and conservatively uses the stop;
this is not tick-level reconstruction.

The five-minute scheduler feeds completed shadow outcomes into the continuous
paper policy. Negative rejected outcomes reinforce quarantine. Five or more
rejected outcomes with average return above 0.25% and a win rate of at least 60%
can move a quarantined strategy only into 25% paper probation. They cannot promote
it directly or authorize live execution.

Every newly observed losing paper trade receives an idempotent loss autopsy. Where
entry, original stop, quantity, and path extrema exist, the autopsy calculates
favorable/adverse currency excursion and favorable R multiple. It classifies
late-session exposure, possible entry timing/direction, stop management, or profit
protection failure. Skip-trade, half-size, and break-even alternatives are explicitly
marked hypothetical; they are diagnostics, not causal proof or profit forecasts.

### Edge Audit: Ghost Ledger and Honesty Score

The SJ page's **Edge Audit** tab answers two questions the rest of the console does not.

**Which rules earn their keep?** The ghost ledger (`ghost_ledger.py`) takes every
setup that exactly one gate blocked and follows it to its exit using the backtest's
own rules (the engine that runs the backtest itself). Each ghost is charged in full at the per-slot notional. Only one ghost per
stock and gate is open at a time, so a dip that stays blocked for a week counts once.
Filter gates (market regime, trend, close confirmation) pass when the trades they
blocked lose money on average. The book-full gate (no free slot or cash) passes when
the setups it skipped did worse than the ones taken. Verdicts need 20 blocked trades and a 90% bootstrap
interval that excludes zero. The Evolution page shows the same scorecard for the
paper engine's gates from `signal_decisions`, with tribunal vetoes split by the desk
that voted VETO.

**How much of the backtest should you believe?** The honesty score (`honesty.py`)
runs ten checks. One is a deflated Sharpe ratio over every configuration ever tried:
the research's recorded grid plus each non-default rule set a user backtests, which
`research_trials` remembers. Correlated configurations count as fewer independent
trials. The others are the walk-forward result, trade count and t above 3, the
break-even charge multiple, stability to nearby rules, edge over random entries,
consistency across years, the NIFTY 50 benchmark, and survivorship. Intraday backtests
on generated prices are capped at grade F, and a backtest that fails the
multiple-testing check cannot score above B.

Both are evidence about the rules, not forecasts. Ghosts overlap in time, so their
totals are not an alternative equity curve.

### Research Passports

Every SJ backtest, ghost ledger and honesty score carries a passport
(`passport.py`, table `research_passports`). It holds a SHA-256 of every price used,
the rules, the charge constants, hashes of the source files and the library versions.
Identical inputs share one passport id. If they ever produce a different result, the
passport is marked non-deterministic. **Verify** on the Edge Audit tab reruns a
passport on the same dates of today's data and names what drifted: re-adjusted
prices, days that rolled out of the 10-year download, code, charges, or (for the
honesty score) newly recorded trials. **Compare** shows the rule, charge and code
differences between two passports, then the result differences.

### Event-Day Stress Test

The Risk Lab tab replays past RBI policy decisions, Union Budgets and general-election
results (`event_stress.py`). Each event is measured on the first session that could
react to it. The test reports how NIFTY 50 and the SJ v2 backtest behaved on those
sessions compared with normal days, and whether trades held across an event did worse.
For every open paper position it gives median, 1-in-10 and worst rupee outcomes from
that stock's own history. RBI decision days (October 2016 onwards) were checked
against the RBI's own policy-statement archive on 2 November 2026. Upcoming meetings
come from the RBI's published 2026-27 schedule, so add each new year's schedule when
it is announced. The unscheduled COVID-era Governor's statements of 17 April 2020
and 5 May 2021 are not counted as MPC decisions. Budget and election dates come from
the public calendar.

### After-Tax Returns

`tax.py` applies Indian tax to each closed trade by financial year:
- Short-term gains: 15%, rising to 20% on sales from 23 July 2024.
- Long-term gains: 10% above Rs 1 lakh, becoming 12.5% above Rs 1.25 lakh.
- 4% cess and the configured surcharge on top.
- Loss set-off, and an 8-year carry-forward.
- STT added back to the gain, because it is not deductible.

`TAX_TREATMENT=business` taxes net P&L at `TAX_BUSINESS_RATE` instead. Each year's tax
leaves the account on 31 March, and later gains shrink in proportion. The Analytics
tab shows the year-by-year bill and an after-tax equity line. The paper book shows
the tax accrued in the current year. This is not tax advice.

### AI Desk Calibration

On the AI Trading Desk page, **Agent calibration** (`desk_calibration.py`) checks
each agent's stated confidence against how often its call matched the alpha that
followed. The four analysts, the research manager, the trader and the portfolio
manager are each scored with a hit rate and 90% interval, a Brier score, a skill
score and an overconfidence figure. Verdicts appear after 20 settled calls.

## 9. Stress Model

Model version: `linear-gap-v1`. Inputs use one chosen currency (INR, USD, EUR, GBP)
with no conversion. The user supplies reference prices and shock multipliers;
the application does not estimate those multipliers from market data.

| Input | Accepted Range |
| --- | --- |
| Equity | 1 to 1e15 |
| Market shock (%) | -50 to +50 |
| Exit cost (bps) | 0 to 1,000 |
| Loss budget (%) | 0.1 to 100 |
| Positions | 1 to 100 unique symbols |
| Quantity and reference price | 0.000001 to 1e9 each |
| Beta/shock multiplier | 0 to 5 |
| Side | `LONG` or `SHORT` |

For each position:

```text
stressed_price = max(0, reference_price * (1 + shock_pct * beta / 100))
gross_pnl = (stressed_price - reference_price) * quantity * direction
exit_cost = stressed_price * quantity * exit_cost_bps / 10000
net_pnl = gross_pnl - exit_cost
```

Direction is +1 for long and -1 for short. Portfolio loss is compared with the
starting-equity loss budget. The curve samples integer shocks from -50% to +50%;
the nearest breach is the sampled breach with the smallest absolute shock. It
is not an exact analytical threshold or the probability of a loss.

The attribution table's `pnl_without_position` subtracts that position's modeled
P&L while holding starting equity fixed. It does not model the trade required to
remove a holding today. Financing, taxes, entry fees, options convexity, variable
liquidity, and FX are excluded. Equity after stress can become negative.

### Saved Replay

Snapshots are owner-scoped, UUID-addressed records with a name, UTC timestamp,
model version, canonical result JSON, and SHA-256 hash. Save recalculates on the
server. Replay checks the stored hash, model version, and recomputed result.

```mermaid
sequenceDiagram
    participant U as Signed-in user
    participant A as Stress API
    participant M as Pure model
    participant D as SQLite
    U->>A: POST name and inputs
    A->>M: Validate and evaluate
    M-->>A: Canonical result
    A->>D: Owner, result, version, hash
    A-->>U: 201 with snapshot ID
    U->>A: GET snapshot ID
    A->>D: Lookup ID and owner
    A->>M: Verify hash and recalculate
    A-->>U: Verified replay or 409
```

Hashes detect ordinary modification or model drift; they are not digital signatures
and cannot stop a database administrator replacing both content and hash. Replay
does not refetch historical prices. The snapshot is a hypothetical input/output record.

## 10. Broker and Execution

### Connect Dhan Without Trading

1. Sign in as an administrator and open `/broker`.
2. Enter a Dhan client ID and access token from your own broker account.
3. Test the connection; the server calls the Dhan profile endpoint only.
4. Save the connection after validation succeeds.
5. Retest the saved connection as needed; remove or replace it only outside live mode.

The implementation calls `https://api.dhan.co/v2/profile` with the access-token
header, disallows redirects, and applies connect/read timeouts of 4/10 seconds.
It verifies the returned client ID and rejects error responses. A profile check
does not test order permissions, funds, margin, market-feed freshness, or actual fills.

Credentials are Fernet-encrypted in the SQLite settings record. Encryption key
material is derived from `BROKER_ENCRYPTION_KEY`, or the Flask secret as fallback,
using SHA-256 with a domain prefix. Persist the key securely and back it up separately.
Changing it makes previously saved credentials unreadable until reconnected.
Connection responses return metadata, not raw tokens or ciphertext. Client ID and
profile metadata remain visible to authorized administrators.

### Control Room

The readiness endpoint checks a saved broker record, a check timestamp younger
than 24 hours, a postback secret, a stopped engine, paper mode, and positive risk
constants. `ready=true` means this limited checklist passes. It is not permission
to trade and does not gate every legacy order path.

Limitations include no parsed token-expiry enforcement, no rejection of future
check timestamps, no meaningful upper bounds for risk settings, and no broker-state
reconciliation. The HTML page is admin-only; the readiness and event APIs allow any
authenticated session and the events are not owner-scoped.

### Postback Ledger

`POST /api/webhooks/dhan/<token>` uses `DHAN_POSTBACK_SECRET` as a bearer URL token,
compares it in constant time, and requires a saved matching broker client ID. It
normalizes supported order statuses and deduplicates exact canonical payloads by
SHA-256. Raw payloads are retained alongside selected normalized fields.

This is not cryptographic proof that Dhan originated a request. The secret-bearing
URL can leak into access logs; redact it at every proxy and application access-log
layer before configuring external callbacks. Do not publish a real callback URL
in tickets, screenshots, or documentation.

Identical events are deduplicated, but reordered events, semantically equivalent
payloads, and lifecycle transitions are not reconciled. A `price` fallback can be
stored as `traded_price`; it must not be assumed to represent a confirmed fill.
The ledger is append-oriented application code, not an immutable database.

### Legacy Live Adapter

`paper_trader.py` contains a live-order hook through `dhan_client.py` and optional
`dhanhq`, which is not in the base requirements. It uses a static instrument map
and an SDK call shape that has not been verified here against current broker APIs.
Saved credentials take precedence over environment and config fallbacks.

Do not enable this path for real funds. Local positions can be opened before broker
confirmation; complete entry/exit/partial-fill reconciliation is absent. Failure
during initialization can fall back to paper mode, and a displayed configured mode
can differ from effective engine mode. Completing the live lifecycle requires
engineering and broker-specific validation, not just adding a token.

## 11. Storage

### Persistent Assets

Every file below lives in the data directory, `JTC_DATA_DIR` (default: the code
directory; see [paths.py](../paths.py)).

| Asset | File | Contents and Handling |
| --- | --- | --- |
| Main SQLite DB | `trading_console.db` (+ `-wal`, `-shm`) | Research, history, settings, event records |
| Users | `users.json` | Usernames, roles, password hashes/salts, session versions; sensitive |
| Paper state | `paper_state.json` | Shared operating risk/position state |
| SJ v2 paper book | `sj_swing_state.json`, `.cache/sj_swing/` | Swing positions and orders; daily prices as compressed NumPy (`daily_<years>y.npz`), topped up with recent bars |
| Legacy portfolio | `portfolio_state.json` | Pre-SQLite engine state, read only as a fallback; backtests never touch it |
| Journal | `trade_journal.json` | Journal notes, each tied to its trade |
| Price alerts | `price_alerts.json` | Saved alert definitions |
| Calendar | `custom_events.json`, `.earnings_cache.json` | Custom events and cached results dates |
| Symbols | `nse_stocks.json` | Weekly NSE listing refresh |
| Scheduler | `scheduler_state.json` | Last-run timestamps |
| Logs/backups | `trading_console.log`, `paper_trades.log`, `backups/` | Operational data; restrict access |
| Environment | `.env` beside the code, or the service environment | Keys and tokens; never commit or package |

SQLite uses WAL mode and enables foreign keys on connections. The schema is created
with `CREATE TABLE IF NOT EXISTS` on the first connection to a database file, not at
import, so importing a module no longer writes to the database; there is no
versioned schema migration framework.

### Relational Dictionary

| Table | Key | Principal Data / Constraints |
| --- | --- | --- |
| `trades` | Integer `id` | Symbol, strategy, prices, quantity, P&L, times; side LONG/SHORT; status OPEN/CLOSED |
| `journal_notes` | Integer `id` | `trade_id` FK with cascade delete; notes, lessons, JSON tags, rating 1-5 |
| `equity_snapshots` | Integer `id` | Timestamp, capital, drawdown percentage |
| `backtest_results` | Integer `id` | Name, JSON config/trades, summary metrics |
| `user_settings` | Integer `id`; unique `key` | Shared JSON/string settings; encrypted broker payload is one value |
| `market_data_batches` | Integer `id` | Symbol/type/interval/source/window, row count, checksum, status/error, fetch time |
| `market_ohlcv` | Integer `id` | OHLCV and timestamp; unique symbol/timeframe/timestamp/source; nullable batch FK |
| `stress_runs` | Text UUID `id` | Owner, name, UTC time, model version, result JSON/hash |
| `dhan_order_events` | Integer `id`; unique `event_hash` | Account/order IDs, status, quantities, prices, raw payload, receipt time |
| `audit_events` | Integer `id` | Actor, route template, request ID, status, source address; no request bodies |
| `signal_decisions` | Integer `id`; unique `fingerprint` | Candidate identity, decision, policy version, observed path and shadow outcome |
| `loss_autopsies` | Integer `id`; unique `trade_fingerprint` | Loss classification, excursion evidence, hypothetical alternatives |
| `research_trials` | Integer `id`; unique strategy/config hash | Each distinct backtested configuration, its Sharpe, observations and run count |
| `research_passports` | Text 16-hex `id` | Kind, full passport JSON, result hash, run count, non-determinism flag |

Indexes support trade symbol/strategy/status, equity timestamps, setting keys,
market symbol/timeframe/time, ingest batches, stress owner/time, and order/time.
There is no relational user table or foreign key enforcing stress ownership against
the JSON account store. Most other tables have no user/account ownership column.

### Migration and Consistency

On dashboard import, `migrate_from_json()` skips trade migration when any trade
already exists. Otherwise it imports both portfolio and paper JSON state and
attempts journal migration. This is an initial import, not ongoing synchronization,
and it is not a robust resumable migration after partial failure. No page reads the
imported `trades` table: the report, exports, analytics, journal and Evolution Lab all
use the running account.

The existence of a table does not mean every UI uses it as its sole source.
Operating JSON state, SQLite history, and process memory coexist. Use source-specific
checks before reconciling reports or restoring data. Backups must cover all relevant
assets, not only the SQLite file.

## 12. Security

### Implemented Controls

Passwords use salted scrypt (`N=16384`, `r=8`, `p=1`, 32-byte output, random 16-byte
salt). Explicit legacy SHA-256 records remain supported by the verifier. Session
cookies are HttpOnly and SameSite=Lax; Secure is configurable. Permanent session
lifetime defaults to eight hours and is refreshed through requests.

CSRF checks apply to state-changing requests using `X-CSRF-Token` or the
`csrf_token` form field. Login and the Dhan webhook prefix are exempt. Rate limits
and failed-login tracking use process-local memory. Default lockout configuration
is five failures within a 15-minute window.

Strict admin checks reload the current user's role for team management and the
control page; broker administration has its own current-user check. Stress snapshots
are filtered by session owner. Parameterized SQL is used by the storage helpers.

### Known Gaps

| Finding | Consequence | Required Direction |
| --- | --- | --- |
| CSRF is not authorization | A token alone does not identify a permitted trading operator | Enforce identity and role on each operation |
| Session-only page `require_auth` | Removed users may briefly render HTML, although APIs reject them | Current-user validation and session revocation for pages |
| Shared trading data | Separate logins do not isolate portfolios | Explicit ownership and broker-account authorization |
| In-memory rate limits/lockouts | Workers/restarts do not share enforcement | Shared durable throttling and audit |
| JSON user read/modify/write | Thread lock does not make whole workflow multi-process safe | Transactional user store |
| Login CSRF exempt | No dedicated login-token verification in handler | Add login CSRF protection |
| Webhook secret in path | Secret exposure through access logs | Redaction and broker-origin verification design |
| Non-versioned mutable storage | Limited audit/recovery guarantees | Migrations, transaction boundaries, tested recovery |

Additional boundaries: no MFA, secure invitation flow, full read/login audit coverage,
tenant isolation, or demonstrated penetration test. Existing headers do not amount
to a comprehensive content-security policy. No customer-data retention or deletion
policy is implemented end to end.

Do not expose this installation directly to the public internet. A private network
reduces exposure but does not repair application authorization defects.

## 13. Deployment

### Existing Artifacts

| Artifact | Purpose | Current Caveat |
| --- | --- | --- |
| `gunicorn.conf.py` | gthread server, paper engine and scheduler | One worker while the engine runs; state is process-local |
| `Dockerfile` | Python 3.11 multi-stage non-root image | `.dockerignore` keeps `.env`, databases and state out; code is root-owned |
| `docker-compose.yml` | App, data volume, optional proxy | Read-only root; all writes go to the `jtc_data` volume (`JTC_DATA_DIR=/app/data`) |
| `nginx.conf` | Reverse proxy/TLS template | Requires environment-specific review and certificates |
| `jtc.service` | Hardened systemd unit | State in `/var/lib/jtc` via `StateDirectory=jtc` |
| `.github/workflows/ci.yml` | Lint, tests, imports, image health smoke | Health is not functional trading validation |

All runtime state lives in one data directory chosen by `JTC_DATA_DIR`
([paths.py](../paths.py)): the SQLite database and its WAL/SHM files, `users.json`,
engine and scheduler state, caches, backups and logs. Docker mounts a volume
there and keeps the root filesystem read-only; the systemd unit uses its state
directory. Unset, the data directory is the code directory, as in earlier
versions. Gunicorn's forwarded-header trust is broad; restrict it to real
trusted proxies in a hardened deployment.

### Recommended Future Topology (Not Implemented)

```mermaid
flowchart LR
    User[Authorized user] --> Proxy[TLS proxy and request limits]
    Proxy --> Web[Stateless authenticated web API]
    Web --> Store[(Transactional shared store)]
    Web --> Jobs[Durable job queue]
    Jobs --> Research[Isolated research workers]
    Executor[Single-leader execution service] --> Store
    Executor --> Broker[Broker adapter]
    Broker --> Reconcile[Fill and position reconciler]
    Reconcile --> Store
```

Before adopting this topology, define ownership, order idempotency, durable state,
and recovery semantics. More workers are not a substitute for these boundaries.

## 14. Operations and Recovery

### Health and Monitoring

`GET /api/health` returns `status`, engine attachment, configured mode, and a local
timestamp. It does not check database integrity, provider freshness, broker account
status or whether trades are filling. `engine_running` is true while the trading loop
thread is alive; `healthy` alone only means the route responded.

`/api/metrics` requires login. `/api/metrics/prom` requires either a current login
or a matching `METRICS_TOKEN` bearer token. Metrics include uptime, requests, errors, process memory,
engine running/equity, and database trades. They are process-local observations;
multi-worker scraping is not an aggregated fleet view.

Responses include `X-Request-ID`. Log correlation is helpful, but a supplied request
ID is not trusted proof of identity. Avoid logging tokens, passwords or session
cookies. The secret segment of the Dhan postback URL is masked in the werkzeug and
Gunicorn access logs and in the application log files.

### Scheduled Jobs

Both launchers start a daemon scheduler which checks every five minutes.
Intended jobs include weekly NSE-symbol refresh, daily database backup, daily
historical backfill, hourly equity snapshots, price alerts, the SJ paper book, and the
evening brief after each close.
Job timestamps live in a JSON file; there is no durable queue or distributed lease.

Continuous paper evolution and loss autopsy also run on this cycle and react only
when a completed paper trade or shadow outcome adds evidence. Review logs and actual
rows for every scheduled job.

### Backup Policy

The scheduler and `POST /api/backup` share one helper, `backup.create_backup()`.
It copies the database with SQLite's online backup API, so the copy is consistent
while the app runs and includes commits still in the WAL. The copy is converted to
a single file, passes `PRAGMA quick_check` before it is kept, and lands in
`$JTC_DATA_DIR/backups/trading_console_YYYY-MM-DD_HHMMSS.db`. The newest
`BACKUP_KEEP` files (default 14) are kept.

This covers the database only. For a full application backup, stop all writers and
also archive `users.json`, the JSON state files, configuration and the exact source
revision. Keep encryption keys separately in a secure recovery store. Encrypt
backup media and test restoration in an isolated directory.

### Restore Runbook

1. Stop every engine, web worker, scheduler, and maintenance writer.
2. Preserve the current installation and its SQLite WAL/SHM files as an incident copy.
3. Select a known backup set; verify integrity and its matching configuration/key version.
4. Restore into a separate directory first. Do not copy over a database with active connections.
5. Restore associated JSON/user state consistently; preserve account ownership and key material.
6. Validate counts, latest timestamps, open positions, and saved stress replay in the isolated copy.
7. Reconnect broker credentials if the original encryption key is unavailable.
8. Resume paper-only operation and compare expected state before any broader release.

`backup.restore_backup(filename)` checks the backup's integrity and writes it back
through SQLite's backup API, which keeps the WAL consistent; still stop every
writer first so no process keeps working from pre-restore state. Recovery-point and
recovery-time objectives have not been measured; establish them through drills.

### Incident Response

For suspicious login or token exposure, restrict network access, preserve logs,
revoke the affected broker token at the broker, and rotate application secrets as
appropriate. Flask-secret rotation invalidates sessions and may also break broker
decryption when used as its key. Changing or resetting a password signs out every
other session of that account (sessions carry a per-account version).

For position mismatch, stop automated activity and inspect the broker's own account
view as the authority for real orders/positions. Do not repeatedly retry an uncertain
order or trust local paper state to establish whether a broker order filled.

For corrupt state or unexpected capital, stop and preserve files. Do not delete
state merely to make startup succeed. Investigate state path, prior process count,
and backtest activity before restoring a verified backup.

## 15. Verification

### Automated Suite

```bash
JTC_DATA_DIR=$(mktemp -d) python -m pytest . -m "not e2e" -q
ruff check .
```

Point `JTC_DATA_DIR` at an empty temporary directory when running the tests:
importing the dashboard initializes its database, and this keeps that away from
real state. Lint and tests are blocking gates in the Makefile and CI.

| Suite | Coverage Area |
| --- | --- |
| `tests.py` | Core calculations, storage, authentication, routes and related regression cases |
| `test_stress_lab.py` | Stress validation/calculation, snapshots, replay and ownership |
| `test_broker_ticker.py` | Broker administration, credential handling, overview/ticker-related regressions |
| `test_execution_control.py` | Readiness, postback validation and deduplication |
| `test_trading_fixes.py`, `test_chart_data_fixes.py` | Engine, sizing, chart-data and session regressions |
| `test_research_workspace.py` | Equity research scoring, chart bars and dashboard layouts |
| `test_sj_swing.py` | SJ v2 signals, backtest, delivery costs, paper book and API |
| `tests/trading/test_sj_sizing.py` | SJ v2 breadth, sell-off sizing, leftover positions and paper-book sizing |
| `tests/trading/` | SJ engine against a slow reference, SJ Lab, internals, brief, calendar, alerts, risk numbers, optimizer, strategy inputs, research currencies |
| `tests/api/`, `tests/security/`, `tests/perf/` | Route contracts, page assets, saved files, heatmap and search; security gate; caching and outages |
| `tests/e2e/` | Playwright browser flows (`pytest -m e2e`) |
| `test_platform_fixes.py` | Route-matrix default deny, backups, data directory, kill switch, log redaction, research isolation |

Passing tests do not establish complete authorization coverage, real broker
compatibility, correct market calendars, load capacity, or safe live execution.
Mocked broker responses are not live-account validation.

### Manual Acceptance Checklist

- Start with a fresh database and provision the first admin without a default password.
- Verify ordinary users cannot create users or manage broker credentials.
- Verify password policy, login failure handling, CSRF rejection, and logout.
- Verify all sensitive routes reject unauthenticated calls (automated in `test_platform_fixes.py`).
- Check ticker movement and no overflow at 390, 768, and 1440 pixels; test reduced motion and hidden tabs.
- Test provider timeout, empty result, stale cache, and unsupported symbol states.
- Verify one paper engine resumes expected persisted positions and daily state.
- Compare backtest summary, detail, and report output from the same isolated run.
- Save/replay stress snapshots, test cross-user access denial, and detect modified records.
- Test Dhan profile failure without saving credentials or submitting any orders.
- Test repeated/out-of-order postbacks in a sandbox, then inspect stored events.
- Restore a complete backup set in isolation and document observed recovery time.

## 16. Troubleshooting

| Symptom | Likely Explanation | Action |
| --- | --- | --- |
| Startup rejects Flask secret | Missing/placeholder production secret | Configure a persistent random secret before import |
| Login succeeds but immediately returns to login | Secure cookie on local HTTP, or workers with different secrets | Local HTTP needs Secure=false; workers need one persistent secret |
| Signed out after a password change elsewhere | Password changes revoke the account's other sessions | Sign in again with the new password |
| No known password works | Existing account differs from static launcher banner | Use real account credentials or trusted admin recovery |
| Dashboard has no engine | Started `make dev`, or `JTC_RUN_ENGINE=false` | Use `run_paper.py` or `make run` |
| Requested port ignored | `PORT` overrides CLI | Inspect environment/.env and set the intended port |
| No trades despite signals | Zero affordable quantity, filters, limits, market hours | Inspect sizing and engine logs; do not remove safety checks blindly |
| Fresh capital ignored | Existing paper state loaded | Review saved state; conduct new experiments in a separate directory |
| State JSON error at startup | Corrupt operating state | Preserve and recover; do not silently reset capital |
| Backtest says "share too few common bars" | Symbols from different markets/sessions | Pick symbols that trade in the same hours (for example all NSE) |
| Backtest shows a SYNTHETIC DATA banner | "Use Real Market Data" was unchecked | Re-run with it checked; synthetic prices only exercise the code |
| Ticker numbers unchanged | Daily/delayed data or stale cache | Check timestamps/provider errors, separately from animation |
| Dhan credentials unreadable | Encryption key changed | Restore correct key or reconnect the account |
| Dhan test rejected | Expired/invalid token or account mismatch | Obtain valid own-account credentials and retest |
| POST returns 403 | CSRF or authorization failure | Check session, role, and matching CSRF token; do not globally disable CSRF |
| Webhook returns 404 | Secret missing or incorrect | Review protected secret configuration without logging its URL |
| SQLite readonly errors in Docker | `JTC_DATA_DIR` not on a writable volume | Mount the data volume at `/app/data` as in docker-compose.yml |
| Equity snapshots absent | Engine not running (`engine_running` false in `/api/health`) | Check the log for `Trading engine NOT started` |
| "The saved file is damaged" (503) | Journal notes or calendar events cannot be read | Repair or move the named file; it is never overwritten |
| Different views show different trades | JSON, SQLite, and runtime are not one authority | Trace the route's source and reconcile explicitly |

## 17. Development Guide

### Change Discipline

Start with the route and model owning the behavior. Prefer pure calculation modules
for research and thin Flask handlers for validation/authorization. New modules must
not submit orders or mutate real state during import. Add a test for every fixed
failure mode and retain precise model assumptions with financial calculations.

### Adding a Strategy

1. Review `Signal`, strategy identifiers, and aggregator contracts in `strategies.py`.
2. Implement deterministic signal generation with explicit minimum-history requirements.
3. Add parameters in `config.py`, documenting units and valid ranges.
4. Connect it to aggregation, display, and toggles without changing unrelated strategies.
5. Test missing/nonfinite data, long/short behavior, duplicate signals, and look-ahead risk.
6. Validate on isolated real histories with costs and out-of-sample partitions before promotion.

### Page Scripts

Templates share helpers in `base.html`: `fetchJSON`, `poll(job, seconds)` (stops in hidden
tabs), `newChart(el, options)` (one look for every chart), `fmtPrice`, `rupees`, `fmtPF` and
`escHtml`. Inline scripts and styles without Jinja tags are lifted into `/assets/<hash>`;
pass per-request values through `window.JTC`.

### Adding an API

Use the broker/stress blueprints as organization examples, but enforce authorization
explicitly and consistently. Define request types, limits, response shape, error
statuses, ownership, and idempotency before writing the route. Return structured
errors without secrets. Add tests for missing auth, wrong role, wrong owner, CSRF,
invalid input, provider failure, and storage failure.

### Changing Storage

Introduce versioned migrations rather than assuming `CREATE TABLE IF NOT EXISTS`
updates old schemas. Document forward/backward compatibility, index costs, backup
requirements, and rollback. Use transaction boundaries for related records. Avoid
separate JSON and database writes for one logical financial operation.

### Extending Broker Execution

Define a broker-neutral adapter contract for submit/cancel/query/fills/positions,
typed broker responses, instrument resolution, retry semantics, and correlation IDs.
Persist an order intent before transmission, then reconcile uncertain outcomes by
querying the broker. Never turn an HTTP timeout into an unconditional resubmit.

A future engine must handle partial fills, rejects, cancellations, disconnected
feeds, restarted workers, market close, and emergency stop. Validate with a broker
sandbox or controlled non-production harness before real-account approval.

## 18. Release Gates and Roadmap

### Current Priority Register

| Priority | Status (2026-10-06) | Evidence / Gap | Acceptance Criterion |
| --- | --- | --- | --- |
| P0 | Done | API default-deny | `test_platform_fixes.py` calls every route and method anonymously |
| P0 | Open | Incomplete live order/exit reconciliation | Broker positions/fills authoritative; restart and uncertain-order tests pass |
| P0 | Done | Backtests deleted `portfolio_state.json` | Backtests and multi-timeframe runs are in memory; tested |
| P0 | Done | Docker context included local files | `.dockerignore` excludes `.env`, databases, state, logs and tooling |
| P1 | Done | Backtest wrapper read an obsolete detail file | Summary, trades and equity come from the returned run |
| P1 | Done | SJ v1 backtest mutated global config | Per-run limits on the run's `RiskManager`; tested |
| P1 | Done | Compose/systemd writable paths inconsistent | One `JTC_DATA_DIR`; a fresh data directory was started, written, backed up and tested |
| P1 | Done | Raw SQLite copy backups | Online backup API with integrity check; WAL test; equity job persists snapshots |
| P1 | Partly | Shared account data and non-revocable sessions | Password change revokes sessions (tested); data ownership per account still open |
| P1 | Partly | Bearer callback URL and unfiltered event ledger | Token masked in logs, ledger admin-only (tested); stronger verification still open |
| P2 | Partly | Dependency ranges and advisory lint | Lint is a blocking CI gate; dependencies are still lower-bounded, not locked |
| P2 | Open | No immutable market dataset/run identity | Reproducible research manifests and integrity checks |

No production approval is implied by an all-green limited readiness checklist.
Do not treat a particular number of paper-trading days as sufficient proof of safety.

### Differentiating Features Worth Building

These are product proposals, not claims that nobody else has implemented them:

| Proposal | User Value | Delivery Prerequisite |
| --- | --- | --- |
| Reproducible research passport | Connect every chart to data hash, config, code revision, fees, and seed | Built for SJ research results; immutable dataset snapshots are still open |
| Signal explanation ledger | Show which inputs and rules created, rejected, or changed a signal | Versioned structured signal events (rejections are now graded per gate by the ghost ledger) |
| Shadow execution comparison | Compare model entry assumptions with observed executable prices | Reliable timestamped quotes and simulated order book assumptions |
| Counterfactual risk review | Explain how removing/reducing a position changes risk under explicit assumptions | Extend existing stress engine with tested costs and exposure constraints |
| Data-quality gate | Block analysis on stale, incomplete, or anomalous inputs | Provider provenance and quality metrics |
| Recovery rehearsal | Demonstrate what restart, outage, and duplicate callbacks do before release | Durable lifecycle state machine and fault-injection harness |
| Personal research workspaces | Separate datasets, portfolios, broker accounts, and permissions per user | Real tenant/account ownership model |

Build foundations first, then evaluate these features with representative users.
Success metrics should include reproducibility, error detection, recovery time,
and decision clarity, not just backtest return.

## 19. Glossary

| Term | Meaning Here |
| --- | --- |
| OHLCV | Open, high, low, close, volume bars |
| ATR | Average True Range, used as a volatility/stop-distance input |
| VWAP | Volume-weighted average price |
| RSI / ADX | Momentum / trend-strength indicators |
| ORB | Opening Range Breakout |
| Basis point | 0.01%; 100 bps equals 1% |
| Drawdown | Decline relative to a prior equity peak |
| Paper trade | Locally simulated position, not a confirmed broker order |
| Postback | Broker-style order update delivered to an HTTP callback |
| Idempotency | Repeating the same operation without duplicating its intended effect |
| Reconciliation | Comparing local records with authoritative broker fills/positions |
| WAL | SQLite write-ahead log; committed changes can exist outside the main DB file |
| Stress beta | User-selected linear shock multiplier, not a fitted market beta |
| Readiness | Current advisory checklist, not live-trading certification |

## 20. Documentation Maintenance

Update this manual when workflows, security boundaries, state paths, or runtime
entry points change. Update the API inventory whenever a route, method, decorator,
or input changes. Update configuration defaults together with `config.py` and any
actual environment-loading changes, not just `.env.example` text.

At each release, record the source revision, dirty-tree status, dependency versions,
test results, browser checks, restore drill, and unresolved blockers. Where a
document and the code disagree, the source and tests win.

This edition deliberately does not reproduce operational passwords, user hashes,
broker tokens, private keys, or real callback URLs.
