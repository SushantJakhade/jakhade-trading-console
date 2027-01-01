# API Reference

Reviewed 2026-12-25. Companion to the [Software Manual](SOFTWARE_MANUAL.md).
This inventory is extracted statically from the four route-bearing modules, including
nested blueprint factories, without importing the application or accessing secrets.
It lists 123 explicit route registrations. Flask also provides static-file
serving and automatic HEAD/OPTIONS behavior; these are not separately listed.

## Contract and Access Conventions

The application uses Flask cookie sessions, not general-purpose API bearer tokens.
Registered `/api/*` routes pass through a default-deny current-account check and
return JSON 401/403 responses. `/api/health` and the authenticated Dhan postback are
public exceptions; `/api/metrics/prom` also accepts `METRICS_TOKEN` as a bearer token.
State-changing requests normally require a matching session CSRF token in
`X-CSRF-Token` or the `csrf_token` form field. Login and Dhan callbacks are exceptions.
A CSRF token or rate limiter is **not** an authorization check.

Access labels describe observed route decorators, not an intended security policy:

- **Session**: `require_auth`, which checks session presence, not current account validity.
- **Admin/current user**: strict/admin broker checks reload account information.
- **None declared**: no route decorator; registered API routes remain protected by
  the centralized current-account check unless listed as a public exception.
- **Webhook token**: handler validates a bearer URL secret and matching saved account.

A JSON body on a POST, PUT, PATCH or DELETE to `/api/*` must be an object; a list,
string, number or boolean returns 400 `JSON body must be an object`. HTML and JSON
responses over 1 KB are gzip-compressed when the client sends `Accept-Encoding: gzip`.
Static files are served with a `?v=<mtime>` version and a seven-day cache lifetime.
Page styles and scripts are served from `/assets/<hash>` and cached for a year; a change
gives a new hash. JSON answers to a signed-in GET carry an `ETag`: a poll that sends it
back in `If-None-Match` gets an empty 304 when nothing changed.

`profit_factor` is `null` when there was no losing trade (pages show ∞) and `0` when
there was no winning one. A saved file that cannot be read (journal notes, calendar
events) answers 503 and is never overwritten.

Rate limits are process-local. Errors are not globally standardized: clients must
handle JSON errors, HTML errors, redirects, provider failures, and timeouts. Most
responses use JSON; page routes return HTML and export/metrics routes use their
respective content types. This is a source inventory, **not** a complete OpenAPI schema.
Input observations below are literal `get(...)` expressions, not validated type contracts;
some refer to derived data. Nested validation can live in a helper and not appear here.

## Route Inventory

| Methods | Route | Access | Explicit Limit/min | Handler |
| --- | --- | --- | --- | --- |
| GET, POST | `/login` | None declared | 10 | [login](../dashboard.py#L384) |
| GET | `/logout` | None declared | None | [logout](../dashboard.py#L406) |
| GET | `/api/health` | None declared | None | [api_health](../dashboard.py#L424) |
| GET | `/api/metrics` | Session | None | [api_metrics](../dashboard.py#L435) |
| GET | `/api/metrics/prom` | None declared | None | [api_metrics_prom](../dashboard.py#L440) |
| GET | `/report` | Session | None | [report_html](../dashboard.py#L471) |
| GET | `/report.csv` | Session | None | [report_csv](../dashboard.py#L477) |
| GET | `/` | Session | None | [dashboard](../dashboard.py#L615) |
| GET | `/backtest` | Session | None | [backtest_page](../dashboard.py#L626) |
| GET | `/strategies` | Session | None | [strategies_page](../dashboard.py#L632) |
| GET | `/journal` | Session | None | [journal_page](../dashboard.py#L650) |
| GET | `/analytics` | Session | None | [analytics_page](../dashboard.py#L656) |
| GET | `/scanner` | Session | None | [scanner_page](../dashboard.py#L662) |
| GET | `/heatmap` | Session | None | [heatmap_page](../dashboard.py#L668) |
| GET | `/internals` | Session | None | [internals_page](../dashboard.py#L2297) |
| GET | `/multiframe` | Session | None | [multiframe_page](../dashboard.py#L674) |
| GET | `/risk` | Session | None | [risk_page](../dashboard.py#L680) |
| GET | `/calendar` | Session | None | [calendar_page](../dashboard.py#L686) |
| GET | `/settings` | Session | None | [settings_page](../dashboard.py#L692) |
| POST | `/api/settings/password` | Session | None | [api_change_password](../dashboard.py#L699) |
| GET, POST | `/api/admin/users` | Admin/current user | None | [api_admin_users](../dashboard.py#L730) |
| POST | `/api/admin/users/<username>/password` | Admin/current user | None | [api_admin_reset_password](../dashboard.py#L755) |
| GET | `/api/audit/events` | Admin/current user | 60 | [api_audit_events](../dashboard.py#L774) |
| GET | `/api/status` | None declared | 60 | [api_status](../dashboard.py#L789) |
| GET | `/api/trades` | None declared | 60 | [api_trades](../dashboard.py#L798) |
| GET | `/api/signals` | None declared | 60 | [api_signals](../dashboard.py#L807) |
| GET | `/api/tribunal` | None declared | 60 | [api_tribunal](../dashboard.py#L816) |
| GET | `/api/equity` | None declared | 60 | [api_equity](../dashboard.py#L834) |
| GET | `/api/strategy-stats` | None declared | 60 | [api_strategy_stats](../dashboard.py#L843) |
| GET | `/api/watchlist` | None declared | 60 | [api_watchlist](../dashboard.py#L853) |
| POST | `/api/strategy/toggle` | None declared | 60 | [api_strategy_toggle](../dashboard.py#L862) |
| POST | `/api/watchlist/add` | None declared | 60 | [api_watchlist_add](../dashboard.py#L889) |
| POST | `/api/watchlist/remove` | None declared | 60 | [api_watchlist_remove](../dashboard.py#L902) |
| GET | `/api/strategies` | None declared | 60 | [api_strategies](../dashboard.py#L957) |
| POST | `/api/backtest/run` | None declared | 60 | [api_backtest_run](../dashboard.py#L967) |
| POST | `/api/backtest/monte-carlo` | None declared | 60 | [api_backtest_monte_carlo](../dashboard.py#L1030) |
| GET | `/api/journal` | None declared | 60 | [api_journal](../dashboard.py#L1080) |
| POST | `/api/journal/note` | None declared | 60 | [api_journal_note](../dashboard.py#L1137) |
| GET | `/api/analytics/summary` | None declared | 60 | [api_analytics_summary](../dashboard.py#L1177) |
| GET | `/api/scanner/scan` | None declared | 60 | [api_scanner_scan](../dashboard.py#L1274) |
| GET | `/api/market/overview` | None declared | 30 | [api_market_overview](../dashboard.py#L1374) |
| GET | `/api/market/movers` | None declared | 30 | [api_market_movers](../dashboard.py#L1385) |
| GET | `/api/market/quote/<symbol>` | None declared | 30 | [api_market_quote](../dashboard.py#L1397) |
| GET | `/api/market/history/<symbol>` | None declared | 30 | [api_market_history](../dashboard.py#L1412) |
| GET | `/api/market/sectors` | None declared | 30 | [api_market_sectors](../dashboard.py#L1430) |
| GET | `/api/scanner/real` | None declared | 30 | [api_scanner_real](../dashboard.py#L1441) |
| GET | `/api/heatmap` | None declared | None | [api_heatmap](../dashboard.py#L1459) |
| GET | `/api/internals` | Session | 60 | [api_internals](../dashboard.py#L2303) |
| GET | `/api/sj/brief` | Session | 60 | [api_sj_brief](../dashboard.py#L2351) |
| GET | `/api/calendar/earnings` | Session | 30 | [api_calendar_earnings](../dashboard.py#L1717) |
| GET | `/api/export/trades` | Session | 60 | [api_export_trades](../dashboard.py#L1491) |
| GET | `/api/export/analytics` | Session | 60 | [api_export_analytics](../dashboard.py#L1504) |
| GET, POST | `/api/backup` | Session | 60 | [api_backup](../dashboard.py#L1522) |
| GET | `/api/alerts` | None declared | None | [api_alerts](../dashboard.py#L1564) |
| POST | `/api/alerts/read` | None declared | None | [api_alerts_read](../dashboard.py#L1574) |
| GET, POST, DELETE | `/api/alerts/price` | None declared | None | [api_price_alerts](../dashboard.py#L1601) |
| POST | `/api/alerts/telegram/test` | None declared | None | [api_telegram_test](../dashboard.py#L1626) |
| GET | `/api/symbols/search` | None declared | None | [api_symbol_search](../dashboard.py#L1638) |
| GET | `/api/symbol/validate` | None declared | None | [api_symbol_validate](../dashboard.py#L1657) |
| GET | `/api/calendar` | None declared | 60 | [api_calendar](../dashboard.py#L1705) |
| POST | `/api/calendar/event` | None declared | 60 | [api_calendar_add_event](../dashboard.py#L1728) |
| DELETE | `/api/calendar/event` | None declared | 60 | [api_calendar_remove_event](../dashboard.py#L1756) |
| GET | `/api/risk/summary` | None declared | 60 | [api_risk_summary](../dashboard.py#L1772) |
| GET | `/api/risk/news-panic` | None declared | 60 | [api_risk_news_panic](../dashboard.py#L1839) |
| POST | `/api/risk/position-size` | None declared | 60 | [api_risk_position_size](../dashboard.py#L1847) |
| GET | `/api/multiframe/<symbol>` | None declared | None | [api_multiframe](../dashboard.py#L1871) |
| GET | `/optimizer` | Session | None | [optimizer_page](../dashboard.py#L1956) |
| GET | `/evolution` | Session | None | [evolution_page](../dashboard.py#L1966) |
| GET | `/api/evolution/analysis` | Session | 60 | [api_evolution_analysis](../dashboard.py#L1973) |
| GET | `/api/evolution/memory` | Session | 60 | [api_evolution_memory](../dashboard.py#L1991) |
| POST | `/api/evolution/run` | Admin/current user | 20 | [api_evolution_run](../dashboard.py#L2003) |
| POST | `/api/evolution/policy` | Admin/current user | 20 | [api_evolution_policy](../dashboard.py#L2016) |
| POST | `/api/optimizer/run` | None declared | None | [api_optimizer_run](../dashboard.py#L2050) |
| GET | `/sj` | Session | None | [sj_algo_page](../dashboard.py#L2104) |
| POST | `/api/sj/backtest` | None declared | 30 | [api_sj_backtest](../dashboard.py#L2155) |
| GET, POST | `/api/sj/lab` | Session | 30 | [api_sj_lab](../dashboard.py#L2195) |
| GET | `/api/sj/setups` | None declared | 60 | [api_sj_setups](../dashboard.py#L2276) |
| GET | `/api/sj/scan` | None declared | 30 | [api_sj_scan](../dashboard.py#L2286) |
| GET | `/api/sj/ideas` | None declared | 30 | [api_sj_ideas](../dashboard.py#L2318) |
| GET | `/api/sj/book` | None declared | 60 | [api_sj_book](../dashboard.py#L2332) |
| GET | `/api/sj/validation` | None declared | 20 | [api_sj_validation](../dashboard.py#L2371) |
| GET, POST | `/api/sj/ghost-ledger` | Session | 20 | [api_sj_ghost_ledger](../dashboard.py#L2437) |
| GET, POST | `/api/sj/honesty` | Session | 10 | [api_sj_honesty](../dashboard.py#L2448) |
| GET | `/api/sj/event-stress` | Session | 20 | [api_sj_event_stress](../dashboard.py#L2466) |
| GET | `/api/passports` | Session | 60 | [api_passports](../dashboard.py#L2518) |
| GET | `/api/passports/<passport_id>` | Session | 60 | [api_passport](../dashboard.py#L2536) |
| POST | `/api/passports/<passport_id>/verify` | Session | 10 | [api_passport_verify](../dashboard.py#L2547) |
| GET | `/api/passports/diff` | Session | 30 | [api_passport_diff](../dashboard.py#L2565) |
| GET | `/api/ghost-ledger/live` | Session | 30 | [api_ghost_ledger_live](../dashboard.py#L2579) |
| GET | `/api/sj/news-panic` | None declared | 60 | [api_sj_news_panic](../dashboard.py#L2587) |
| POST | `/api/sj/chat` | None declared | 30 | [api_sj_chat](../dashboard.py#L2594) |
| GET | `/api/sj/trade-history` | None declared | 60 | [api_sj_trade_history](../dashboard.py#L2750) |
| POST | `/api/sj/risk-analysis` | None declared | 30 | [api_sj_risk_analysis](../dashboard.py#L2783) |
| POST | `/api/sj/monte-carlo` | None declared | 20 | [api_sj_monte_carlo](../dashboard.py#L2809) |
| GET | `/stress-lab` | Session | None | [page](../stress_routes.py#L19) |
| POST | `/api/stress/evaluate` | Session | None | [preview](../stress_routes.py#L25) |
| GET, POST | `/api/stress/runs` | Session | None | [runs](../stress_routes.py#L34) |
| GET | `/api/stress/runs/<run_id>` | Session | None | [replay](../stress_routes.py#L65) |
| GET | `/broker` | Admin/current user | None | [page](../broker_connection.py#L131) |
| GET, POST, DELETE | `/api/broker/dhan` | Admin/current user | 20 | [connection](../broker_connection.py#L137) |
| POST | `/api/broker/dhan/test` | Admin/current user | 10 | [test](../broker_connection.py#L161) |
| POST | `/api/dhan/test` | Admin/current user | 10 | [test](../broker_connection.py#L161) |
| GET | `/control-room` | Admin/current user | None | [page](../execution_control.py#L133) |
| GET | `/api/execution/readiness` | Session | None | [api_readiness](../execution_control.py#L138) |
| GET | `/api/execution/events` | Admin | None | [api_events](../execution_control.py#L143) |
| POST | `/api/webhooks/dhan/<token>` | Webhook token | None | [dhan_postback](../execution_control.py#L151) |
| GET | `/favicon.ico` | None declared | None | [favicon](../dashboard.py#L418) |
| GET | `/assets/<name>` | None declared | None | [page_asset](../page_assets.py) |
| GET | `/api/alerts/telegram/status` | Session | None | [api_telegram_status](../dashboard.py#L1620) |
| GET | `/chart` | Session | None | [chart_page](../research_routes.py#L31) |
| GET | `/research` | Session | None | [research_page](../research_routes.py#L36) |
| GET | `/api/chart/<symbol>` | Session | 120 | [api_chart](../research_routes.py#L41) |
| GET | `/api/quotes` | Session | 60 | [api_quotes](../research_routes.py#L54) |
| GET | `/api/research/<symbol>` | Session | 30 | [api_research](../research_routes.py#L63) |
| GET | `/api/research/<symbol>/peers` | Session | 30 | [api_research_peers](../research_routes.py#L73) |
| GET, PUT | `/api/workspace/layout` | Session | 60 | [api_workspace_layout](../research_routes.py#L91) |
| GET | `/agents` | Session | None | [agents_page](../agents_routes.py#L86) |
| GET | `/api/agents/status` | Session | 60 | [api_status](../agents_routes.py#L91) |
| GET, POST | `/api/agents/runs` | Session | 30 | [api_runs](../agents_routes.py#L115) |
| GET | `/api/agents/runs/<run_id>` | Session | 120 | [api_run](../agents_routes.py#L161) |
| POST | `/api/agents/settle` | Session | 6 | [api_settle](../agents_routes.py#L171) |
| GET | `/api/agents/scorecard` | Session | 30 | [api_scorecard](../agents_routes.py#L178) |
| GET | `/api/agents/calibration` | Session | 30 | [api_calibration](../agents_routes.py#L183) |

## Handler Input Observations

Route path parameters such as `symbol`, `username`, `run_id`, and `token` are
visible in the inventory. Refer to linked source for nested payloads and response
construction. Parameter defaults shown here reflect source, not recommended values.

### GET/POST `/login`

- `request.form.get('password', '')`
- `request.form.get('username', '')`

### POST `/api/settings/password`

- `data.get('current_password', '')`
- `data.get('new_password', '')`
- `data.get('confirm_password', '')`

A successful change signs out every other session of the account; the session that
made the change stays signed in. An administrator's reset signs out all of them.

### GET/POST `/api/admin/users`

- `data.get('password', '')`
- `data.get('role', 'user')`
- `data.get('username')`

### POST `/api/admin/users/<username>/password`

- `data.get('password', '')`

### POST `/api/strategy/toggle`

- `data.get('enabled', True)`
- `data.get('strategy', '')`: one of the ids `/api/strategies` lists (case-insensitive); anything else returns 400

### POST `/api/watchlist/add`

- `data.get('symbol', '')`

### POST `/api/watchlist/remove`

- `data.get('symbol', '')`

### POST `/api/backtest/run`

- `data.get('symbols', ['RELIANCE', 'SBIN', 'TMPV', 'HDFCBANK', 'INFY'])`
- `data.get('use_real_data', False)`
- `data.get('capital', 1000)`
- `data.get('days', 60)`

The response carries `honesty`, the same report shape as `/api/sj/honesty`.
Runs on generated prices (`use_real_data` false) are capped at grade F. Real-data
runs are recorded as research trials under `INTRADAY_ALL`.

### POST `/api/backtest/monte-carlo`

- `data.get('capital', 1000)`
- `data.get('simulations', 1000)`

### POST `/api/journal/note`

- `trade_idx`: position in the trade list; 404 when there is no such trade
- `notes`, `lessons`: text, HTML-escaped; `tags`: list of short labels; `rating`: 0 to 5

Only the fields sent are changed. The answer is `{"ok": true, "note": {...}}` with the note as stored. A note
belongs to its trade, not to the index, so it stays with the trade after the account is reset.

### GET `/api/scanner/scan`

- `data.get('last_price', 0)`
- `data.get('closes', [])`
- `data.get('highs', closes)`
- `data.get('lows', closes)`
- `data.get('volumes', [1] * len(closes))`

### GET `/api/market/history/<symbol>`

- `request.args.get('period', '6mo')`
- `request.args.get('interval', '1d')`
- `request.args.get('refresh', '0')`

### GET `/api/scanner/real`

- `request.args.get('symbols')`
- `request.args.get('symbols', '')`

### GET `/api/heatmap`

- `group`: `nse_stocks`, `us_stocks`, `crypto`, `sectors` or another key of `MARKET_GROUPS`; anything else returns 400
- `period`: `1d`, `5d` or `1mo`, the change returned as `change_pct`

A list, best first, of `symbol`, `ticker`, `name`, `sector`, `price`, `as_of`, `change_pct` and the three
changes `d1`, `w1`, `m1` (1, 5 and 21 sessions; 1, 7 and 30 days for coins). `nse_stocks` is the SJ universe,
read from the prices on disk. Other groups come from Yahoo and are cached for two minutes.

### GET `/api/chart/<symbol>`

- `request.args.get('interval', '1d')`: one of `1m, 5m, 15m, 30m, 1h, 4h, 1d, 1wk, 1mo`.
  Bars carry `time` in exchange-local seconds; `4h` is aggregated from hourly bars.

### GET `/api/quotes`

- `request.args.get('symbols', '')`: comma separated, at most 20.

### GET `/api/research/<symbol>/peers`

- `request.args.get('symbols', '')`: optional comma separated custom peers (at most 6);
  without it the sector peer list for the symbol's market is used.

### GET/PUT `/api/workspace/layout`

- PUT body: `{"mode": "classic"|"custom", "widgets": [{"id", "type", "w", "h", "config"}]}`,
  validated by [workspace.validate_layout](../workspace.py); stored per user.

### GET `/api/alerts`

- `request.args.get('limit', 50, type=int)`
- `request.args.get('unread', 'false')`

### POST `/api/alerts/read`

- `data.get('id')`

### GET/POST/DELETE `/api/alerts/price`

- `data.get('condition', 'above')`
- `data.get('target_price', 0)`
- `data.get('symbol', '')`

### GET `/api/symbols/search`

- `request.args.get('q', '')`
- `request.args.get('limit', 8)`

### GET `/api/symbol/validate`

- `request.args.get('symbol', '')`

### GET `/api/calendar`

- `year`, `month`: default to the current month

Holidays, expiries and Fed, RBI and US statistics dates come from [market_calendar.py](../market_calendar.py).
A date outside the published schedules is a rule of thumb and carries `"approximate": true`.

### GET `/api/calendar/earnings`

Next results of the engine's symbols. Separate from `/api/calendar` because Yahoo may have to be asked.

### POST `/api/calendar/event`

- `data.get('date', '')`: `YYYY-MM-DD`, a real calendar date; anything else returns 400
- `data.get('category', 'custom')`: `custom`, `central_bank`, `economic_data`, `earnings` or `expiry`; anything else returns 400
- `data.get('title', '')`: text, HTML-escaped before it is stored
- `data.get('description', '')`: text, HTML-escaped before it is stored

### DELETE `/api/calendar/event`

- `data.get('id', '')`

### GET `/api/risk/summary`

VaR and CVaR in rupees and as `var_pct` of current capital, Kelly fraction, drawdown and a risk score measured
from the starting capital. Losses only: a VaR is never negative.

### POST `/api/risk/position-size`

- `data.get('capital', 0)`
- `data.get('risk_pct', 2)`
- `data.get('entry_price', 0)`
- `data.get('stop_loss_price', 0)`

All four must be finite numbers; a missing body uses the defaults and a non-numeric
value returns 400.

### POST `/api/optimizer/run`

- `symbols`: 2 to 15
- `risk_tolerance`: `conservative` (least risk), `balanced` (halfway) or `aggressive` (best Sharpe)
- `capital`: rupees

Two years of daily returns on the days every symbol traded. `min_variance`, `balanced` and `max_sharpe` are exact
long-only answers, not the best of a random sample; `portfolios` is a fixed cloud of random mixes for the chart.
`allocation` gives shares and amounts, with dollar prices converted to rupees. `missing` lists symbols without
prices, `start` and `end` the dates used. Bad input returns 400.

### POST `/api/sj/backtest`

SJ v2 (Quality Dip Reversal) on 10 years of daily bars for `SJ_SWING_UNIVERSE`.
Every field is optional; defaults come from the `SJ_SWING_*` settings.

- `data.get('capital', SJ_SWING_CAPITAL)`: 100 to 10,000,000
- `data.get('dip_threshold')`: 5-day return trigger, e.g. `-0.08`
- `data.get('slots')`, `data.get('max_hold_days')`, `data.get('stop_atr')`
- `data.get('entry')`: `"open"` (next session open) or `"close"` (signal close)
- `data.get('confirm_upper_half')`: boolean
- `data.get('panic_breadth')`: stocks that must qualify on one day for sell-off sizing (0 = equal slots); `data.get('panic_slots')`: each sell-off position is 1/this of equity
- `data.get('min_breadth')`: skip days when fewer stocks qualify (8 trades sell-offs only)
- `data.get('rank_by')`: which dips are bought first when slots run out: `fall` (biggest percentage drop) or `atr`
- `data.get('dip_lookback')`, `data.get('exit_sma')`, `data.get('trend_sma')`, `data.get('market_sma')`: days
- `data.get('cash_yield', 0)`: 0 to 0.15, annual rate credited on idle cash
- `data.get('cost_multiplier', 1)`: 0 to 5, scales every charge
- `data.get('start')`: `YYYY-MM-DD`

Returns CAGR, Sharpe, Sortino, max drawdown, Calmar, exposure, per-trade
statistics with a t-statistic, exit reasons, yearly returns, a NIFTY 50 benchmark
(`benchmark`, `benchmark_curve`), the daily `equity_curve` with `equity_dates`,
and `trade_history`. The result is remembered per user for `/api/sj/trade-history`.
A run with non-default rules or a `start` date is recorded once per distinct
configuration in `research_trials`, and lowers the honesty score's deflated Sharpe.
The response also carries `after_tax` (see tax.py): tax by financial year under
`TAX_TREATMENT`, pre- and after-tax CAGR, the tax drag, total tax and an
`after_tax_curve` aligned with `equity_curve`. `/api/sj/book` adds `tax`, the
estimated tax on the paper book's closed trades for each financial year.

### AI Trading Desk (`/api/agents/*`)

A TradingAgents-style multi-agent run on Claude (see `ta_desk.py`). Needs
`ANTHROPIC_API_KEY`; without it `POST /api/agents/runs` answers 503.

- `POST /api/agents/runs` body: `symbol` (validated), optional `capital`
  (100 to 10,000,000), `debate_rounds` and `risk_rounds` (1 to 3). Answers 202
  with `{id, status}`; the run continues in the background. 429 when the daily
  USD budget, the per-user daily run cap or the concurrency limit would be
  exceeded.
- `GET /api/agents/runs?symbol=` lists the 30 latest runs.
- `GET /api/agents/runs/<run_id>` returns the run: `status` (running, done,
  failed), `stage`, `state` (case file, analyst reports, both debates, research
  plan, trader proposal, decision), `ticket` (deterministic order ticket),
  `usage`, `cost_usd` and, once settled, `raw_return_pct`,
  `benchmark_return_pct`, `alpha_pct`, `outcome` and `reflection`.
- `POST /api/agents/settle` scores decisions whose horizon has passed against
  their benchmark and writes a reflection for each.
- `GET /api/agents/status` reports configuration, model, limits and today's spend;
  `GET /api/agents/scorecard` hit rate and average alpha by rating.
- `GET /api/agents/calibration` scores every agent that states a direction and a
  confidence (four analysts, research manager, trader, portfolio manager) on
  settled runs: hit rate with a 90% Wilson interval, mean stated confidence,
  overconfidence, Brier score, skill against the agent's own base rate, average
  alpha when following it, and a reliability table by confidence bucket.
  Verdicts (`OVERCONFIDENT`, `UNDERCONFIDENT`, `CALIBRATED`) need 20 settled calls.

### GET/POST `/api/sj/lab`

GET lists the rules that can be an axis with their values. POST takes `x` and `y` (two different axes) plus the
options of `/api/sj/backtest`, and returns the backtest for every pair, with each half of the history scored on
its own, so the page can show whether the best cell of one half still wins in the other. Every variant is
recorded as a configuration tried, which lowers the honesty score.

### GET `/api/sj/brief`

The evening brief as it stands: orders for the next open, positions, the market filter, coming events and results
of held stocks. 404 while `SJ_SWING_PAPER_ENABLED` is off.

### GET `/api/internals`

- `range`: `6m`, `1y`, `3y` or `all`

What the stocks under NIFTY are doing: share above their 50 and 200-day averages, advances and declines, 52-week
highs and lows, sectors against NIFTY and every stock. `days_old` is the age of the last bar, `missing` the number
of stocks without a price that day, and `sell_off.threshold` how many stocks must qualify for a sell-off day.

### GET/POST `/api/sj/ghost-ledger`

The ghost ledger for SJ v2: every setup that exactly one gate blocked
(`market_regime`, `trend_filter`, `close_confirmation`, `slots_full`) is
followed to its exit using the backtest's own rules and charged in full at the
per-slot notional. Each gate gets `blocked`, `win_rate_pct`, `avg_return_pct`,
`losses_avoided`, `gains_missed`, `net_effect` (positive means the gate saved
money), a 90% bootstrap interval (`ci_low_pct`, `ci_high_pct`), a `verdict` and
the latest blocked setups in `recent`. Verdicts are `EARNS_ITS_KEEP`,
`COSTS_YOU_MONEY`, `NO_CLEAR_EFFECT`, and `NOT_ENOUGH_EVIDENCE` (fewer than 20
blocked trades). Filter gates are judged on the blocked trades' mean; the slot
limit is judged on the blocked mean minus the taken mean. GET uses the default
rules and is cached per data date. POST accepts the rule overrides of
`/api/sj/backtest` plus `capital` and always runs fresh.

### GET/POST `/api/sj/honesty`

Backtest honesty score for SJ v2: a grade (A-F), a `score` (0-100) and one
entry in `checks` per test: real data, multiple testing (deflated Sharpe over
the research's configurations plus every non-default rule set the user
backtested, with correlated configurations counted as fewer independent
trials), out-of-sample walk-forward (from the research notes), sample size
(200+ trades, t above 3), cost fragility (break-even charge multiple), stability
to nearby rules, edge over random entries, consistency across years, the NIFTY 50
benchmark, and survivorship. Each check has `status` (`pass`, `warn`, `fail`,
`not_tested`), `evidence` and `explanation`. `capped_by` lists the conditions
that cap the grade. GET is cached per data date and per count of recorded trials.
POST takes the same rule overrides as the ghost ledger.

### Research passports (`/api/passports*`)

SJ backtests, ghost ledgers and honesty scores return `passport`: a 16-hex id
plus short data and code hashes. The id hashes the kind, a SHA-256 of every
OHLCV value used, the rules and run options, every charge constant, and a hash
of the source files behind the result. The same inputs always give the same
id; if they ever produce a different result the passport is marked
`nondeterministic`.

- `GET /api/passports?kind=&limit=` lists recent passports with their rules and
  headline results.
- `GET /api/passports/<id>` returns the full record: `data`, `config`, `costs`,
  `code` (per-file hashes, git commit, uncommitted edits), `engine` and `summary`.
- `POST /api/passports/<id>/verify` reruns it on the same date window of today's
  data. `status` is `REPRODUCED`, `DRIFTED` (with `causes`: data, window, code,
  costs, trials) or `UNVERIFIABLE`; `result_changes` lists what moved.
- `GET /api/passports/diff?a=&b=` compares two passports: data, rule, charge and
  code changes first, then result changes.

### GET `/api/sj/event-stress`

`?type=` `rbi_policy`, `union_budget` or `election_result`, plus `?verified_only=1`
to drop any date marked unverified. RBI decision days come from the RBI's
policy-statement archive and the published 2026-27 meeting schedule. Returns every past event mapped
to the first session that could react, NIFTY 50 moves on those sessions and
over three sessions against normal days, the SJ v2 backtest's return on event
days, whether trades held across an event did worse, and each open paper
position's own history on those sessions, turned into median, bad (10th
percentile) and worst rupee scenarios for the book. `upcoming` lists events in
the next 60 days (built-in dates, the next Budget by convention, and RBI or
Budget entries from the economic calendar). Results due within 30 days are
flagged per position when the earnings feed answers.

### GET `/api/ghost-ledger/live`

The paper engine's gates graded from completed shadow paths in
`signal_decisions`. Each path is charged an intraday round trip at the engine's
largest position notional. Tribunal vetoes are split by the desks that voted
VETO (`tribunal:cost`, `tribunal:noise` and so on).

### GET `/api/sj/setups`

Today's setups ranked by dip depth in ATR units, near misses, the NIFTY 50
200-day regime and breadth. `sell_off` gives how many stocks `qualifying` today,
the `threshold` for sell-off sizing, whether it is `active`, and the resulting
`position_pct` of equity for new positions. `provisional` is true until the day's
bar settles (16:00 IST). `/api/sj/scan` and `/api/sj/ideas` return the same data as
scanner rows and trade ideas.

### GET `/api/sj/book`

The SJ v2 paper book advanced by the scheduler: cash, positions with marks,
orders pending for the next open, closed trades, an equity series and a summary.
`orders` lists what will be bought and sold at the next open, with quantities and amounts.

### GET `/api/sj/validation`

Stress tests (costs ×2 and ×3, nearby thresholds, entry fill, no stop, fewer
slots, a shorter window, a larger book, idle-cash yield), a random-entry control,
and `research`, the snapshot of the study behind SJ v2. Cached per data date.

### POST `/api/sj/chat`

- `data.get('message', '')`

### POST `/api/sj/risk-analysis`

- `trades`, `equity`, `capital`

Returns `var_analysis`, `kelly`, `drawdown` and `risk_score` for the trades sent. `recovery_time` is the number of
steps from the deepest point back to the old high, `null` if it was never reached.

### POST `/api/sj/monte-carlo`

- `trades`, `capital`, and `simulations` (100 to 3,000)

Curves are whole rupees thinned to 200 points: 50 `sample_curves`, `median_curve` and `worst_curve`.
`return_to_spread` is the mean result over its spread (not a Sharpe ratio). `risk_of_ruin_pct` counts runs that
were below half the capital at any moment.

### GET/POST `/api/stress/runs`

- `payload.get('name', '')`
- `payload.get('inputs')`

### GET `/api/analytics/summary`

Returns the portfolio summary, or `{"empty": true, "message": ...}` with HTTP 200 when there are no trades yet.
Profit is booked on the day a trade closes. `sharpe_ratio` and `sortino_ratio` use daily results and stay `null`
until there are `days_needed` (20) of them; `days_covered` says how many there are.

### GET `/api/execution/events`

- `request.args.get('limit', 100)`

## Important Request Contracts

### Session Password Change

`POST /api/settings/password`, authenticated JSON plus CSRF:

```json
{
  "current_password": "<current password>",
  "new_password": "<policy-compliant replacement>",
  "confirm_password": "<same replacement>"
}
```

Success: `{"ok": true, "message": "Password changed"}`. Policy, confirmation, and
current-password failures return 400. Existing sessions are not revoked.

### Team Provisioning

`POST /api/admin/users` accepts `username`, `password`, and optional `role`
(default `user`; allowed `user`/`admin`). Success is 201 with `ok` and safe user
metadata. Username/password validation failures return 400; creation conflicts
return 409. GET returns `{"users": [...]}` without password material.

`POST /api/admin/users/<username>/password` accepts `{"password":"<new password>"}`.
It returns 404 for a missing account and 400 for invalid input. Both operations
require a current administrator and CSRF.

### Broker Administration

`GET /api/broker/dhan` returns `configured`, `client_id`, `profile`,
`checked_at`, `engine`, and `live_activation_available: false`.

POST to the same route accepts `client_id` and `access_token`, validates them
against Dhan, then encrypts and saves. DELETE clears the saved setting. These
mutations return 409 when the reported engine mode is live. Connection validation
errors return 400; unauthenticated/unauthorized broker access returns 401/403.

`POST /api/broker/dhan/test` (alias `/api/dhan/test`) accepts new credentials or
exactly `{"use_saved":true}`. Testing new credentials does not save them. Retesting
a saved record updates its profile/check time only if it has not changed meanwhile;
a concurrent replacement/removal returns 409. Connection responses are no-store.

### Stress Evaluation

`POST /api/stress/evaluate`, authenticated JSON plus CSRF:

```json
{
  "currency": "INR",
  "equity": 100000,
  "shock_pct": -5,
  "exit_cost_bps": 10,
  "loss_budget_pct": 5,
  "positions": [
    {"symbol": "EXAMPLE", "side": "LONG", "quantity": 10, "price": 100, "beta": 1}
  ]
}
```

For this hypothetical example, stressed price is 95, gross P&L is -50, exit cost
is 0.95, net P&L is -50.95, and equity after is 99,949.05. Response fields include
`model_version`, normalized `inputs`, `input_hash`, `selected`,
`nearest_breach_pct`, `curve`, and `assumptions`. Invalid inputs return 400.

Save with `POST /api/stress/runs` using `{"name":"Example","inputs":{...}}`.
The name is trimmed and must contain 1-80 characters. Success is 201 with `id`
and `result`. GET lists up to 100 own snapshots newest first.

`GET /api/stress/runs/<run_id>` returns a verified replay, 404 for missing/other
owner records, or 409 for integrity/version/recalculation mismatch. Database errors
in this blueprint return 503. No deletion endpoint is implemented.

### Execution Readiness and Events

`GET /api/execution/readiness` returns `ready`, `checks`, `engine`,
`last_checked_at`, and `next_action`. Checks have `id`, `label`, and `ok`.
This is an advisory result, not an activation endpoint.

`GET /api/execution/events?limit=100` returns `{"events":[...]}`. Limit is clamped
to 1-500; invalid integer text falls back to 100. Results are newest inserted first,
not chronological broker lifecycle order. Only administrators can read the ledger;
other accounts get HTTP 403.

### Dhan-Compatible Callback

`POST /api/webhooks/dhan/<token>` requires a configured bearer URL token and an
account matching the saved connection. Example field structure only:

```json
{
  "dhanClientId": "<saved client ID>",
  "orderId": "EXAMPLE-ORDER-1",
  "orderStatus": "TRADED",
  "correlationId": "EXAMPLE-CORRELATION",
  "transactionType": "BUY",
  "tradingSymbol": "EXAMPLE",
  "securityId": "EXAMPLE-ID",
  "quantity": 1,
  "filled_qty": 1,
  "tradedPrice": 100,
  "updateTime": "<broker timestamp>"
}
```

Supported statuses: TRANSIT, PENDING, REJECTED, CANCELLED, TRADED, EXPIRED,
PART_TRADED. Success is 200 with `accepted`, `duplicate`, and `event_id`.
Missing/invalid secret returns 404, account mismatch 403, malformed event 400.
No claim is made that this example exactly matches all current broker payload versions.
Do not send it to a real installation as an actual fill. Raw payloads are retained.

## Client Integration Pattern

Use same-origin requests from a signed-in page. The base template provides the
`CSRF_TOKEN` JavaScript constant; use it rather than inventing or hard-coding a token:

```javascript
const response = await fetch('/api/stress/evaluate', {
  method: 'POST',
  credentials: 'same-origin',
  headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': CSRF_TOKEN },
  body: JSON.stringify(inputs)
});
if (response.redirected) throw new Error('Session expired');
if (!response.headers.get('content-type')?.includes('application/json')) {
  throw new Error('Unexpected server response');
}
const result = await response.json();
if (!response.ok) throw new Error(result.error || 'Request failed');
```

Do not put credentials in URLs or shell history. Do not use a documented lack of
route authentication as an integration contract; those routes should be hardened.
