# Configuration Reference

Reviewed 2026-09-15; storage, `.env` loading and kill-switch sections updated 2026-10-06; settings that nothing read removed and the tables completed 2026-12-25. [Software Manual](SOFTWARE_MANUAL.md) | [API Reference](API_REFERENCE.md).

## Configuration Is Not Unified

The application uses Python constants, environment variables, CLI arguments,
SQLite settings, and saved state. They are **not** interchangeable. A variable in
`.env.example` is not evidence that the corresponding module reads it.

Order of concern:

1. `.env` beside the code is loaded by `paths.py`, the first module everything
   imports, so its values apply before any module reads them. Variables already set
   in the real environment win over `.env`.
2. Security and authentication read some values during import.
3. Trading defaults come from `config.py`, not generic environment overrides. The one
   exception is the kill switch: `TRADING_MODE=paper` forces paper mode.
4. Launcher arguments override selected defaults; `PORT` overrides `--port`.
5. Persisted paper state can restore capital/positions instead of fresh CLI capital.
6. Broker live initialization prefers saved encrypted credentials over environment/config.

## Environment Variables Read by the Implementation

| Variable | Default / Behavior | Consumer |
| --- | --- | --- |
| `JTC_DATA_DIR` | Code directory; where the database, accounts, state, caches, backups and logs live (created if missing) | paths |
| `TRADING_MODE` | Only `paper` has an effect: it forces paper mode (kill switch). It can never enable live | config |
| `BACKUP_KEEP` | 14; number of database backups kept | backup |
| `FLASK_ENV` | production; controls secret requirement, bootstrap, security defaults | auth, security, dashboard |
| `FLASK_SECRET_KEY` | Required non-placeholder in production; persistent random value | Flask sessions and fallback broker encryption |
| `DEBUG` | false in launcher; true enables Flask debug | run_paper |
| `PORT` | Overrides launcher port; Gunicorn defaults 5050 | launcher, Gunicorn |
| `HOST` | 127.0.0.1; the Docker image sets 0.0.0.0 inside the container | launcher, Gunicorn |
| `SESSION_MAX_AGE_SEC` | 28800 | security |
| `SESSION_COOKIE_SECURE` | true in production; false for local HTTP only | security |
| `CSRF_ENABLED` | true | security |
| `ACCOUNT_LOCKOUT_THRESHOLD` | 5 | security |
| `ACCOUNT_LOCKOUT_MINUTES` | 15 | security |
| `PASSWORD_MIN_LENGTH` | 10, plus character-class rules | security |
| `TAX_TREATMENT` | `capital_gains` (s.111A / 112A rates by sale date); `business` taxes net trading P&L at `TAX_BUSINESS_RATE` | tax (after-tax returns) |
| `TAX_SURCHARGE_PCT` | 0; surcharge on the tax as a fraction, e.g. 0.10 | tax |
| `TAX_BUSINESS_RATE` | 0.30; slab rate when `TAX_TREATMENT=business` | tax |
| `DEFAULT_ADMIN_USERNAME` | admin; bootstrap only when users store empty | auth |
| `DEFAULT_ADMIN_PASSWORD` | Required for production auto-bootstrap; omit for prompted provisioning | auth |
| `RATE_LIMIT_PER_MINUTE` | 60; routes can declare their own limits | middleware |
| `LOG_LEVEL` | INFO | logger |
| `LOG_FORMAT` | text, or json | logger |
| `BROKER_ENCRYPTION_KEY` | Optional dedicated persistent key; otherwise Flask secret | broker_connection |
| `DHAN_CLIENT_ID` | Used only as fallback if no saved credentials | paper_trader |
| `DHAN_ACCESS_TOKEN` | Used only as fallback if no saved credentials | paper_trader |
| `DHAN_POSTBACK_SECRET` | Empty disables valid callbacks | execution_control |
| `TELEGRAM_BOT_TOKEN` | Empty disables configured Telegram delivery | alerts |
| `TELEGRAM_CHAT_ID` | Empty means Telegram not fully configured | alerts |
| `HISTORY_BACKFILL_ENABLED` | true | scheduler |
| `HISTORY_BACKFILL_GROUPS` | Comma-separated; empty resolves to configured groups | scheduler/history service |
| `HISTORY_BACKFILL_INTERVALS` | Comma-separated, default 1d | scheduler |
| `HISTORY_BACKFILL_MAX_SYMBOLS` | Optional nonnegative digit string | scheduler |
| `EVOLUTION_AUTO_ENABLED` | true until an administrator saves an explicit preference | evolution |
| `EVOLUTION_MIN_NEW_TRADES` | 1; clamped to 1-100 | evolution |
| `EVOLUTION_ROLLBACK_TRADES` | 5; clamped to 3-100 | evolution |
| `EVOLUTION_EXPLORATION_RATE` | 0.10; clamped to 0.02-0.25 | evolution |
| `METRICS_TOKEN` | Empty; enables bearer access to Prometheus metrics when set | dashboard |
| `JTC_RUN_ENGINE` | true; runs the paper engine and scheduler in gunicorn with exactly one worker | Gunicorn |
| `WEB_CONCURRENCY` | max(2, CPU count); used only when `JTC_RUN_ENGINE=false` | Gunicorn |
| `WEB_THREADS` | 16 with the engine, 4 without | Gunicorn |
| `WEB_TIMEOUT` | 120 seconds | Gunicorn |
| `TZ` | Deployment/OS timezone setting, not a trading calendar | container/operating system |
| `NSE_EXTRA_HOLIDAYS` | Empty; extra NSE closures as comma-separated `YYYY-MM-DD` dates | config |
| `LIVE_TRADING_CONFIRM` | Unset; live mode refuses to start without the exact phrase in `.env.example` | paper_trader |
| `TRUSTED_PROXY_HOPS` | 0; reverse proxies in front of the app | dashboard |
| `FORWARDED_ALLOW_IPS` | 127.0.0.1; proxies Gunicorn believes | Gunicorn |
| `ACCOUNT_LOCKOUT_GLOBAL_FACTOR` | 10; multiple of the lockout threshold across all addresses | security |
| `PANIC_SENTINEL_ENABLED` | true; news risk gate for new paper entries | panic_sentinel |
| `PANIC_SENTINEL_INTERVAL_SEC` | 180, at least 60 | panic_sentinel |
| `PANIC_SENTINEL_RSS_URLS`, `PANIC_SENTINEL_QUERY` | Built-in feeds and search words | panic_sentinel |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | Empty; runs the AI Trading Desk on Gemini, which has a free tier | ta_llm |
| `AGENTS_PROVIDER` | Empty picks the provider whose key is set; `anthropic` or `gemini` forces one | ta_llm |
| `AGENTS_GEMINI_PRICE_IN`, `AGENTS_GEMINI_PRICE_OUT` | 0; prices per million tokens for the budget check on a paid Gemini plan | ta_llm |
| `ANTHROPIC_API_KEY` | Empty; enables the AI Trading Desk (`/agents`) | ta_llm |
| `AGENTS_MODEL` | `claude-opus-5-5`; the Claude model every desk agent uses | ta_llm |
| `AGENTS_ANTHROPIC_BASE_URL` | `https://api.anthropic.com`; an ambient `ANTHROPIC_BASE_URL` is deliberately ignored | ta_llm |
| `AGENTS_DAILY_BUDGET_USD` | 15; runs are refused once today's spend plus one run's estimate would exceed it | agents_routes |
| `AGENTS_DAILY_RUNS_PER_USER` | 10 | agents_routes |
| `AGENTS_MAX_CONCURRENT` | 2 runs at once | agents_routes |
| `AGENTS_EST_RUN_COST_USD` | 1.5; estimate used for the budget check until the desk has its own average | agents_routes |
| `AGENTS_CAPITAL` | `SJ_SWING_CAPITAL`; default capital the desk sizes tickets against | ta_desk |
| `AGENTS_RISK_PER_IDEA_PCT` | 0.01; capital at risk per idea at full conviction | ta_desk |
| `AGENTS_MAX_POSITION_PCT` | 0.20; largest single position the desk will ticket | ta_desk |

Keep production secrets outside source control. Use a dedicated broker encryption
key to separate token decryption from session-key rotation. There is no automated
key-version migration; reconnect or implement migration when rotating it.

## Settings That Are Not Environment Variables

`.env.example` lists only variables the code reads (`TZ` is read by the operating
system). Capital, timeframe and polling interval come from `config.py` or from the
`run_paper.py` flags `--capital`, `--tf` and `--poll`; saved paper state can then
restore capital and positions. The market-data cache lifetime is a code constant.

## Python Configuration Snapshot

The following 129 assignments were extracted from [config.py](../config.py)
without importing it. Secret-related values are intentionally redacted. This is a
reference snapshot, not a recommendation to use aggressive risk defaults. Fractions
such as `0.04` represent 4% where names end in `PCT`; inspect the consumer for
other fields and units. Not every declared constant is enforced by every execution path.

| Constant | Source Default / Expression |
| --- | --- |
| [`INITIAL_CAPITAL`](../config.py#L15) | `1000` |
| [`COMPOUNDING`](../config.py#L16) | `True` |
| [`RISK_PER_TRADE_PCT`](../config.py#L17) | `0.04` |
| [`MAX_POSITION_PCT`](../config.py#L18) | `0.6` |
| [`MAX_OPEN_TRADES`](../config.py#L19) | `3` |
| [`MAX_DAILY_LOSS_PCT`](../config.py#L20) | `0.06` |
| [`PROFIT_COMPOUND_STEP`](../config.py#L21) | `0.06` |
| [`COMPOUND_MULTIPLIER`](../config.py#L22) | `1.35` |
| [`ORB_PERIOD_MINUTES`](../config.py#L30) | `15` |
| [`ORB_BUFFER_PCT`](../config.py#L31) | `0.001` |
| [`ORB_VOLUME_MULTIPLIER`](../config.py#L32) | `1.2` |
| [`ORB_STOP_LOSS_PCT`](../config.py#L33) | `0.012` |
| [`ORB_TARGET_1_PCT`](../config.py#L34) | `0.018` |
| [`ORB_TARGET_2_PCT`](../config.py#L35) | `0.04` |
| [`ORB_MAX_ENTRY_TIME_MINUTES`](../config.py#L36) | `120` |
| [`SUPERTREND_PERIOD`](../config.py#L43) | `10` |
| [`SUPERTREND_MULTIPLIER`](../config.py#L44) | `3.0` |
| [`VWAP_DEVIATION_PCT`](../config.py#L45) | `0.003` |
| [`RSI_PERIOD`](../config.py#L46) | `14` |
| [`RSI_BUY_MIN`](../config.py#L47) | `45` |
| [`RSI_BUY_MAX`](../config.py#L48) | `70` |
| [`RSI_SELL_MIN`](../config.py#L49) | `30` |
| [`RSI_SELL_MAX`](../config.py#L50) | `55` |
| [`VST_STOP_LOSS_PCT`](../config.py#L51) | `0.018` |
| [`VST_TARGET_1_PCT`](../config.py#L52) | `0.022` |
| [`VST_TARGET_2_PCT`](../config.py#L53) | `0.05` |
| [`RSI_DIV_LOOKBACK`](../config.py#L59) | `20` |
| [`RSI_DIV_OVERSOLD`](../config.py#L60) | `30` |
| [`RSI_DIV_OVERBOUGHT`](../config.py#L61) | `70` |
| [`MOMENTUM_EMA_FAST`](../config.py#L62) | `5` |
| [`MOMENTUM_EMA_SLOW`](../config.py#L63) | `13` |
| [`MOM_STOP_LOSS_PCT`](../config.py#L64) | `0.02` |
| [`MOM_TARGET_PCT`](../config.py#L65) | `0.045` |
| [`BB_PERIOD`](../config.py#L71) | `20` |
| [`BB_STD_DEV`](../config.py#L72) | `2.0` |
| [`BB_SQUEEZE_THRESHOLD`](../config.py#L73) | `0.03` |
| [`BB_SQUEEZE_LOOKBACK`](../config.py#L74) | `10` |
| [`BB_STOP_LOSS_PCT`](../config.py#L75) | `0.015` |
| [`BB_TARGET_1_PCT`](../config.py#L76) | `0.02` |
| [`BB_TARGET_2_PCT`](../config.py#L77) | `0.045` |
| [`MACD_FAST`](../config.py#L83) | `12` |
| [`MACD_SLOW`](../config.py#L84) | `26` |
| [`MACD_SIGNAL`](../config.py#L85) | `9` |
| [`MACD_MIN_RVOL`](../config.py#L86) | `1.3` |
| [`MACD_STOP_LOSS_PCT`](../config.py#L87) | `0.015` |
| [`MACD_TARGET_1_PCT`](../config.py#L88) | `0.02` |
| [`MACD_TARGET_2_PCT`](../config.py#L89) | `0.045` |
| [`MR_STOCH_K`](../config.py#L95) | `14` |
| [`MR_STOCH_D`](../config.py#L96) | `3` |
| [`MR_OVERSOLD`](../config.py#L97) | `8` |
| [`MR_OVERBOUGHT`](../config.py#L98) | `92` |
| [`MR_BB_PERCENT_B_LOW`](../config.py#L99) | `-0.05` |
| [`MR_BB_PERCENT_B_HIGH`](../config.py#L100) | `1.05` |
| [`MR_STOP_LOSS_PCT`](../config.py#L101) | `0.012` |
| [`MR_TARGET_1_PCT`](../config.py#L102) | `0.018` |
| [`MR_TARGET_2_PCT`](../config.py#L103) | `0.04` |
| [`SCALP_EMA_FAST`](../config.py#L109) | `3` |
| [`SCALP_EMA_SLOW`](../config.py#L110) | `8` |
| [`SCALP_ATR_MULTIPLIER`](../config.py#L111) | `0.8` |
| [`SCALP_MIN_ADX`](../config.py#L112) | `28` |
| [`SCALP_STOP_LOSS_PCT`](../config.py#L113) | `0.008` |
| [`SCALP_TARGET_1_PCT`](../config.py#L114) | `0.01` |
| [`SCALP_TARGET_2_PCT`](../config.py#L115) | `0.022` |
| [`MBREAK_ADX_MIN`](../config.py#L121) | `28` |
| [`MBREAK_RVOL_MIN`](../config.py#L122) | `1.6` |
| [`MBREAK_LOOKBACK`](../config.py#L123) | `20` |
| [`MBREAK_STOP_LOSS_PCT`](../config.py#L124) | `0.02` |
| [`MBREAK_TARGET_1_PCT`](../config.py#L125) | `0.03` |
| [`MBREAK_TARGET_2_PCT`](../config.py#L126) | `0.06` |
| [`SJ_MODE`](../config.py#L136) | `'auto'` |
| [`SJ_ADX_TREND_THRESHOLD`](../config.py#L139) | `20` |
| [`SJ_EMA_ALIGNMENT_MIN`](../config.py#L140) | `0.5` |
| [`SJ_PULLBACK_EMA`](../config.py#L143) | `21` |
| [`SJ_PULLBACK_TOLERANCE`](../config.py#L144) | `0.004` |
| [`SJ_PULLBACK_RSI_MIN`](../config.py#L145) | `35` |
| [`SJ_PULLBACK_RSI_MAX`](../config.py#L146) | `65` |
| [`SJ_PULLBACK_RVOL_MIN`](../config.py#L147) | `0.8` |
| [`SJ_BREAK_LOOKBACK`](../config.py#L150) | `15` |
| [`SJ_BREAK_RVOL_MIN`](../config.py#L151) | `1.4` |
| [`SJ_BREAK_ADX_MIN`](../config.py#L152) | `22` |
| [`SJ_BREAK_STRUCTURE_MIN`](../config.py#L153) | `0.5` |
| [`SJ_REV_RSI_OVERSOLD`](../config.py#L156) | `22` |
| [`SJ_REV_RSI_OVERBOUGHT`](../config.py#L157) | `78` |
| [`SJ_REV_STOCH_EXTREME`](../config.py#L158) | `10` |
| [`SJ_REV_BB_BREACH`](../config.py#L159) | `0.15` |
| [`SJ_REV_CANDLE_MIN`](../config.py#L160) | `0.3` |
| [`SJ_RISK_PER_TRADE`](../config.py#L163) | `0.02` |
| [`SJ_MAX_POSITION_PCT`](../config.py#L164) | `0.4` |
| [`SJ_MAX_OPEN_TRADES`](../config.py#L165) | `2` |
| [`SJ_MAX_DAILY_LOSS`](../config.py#L166) | `0.04` |
| [`SJ_MAX_DAILY_TRADES`](../config.py#L167) | `4` |
| [`SJ_MIN_RR_RATIO`](../config.py#L168) | `2.5` |
| [`SJ_SL_ATR_MULTIPLIER`](../config.py#L171) | `1.5` |
| [`SJ_SL_MAX_PCT`](../config.py#L172) | `0.025` |
| [`SJ_SL_MIN_PCT`](../config.py#L173) | `0.006` |
| [`SJ_T1_ATR_MULTIPLIER`](../config.py#L176) | `2.5` |
| [`SJ_T2_ATR_MULTIPLIER`](../config.py#L177) | `5.0` |
| [`SJ_MIN_CONFIDENCE`](../config.py#L180) | `0.65` |
| [`SJ_SKIP_FIRST_CANDLES`](../config.py#L183) | `3` |
| [`SJ_SKIP_LAST_CANDLES`](../config.py#L184) | `6` |
| [`SJ_COMPOUND_MULTIPLIER`](../config.py#L187) | `1.25` |
| [`SJ_COMPOUND_MAX_LEVEL`](../config.py#L188) | `5` |
| [`SJ_SWING_DIP_LOOKBACK`](../config.py#L198) | `5` |
| [`SJ_SWING_DIP_THRESHOLD`](../config.py#L199) | `-0.08` |
| [`SJ_SWING_TREND_SMA`](../config.py#L201) | `200` |
| [`SJ_SWING_MARKET_SMA`](../config.py#L202) | `200` |
| [`SJ_SWING_EXIT_SMA`](../config.py#L203) | `5` |
| [`SJ_SWING_MAX_HOLD_DAYS`](../config.py#L204) | `10` |
| [`SJ_SWING_STOP_ATR`](../config.py#L205) | `3.0` |
| [`SJ_SWING_SLOTS`](../config.py#L206) | `15` |
| [`SJ_SWING_ENTRY`](../config.py#L207) | `'open'` |
| [`SJ_SWING_CONFIRM_UPPER_HALF`](../config.py#L208) | `False` |
| [`SJ_SWING_RANK_BY`](../config.py#L209) | `'fall'`: the biggest percentage drops are bought first when slots run out; `'atr'` ranks by drops in ATR units |
| [`SJ_SWING_MIN_BREADTH`](../config.py#L211) | `1` |
| [`SJ_SWING_PANIC_BREADTH`](../config.py#L214) | `8` (0 turns sell-off sizing off) |
| [`SJ_SWING_PANIC_SLOTS`](../config.py#L215) | `6` |
| [`SJ_SWING_CAPITAL`](../config.py#L216) | `100000.0` |
| [`SJ_SWING_PAPER_ENABLED`](../config.py#L217) | `True` |
| [`SJ_SWING_EVENING_BRIEF`](../config.py#L218) | `True`: tomorrow's SJ orders to the bell and Telegram after each close |
| [`SJ_SWING_CASH_YIELD`](../config.py#L219) | `0.06` |
| [`SJ_SWING_HISTORY_YEARS`](../config.py#L220) | `10` |
| [`SJ_SWING_LARGE_CAPS`](../config.py#L221) | 50 NIFTY 50 symbols |
| [`SJ_SWING_MIDCAPS`](../config.py#L230) | 69 liquid midcap symbols |
| [`SJ_SWING_UNIVERSE`](../config.py#L241) | `SJ_SWING_LARGE_CAPS + SJ_SWING_MIDCAPS` |
| [`SECTORS`](../config.py#L245) | Sector of every stock in the universe (Internals, Heatmap) |
| [`DELIVERY_BROKERAGE_PER_ORDER`](../config.py#L269) | `0.0` |
| [`DELIVERY_STT_PCT`](../config.py#L270) | `0.001` |
| [`DELIVERY_STAMP_BUY_PCT`](../config.py#L271) | `0.00015` |
| [`DP_CHARGE_PER_SELL`](../config.py#L272) | `15.93` |
| [`TAX_TREATMENT`](../config.py#L275) | `capital_gains` (env `TAX_TREATMENT`) |
| [`TAX_SURCHARGE_PCT`](../config.py#L276) | `0.0` (env) |
| [`TAX_BUSINESS_RATE`](../config.py#L277) | `0.30` (env) |
| [`TRAILING_STOP_ACTIVATE_PCT`](../config.py#L282) | `0.015` |
| [`TRAILING_STOP_DISTANCE_PCT`](../config.py#L283) | `0.008` |
| [`PARTIAL_BOOK_AT_TARGET_1`](../config.py#L284) | `0.5` |
| [`EOD_EXIT_MINUTES_BEFORE_CLOSE`](../config.py#L285) | `15` |
| [`MAX_EFFECTIVE_RISK_PCT`](../config.py#L286) | `0.06` |
| [`APPLY_TRANSACTION_COSTS`](../config.py#L293) | `True` |
| [`BROKERAGE_PER_ORDER`](../config.py#L294) | `20.0` |
| [`BROKERAGE_PCT`](../config.py#L295) | `0.0003` |
| [`STT_SELL_PCT`](../config.py#L296) | `0.00025` |
| [`EXCHANGE_TXN_PCT`](../config.py#L297) | `2.97e-05` |
| [`SEBI_FEE_PCT`](../config.py#L298) | `1e-06` |
| [`STAMP_DUTY_BUY_PCT`](../config.py#L299) | `3e-05` |
| [`GST_PCT`](../config.py#L300) | `0.18` |
| [`SLIPPAGE_PCT`](../config.py#L301) | `0.0005` |
| [`TRIBUNAL_ENABLED`](../config.py#L306) | `True` |
| [`TRIBUNAL_MIN_NET_RR`](../config.py#L307) | `1.2` |
| [`TRIBUNAL_MIN_STOP_ATR`](../config.py#L308) | `0.5` |
| [`TRIBUNAL_MAX_CORRELATION`](../config.py#L309) | `0.8` |
| [`TRIBUNAL_MAX_VOLUME_SHARE`](../config.py#L310) | `0.01` |
| [`NSE_EXTRA_HOLIDAYS`](../config.py#L335) | Dates from the environment variable of that name |
| [`NSE_HOLIDAYS`](../config.py#L336) | [market_calendar.py](../market_calendar.py)'s list plus `NSE_EXTRA_HOLIDAYS` |
| [`PAPER_TRADING_CAPITAL`](../config.py#L315) | `100000` |
| [`PAPER_STATE_FILE`](../config.py#L316) | `data_path('paper_state.json')` |
| [`PAPER_TIMEFRAME`](../config.py#L317) | `'15m'` |
| [`PAPER_POLL_INTERVAL`](../config.py#L318) | `60` |
| [`PAPER_LOG_FILE`](../config.py#L319) | `data_path('paper_trades.log')` |
| [`WEBHOOK_PORT`](../config.py#L324) | `5000` |
| [`TRADING_MODE`](../config.py#L338) | `'paper'`; `TRADING_MODE=paper` in the environment forces paper |
| [`DHAN_CLIENT_ID`](../config.py#L348) | `[redacted; configure securely]` |
| [`DHAN_ACCESS_TOKEN`](../config.py#L349) | `[redacted; configure securely]` |
| [`MARKET_GROUPS`](../config.py#L363) | `{'nse_stocks': {'type': 'NSE', 'symbols': ['RELIANCE', 'SBIN', 'TCS', 'HDFCBANK', 'INFY', 'ITC', 'BAJFINANCE']}, 'us_stocks': {'type': 'US', 'symbols': ['AAPL', 'MSFT', 'TSLA', 'NVDA', 'GOOGL', 'AMZN', 'META']}, 'us_etfs': {'type': 'US', 'symbols': ['SPY', 'QQQ', 'GLD', 'IWM', 'TLT', 'ARKK']}, 'crypto': {'type': 'CRYPTO', 'symbols': ['BTC-USD', 'ETH-USD', 'BNB-USD', 'SOL-USD', 'XRP-USD', 'ADA-USD']}, 'indices': {'type': 'INDEX', 'symbols': ['^NSEI', '^GSPC', '^DJI', '^IXIC']}}` |
| [`ACTIVE_MARKETS`](../config.py#L387) | `['nse_stocks', 'crypto']` |
| [`SYMBOLS`](../config.py#L390) | `[sym for group in ACTIVE_MARKETS for sym in MARKET_GROUPS[group]['symbols']]` |

## Change Checklist

- Confirm whether the value is read at import, construction, request, or each engine cycle.
- Keep trading changes in an isolated paper installation while validating behavior.
- Back up current state before altering capital or state-file paths.
- Restart dependent processes when changing import-time settings.
- Confirm all workers share secrets but do not start duplicate engines.
- Update this reference and add boundary tests for newly configurable values.
