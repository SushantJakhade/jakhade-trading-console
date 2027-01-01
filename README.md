# Jakhade Trading Console

**A self-hosted paper-trading console that tells you when your backtest is lying.**

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![Paper trading](https://img.shields.io/badge/mode-paper_trading-orange.svg)

![Tour of the console](docs/images/demo.gif)

I built an intraday trading algorithm, then tested it properly. On real 15-minute data,
after costs, it lost money: 347 trades, losing about a quarter of the amount risked on
each. This console is built around the checks that show you that before the market does.

## Quick start

You need [Docker](https://docs.docker.com/get-docker/). No broker account or API key.

```bash
git clone https://github.com/SushantJakhade/jakhade-trading-console.git
cd jakhade-trading-console
./quickstart.sh
```

Open <http://localhost:5050> and sign in as `admin` with the password the script wrote
to `.env`. The first visit to **SJ Algo** downloads about nine years of daily prices, so
give it a minute. To run without Docker, see the
[manual](docs/SOFTWARE_MANUAL.md#from-source).

## What makes it different

### Honesty score: how much of a backtest should you believe?

It grades the evidence behind a backtest, not its return. It checks for luck from trying
many settings (deflated Sharpe ratio), out-of-sample results, higher costs, random
entries and survivorship bias. It also counts every variant you run, so trying 50
settings and keeping the best one works against you.

![Honesty score](docs/images/honesty-score.png)

### Ghost ledger: what did your rules cost you?

Every filter blocks trades. The ghost ledger follows the blocked ones to their exit and
shows whether each rule saved money. Here the market filter earned its keep, while running
out of cash or slots blocked 294 trades that would have made ₹43,619 at ₹6,667 a trade.

![Ghost ledger](docs/images/ghost-ledger.png)

### Parameter lab: a plateau or a lucky spike?

Each cell is a full backtest with two rules changed. It also shows what would have
happened if you had picked the best cell from the first half and traded the second.

![Parameter lab](docs/images/parameter-lab.png)

### Also inside

- **Research passports:** each strategy result is fingerprinted by data, rules, charges
  and code, so you can rerun it and see what changed.
- **Real Indian costs:** STT, stamp duty, exchange fees, GST, depository charges and
  after-tax returns.
- **Paper engine:** nine strategies, position sizing, risk limits and an evening brief.
- **Charts and research:** 1-minute to monthly charts with drawings and alerts, company
  tear sheets, market breadth and a sector heatmap for NSE, US stocks and crypto.
- **AI Trading Desk (optional):** Claude agents debate a stock and file a paper ticket.
  It needs your own Anthropic API key, and runs cost money.

## How good is the included strategy?

SJ v2 buys sharp five-day dips in strong NSE stocks. Its backtest covers 119 stocks from
October 2017 to December 2026, on ₹1 lakh after delivery charges:

| | SJ v2 | NIFTY 50 |
| --- | ---: | ---: |
| Return per year | 8.35% | **10.25%** |
| Worst drawdown | **−7.0%** | −38.4% |
| Sharpe ratio | **1.04** | 0.67 |
| Time in the market | 10% | 100% |

**It returned less than simply holding the index**, with much smaller drawdowns. Before
you trust even that:

- It gets a B (84/100), capped because it **fails the multiple-testing check**. About 726 configurations were
  tried, and luck alone could produce a similar Sharpe ratio.
- The stock list is today's index members, so companies that collapsed are missing. That
  flatters any strategy that buys dips.
- From 27 October to 24 December 2026, after the rules were fixed, it made two trades and
  lost 0.85% while NIFTY rose 11.1%.
- It has no live track record.

Reproduce it with `python sj_research.py --grid`. Prices come fresh from Yahoo Finance,
so your numbers may differ slightly.

## Limits

- **For one person or a small trusted team.** All accounts share one paper portfolio and
  there is no MFA. Don't put it on the open internet.
- **Paper trading only by default.** There is experimental code for the Dhan broker, but
  its order handling is incomplete. Don't use it with real money.
- **Prices are delayed** and come from Yahoo Finance through the unofficial `yfinance`
  library. Check Yahoo's terms for your use.

## Documentation

[Manual](docs/SOFTWARE_MANUAL.md) ·
[API](docs/API_REFERENCE.md) ·
[Configuration](docs/CONFIGURATION_REFERENCE.md) ·
[Deployment](DEPLOY.md) ·
[Contributing](CONTRIBUTING.md) ·
[Security](SECURITY.md)

Built with Python, Flask, pandas and SQLite, with no frontend build step. More than 1,100
automated tests run with `make install test-all`.

## Disclaimer

This is research and education software, not investment advice or a recommendation to buy
or sell any security. Backtests and paper trades are hypothetical and do not predict future results. You are
responsible for your own decisions.

## License

[AGPL-3.0](LICENSE). You can use, change and share it. If you run a modified version for
other people over a network, you must offer them its source. Third-party credits are in
[NOTICE](NOTICE).
