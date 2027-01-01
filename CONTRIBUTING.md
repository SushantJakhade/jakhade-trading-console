# Contributing

Useful contributions: bugs in the numbers, new honesty checks, data sources with
clear terms, cost models for other brokers and markets, and strategies, including
ones that fail.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make install
export JTC_DATA_DIR=$(mktemp -d)   # keeps tests away from your own data
make lint test-all
```

- Fixing a bug? Add a test that fails without the fix.
- Adding a strategy or changing a rule? Show results after costs, on data you did
  not tune on, and say how many variants you tried. A strategy that loses is worth
  recording; one with no evidence will not be merged.
- No look-ahead: signals use closed bars and fill on the next one.
- Paper trading stays the default. Changes that make live orders easier to send by
  accident will not be merged.

By contributing you agree that your work is licensed under AGPL-3.0.
