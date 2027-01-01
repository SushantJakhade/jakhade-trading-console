"""CLI for incremental historical-market-data backfills."""

import argparse
import json

from market_history_service import backfill_market_groups, backfill_symbol


def main():
    parser = argparse.ArgumentParser(description="Incremental historical data backfill")
    parser.add_argument("--symbols", nargs="+", help="Specific symbols to backfill")
    parser.add_argument("--groups", nargs="+", help="Configured market groups to backfill")
    parser.add_argument("--intervals", nargs="+", default=["1d"], help="Intervals like 1d 1h 15m")
    parser.add_argument("--limit", type=int, default=None, help="Max symbols per group")
    parser.add_argument("--source", default="yfinance", help="Source label")
    args = parser.parse_args()

    if args.symbols:
        results = [
            backfill_symbol(symbol, intervals=args.intervals, source=args.source)
            for symbol in args.symbols
        ]
        payload = {
            "symbols_processed": len(results),
            "successful": sum(r["successful"] for r in results),
            "failed": sum(r["failed"] for r in results),
            "results": results,
        }
    else:
        payload = backfill_market_groups(
            group_names=args.groups,
            intervals=args.intervals,
            max_symbols_per_group=args.limit,
            source=args.source,
        )

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
