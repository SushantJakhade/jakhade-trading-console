"""Historical market-data service backed by SQLite batches + OHLCV rows."""

import hashlib
from datetime import datetime

import config as cfg
from database import (
    get_latest_market_data_batch,
    get_latest_market_timestamp,
    get_market_ohlcv,
    save_market_data_batch,
    save_market_ohlcv,
)

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False


DEFAULT_PERIOD_BY_INTERVAL = {
    "1d": "6mo",
    "1h": "30d",
    "30m": "30d",
    "15m": "5d",
    "5m": "5d",
}

INCREMENTAL_PERIOD_BY_INTERVAL = {
    "1d": "1mo",
    "1h": "7d",
    "30m": "7d",
    "15m": "5d",
    "5m": "5d",
}


def get_market_type(symbol: str) -> str:
    """Determine market type for a symbol using config groups + heuristics."""
    for group in cfg.MARKET_GROUPS.values():
        if symbol in group["symbols"]:
            return group["type"]
    if symbol.startswith("^"):
        return "INDEX"
    if "-USD" in symbol:
        return "CRYPTO"
    return "NSE"


def yf_ticker(symbol: str, market_type: str = "NSE") -> str:
    """Convert internal symbol to Yahoo Finance symbol."""
    if market_type == "NSE":
        return symbol + ".NS"
    if market_type == "BSE":
        return symbol + ".BO"
    return symbol


def _normalize_ts(ts) -> str:
    if hasattr(ts, "to_pydatetime"):
        ts = ts.to_pydatetime()
    if isinstance(ts, datetime):
        return ts.isoformat()
    return str(ts)


def _normalize_history_frame(hist) -> list[dict]:
    rows = []
    for ts, row in hist.iterrows():
        rows.append({
            "ts": _normalize_ts(ts),
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"]),
            "volume": float(row.get("Volume", 0) or 0),
        })
    return rows


def _rows_checksum(rows: list[dict]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            f"{row['ts']}|{row['open']}|{row['high']}|{row['low']}|{row['close']}|{row['volume']}".encode("utf-8")
        )
    return digest.hexdigest()


def _default_history_provider(symbol: str, period: str, interval: str):
    if not HAS_YFINANCE:
        raise RuntimeError("yfinance not installed")
    from market_data import clean_history
    mt = get_market_type(symbol)
    return clean_history(yf.Ticker(yf_ticker(symbol, mt)).history(period=period, interval=interval))


def choose_backfill_period(symbol: str, interval: str, source: str = "yfinance") -> str:
    """Choose full or incremental fetch window based on existing stored bars."""
    latest_ts = get_latest_market_timestamp(symbol, interval, source)
    if latest_ts:
        return INCREMENTAL_PERIOD_BY_INTERVAL.get(interval, "1mo")
    return DEFAULT_PERIOD_BY_INTERVAL.get(interval, "6mo")


def ingest_historical_data(symbol: str, period: str = "6mo", interval: str = "1d",
                           source: str = "yfinance", history_provider=None) -> dict:
    """Fetch historical bars, persist batch + OHLCV rows, return ingest metadata."""
    provider = history_provider or _default_history_provider
    market_type = get_market_type(symbol)

    try:
        hist = provider(symbol, period, interval)
        if hist is None or getattr(hist, "empty", False):
            return {"error": f"No data for {symbol}", "symbol": symbol}

        rows = _normalize_history_frame(hist)
        batch_id = save_market_data_batch(
            symbol=symbol,
            market_type=market_type,
            timeframe=interval,
            period_label=period,
            source=source,
            row_count=len(rows),
            first_ts=rows[0]["ts"] if rows else None,
            last_ts=rows[-1]["ts"] if rows else None,
            checksum=_rows_checksum(rows),
        )
        save_market_ohlcv(
            symbol=symbol,
            market_type=market_type,
            timeframe=interval,
            rows=rows,
            source=source,
            adjusted=True,
            batch_id=batch_id,
        )
        return {
            "symbol": symbol,
            "market": market_type,
            "period": period,
            "interval": interval,
            "count": len(rows),
            "batch_id": batch_id,
            "source": source,
            "first_ts": rows[0]["ts"] if rows else None,
            "last_ts": rows[-1]["ts"] if rows else None,
            "stored": True,
        }
    except Exception as e:
        save_market_data_batch(
            symbol=symbol,
            market_type=market_type,
            timeframe=interval,
            period_label=period,
            source=source,
            row_count=0,
            status="failed",
            error=str(e),
        )
        return {"error": str(e), "symbol": symbol, "period": period, "interval": interval}


def get_historical_data_payload(symbol: str, period: str = "6mo", interval: str = "1d",
                                source: str = "yfinance", refresh: bool = False,
                                history_provider=None) -> dict:
    """Return historical bars from DB; optionally fetch/store if batch missing."""
    batch = None if refresh else get_latest_market_data_batch(symbol, interval, source, period)
    if batch:
        rows = get_market_ohlcv(symbol, interval, source=source, batch_id=batch["id"])
        if rows:
            return {
                "symbol": symbol,
                "market": batch["market_type"],
                "period": period,
                "interval": interval,
                "count": len(rows),
                "timestamps": [r["ts"] for r in rows],
                "opens": [round(float(r["open"]), 2) for r in rows],
                "highs": [round(float(r["high"]), 2) for r in rows],
                "lows": [round(float(r["low"]), 2) for r in rows],
                "closes": [round(float(r["close"]), 2) for r in rows],
                "volumes": [int(r["volume"]) for r in rows],
                "source": source,
                "batch_id": batch["id"],
                "stored": True,
            }

    ingested = ingest_historical_data(
        symbol=symbol,
        period=period,
        interval=interval,
        source=source,
        history_provider=history_provider,
    )
    if ingested.get("error"):
        return ingested

    batch = get_latest_market_data_batch(symbol, interval, source, period)
    rows = get_market_ohlcv(symbol, interval, source=source, batch_id=batch["id"]) if batch else []
    return {
        "symbol": symbol,
        "market": ingested["market"],
        "period": period,
        "interval": interval,
        "count": len(rows),
        "timestamps": [r["ts"] for r in rows],
        "opens": [round(float(r["open"]), 2) for r in rows],
        "highs": [round(float(r["high"]), 2) for r in rows],
        "lows": [round(float(r["low"]), 2) for r in rows],
        "closes": [round(float(r["close"]), 2) for r in rows],
        "volumes": [int(r["volume"]) for r in rows],
        "source": source,
        "batch_id": batch["id"] if batch else None,
        "stored": True,
    }


def backfill_symbol(symbol: str, intervals: list[str] | None = None,
                    source: str = "yfinance", history_provider=None) -> dict:
    """Incrementally backfill one symbol across one or more intervals."""
    intervals = intervals or ["1d"]
    results = []
    for interval in intervals:
        period = choose_backfill_period(symbol, interval, source)
        results.append(
            ingest_historical_data(
                symbol=symbol,
                period=period,
                interval=interval,
                source=source,
                history_provider=history_provider,
            )
        )
    ok = sum(1 for r in results if not r.get("error"))
    return {
        "symbol": symbol,
        "intervals": intervals,
        "successful": ok,
        "failed": len(results) - ok,
        "results": results,
    }


def backfill_market_groups(group_names: list[str] | None = None,
                           intervals: list[str] | None = None,
                           max_symbols_per_group: int | None = None,
                           source: str = "yfinance",
                           history_provider=None) -> dict:
    """Incrementally backfill configured market groups."""
    group_names = group_names or list(cfg.MARKET_GROUPS.keys())
    intervals = intervals or ["1d"]
    out = []
    for group_name in group_names:
        group = cfg.MARKET_GROUPS.get(group_name)
        if not group:
            continue
        symbols = list(group.get("symbols", []))
        if max_symbols_per_group is not None:
            symbols = symbols[:max_symbols_per_group]
        for symbol in symbols:
            out.append(backfill_symbol(symbol, intervals, source=source, history_provider=history_provider))
    total_ok = sum(item["successful"] for item in out)
    total_failed = sum(item["failed"] for item in out)
    return {
        "groups": group_names,
        "intervals": intervals,
        "symbols_processed": len(out),
        "successful": total_ok,
        "failed": total_failed,
        "results": out,
    }
