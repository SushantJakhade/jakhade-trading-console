"""
Real Market Data Module
========================
Fetches live and historical market data via yfinance for:
- Market overview (indices, top movers, sector performance)
- Real-time quotes for watchlist symbols
- Historical data for backtesting with real prices
- Market breadth and sentiment indicators
"""

import functools

import numpy as np
from datetime import datetime
from typing import Optional
import hashlib
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

import config as cfg
from indicators import round_price

# Cache to avoid hammering yfinance
_cache = {}
_cache_ttl = 60  # seconds


def _cached(key: str, ttl: int = _cache_ttl):
    """Check if we have a fresh cached result."""
    if key in _cache:
        data, ts = _cache[key]
        if time.time() - ts < ttl:
            return data
    return None


def _set_cache(key: str, data):
    _cache[key] = (data, time.time())
    if len(_cache) > _CACHE_MAX_ENTRIES:
        # Per-symbol keys would otherwise grow with every symbol ever looked up.
        for stale in sorted(_cache, key=lambda k: _cache[k][1])[:len(_cache) - _CACHE_MAX_ENTRIES]:
            _cache.pop(stale, None)


_CACHE_MAX_ENTRIES = 2000
_refresh_lock = threading.Lock()
_refreshing = {}  # cache key -> Event set when the fetch in progress finishes


def _serve_stale_while_refreshing(key: str, ttl: int, fetch, keep_stale_for: int = None):
    """Cached value for `key`, refreshed by at most one thread at a time.

    A fresh entry is returned as is. A stale one is returned at once while a
    background thread refetches it, so a page poll never waits on Yahoo. With
    nothing usable cached, the caller fetches (or waits for the thread already
    fetching). An empty result never replaces good data, and is cached only
    when there is nothing better, so an outage is not retried on every request.
    """
    keep_stale_for = keep_stale_for if keep_stale_for is not None else max(10 * ttl, 600)
    entry = _cache.get(key)
    age = time.time() - entry[1] if entry else None
    if entry and age < ttl:
        return entry[0]
    usable = bool(entry) and bool(entry[0]) and age < keep_stale_for

    def refresh():
        try:
            result = fetch()
            if result or not usable:
                _set_cache(key, result)
            return result
        finally:
            with _refresh_lock:
                _refreshing.pop(key).set()

    with _refresh_lock:
        running = _refreshing.get(key)
        if running is None:
            _refreshing[key] = threading.Event()
    if running is not None:
        if usable:
            return entry[0]
        running.wait(30)
        entry = _cache.get(key)
        return entry[0] if entry else fetch()
    if usable:
        threading.Thread(target=refresh, daemon=True, name=f"refresh-{key}"[:40]).start()
        return entry[0]
    return refresh()


def _fetch_many(fn, items, workers: int = 8) -> list:
    """Run `fn` over `items` on a small thread pool, keeping the input order."""
    items = list(items)
    if len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items)), thread_name_prefix="yahoo") as pool:
        return list(pool.map(fn, items))


def clean_history(hist):
    """Drop bars that Yahoo returns without prices.

    Yahoo appends a placeholder row with NaN prices for a session that has not
    opened yet (NSE from midnight to 09:15 IST) and sometimes for missing
    intraday bars. One NaN close poisons every indicator, makes Flask emit
    NaN (which browsers refuse to parse) and crashes int() conversions.
    Bars priced at zero or below are bad ticks too: a zero close would stop
    out a long at Rs 0 and book a total loss.
    """
    if hist is None or getattr(hist, "empty", True):
        return hist
    price_cols = [c for c in ("Open", "High", "Low", "Close") if c in hist.columns]
    if price_cols:
        hist = hist.dropna(subset=price_cols)
        hist = hist[(hist[price_cols] > 0).all(axis=1)]
    if "Volume" in hist.columns:
        hist = hist.assign(Volume=hist["Volume"].fillna(0))
    return hist


def previous_close(ticker, hist) -> Optional[float]:
    """Prior session close: from daily history, else Yahoo's quote fields.

    Some NSE sectoral indices (^CNXAUTO, ^CNXMETAL, ...) only ever return the
    latest daily bar, which made their day change read as a flat 0.00%.
    """
    if hist is not None and len(hist) > 1:
        return float(hist["Close"].iloc[-2])
    try:
        prev = float(ticker.fast_info.previous_close)
    except Exception:
        return None
    return prev if np.isfinite(prev) and prev > 0 else None


def _fine_price(price) -> float:
    """Six decimals for charts and quotes, more for a coin worth less than a cent."""
    price = float(price)
    return round(price, 6) if abs(price) >= 0.01 else round_price(price)


def _yf_ticker(symbol: str, market_type: str = "NSE") -> str:
    """Convert symbol to yfinance ticker format."""
    if market_type == "NSE":
        return symbol + ".NS"
    elif market_type == "BSE":
        return symbol + ".BO"
    return symbol  # US, CRYPTO, INDEX pass through


# ═══════════════════════════════════════════════════════════
# MARKET OVERVIEW — Key indices + real-time data
# ═══════════════════════════════════════════════════════════
_overview_lock = threading.Lock()
_overview_refreshing = False
_overview_last_attempt = float("-inf")


def get_market_overview() -> dict:
    """Serve the last snapshot immediately; refresh once per process in the background."""
    global _overview_refreshing, _overview_last_attempt
    with _overview_lock:
        cached, fetched = _cache.get("market_overview", ({"indices": [], "timestamp": None}, 0))
        now = time.time()
        if not _overview_refreshing and now - _overview_last_attempt >= 30:
            _overview_refreshing = True
            _overview_last_attempt = now
            threading.Thread(target=_refresh_market_overview, daemon=True,
                             name="market-overview").start()
        return {**cached, "refreshing": _overview_refreshing,
                "stale": now - fetched > 90, "source": "Yahoo Finance",
                "quote_type": "delayed / daily snapshot"}


def _refresh_market_overview():
    global _overview_refreshing
    try:
        result = _fetch_market_overview()
        if result.get("indices"):
            with _overview_lock:
                _set_cache("market_overview", result)
    finally:
        with _overview_lock:
            _overview_refreshing = False


def _fetch_market_overview() -> dict:

    if not HAS_YFINANCE:
        return {"error": "yfinance not installed"}

    indices = {
        "NIFTY 50": "^NSEI",
        "SENSEX": "^BSESN",
        "BANK NIFTY": "^NSEBANK",
        "S&P 500": "^GSPC",
        "NASDAQ": "^IXIC",
        "DOW": "^DJI",
        "BTC": "BTC-USD",
        "ETH": "ETH-USD",
        "SOL": "SOL-USD",
        "GOLD": "GC=F",
        "VIX": "^VIX",
        "USD/INR": "INR=X",
        "CRUDE OIL": "CL=F",
    }

    def fetch_index(item):
        name, ticker = item
        try:
            t = yf.Ticker(ticker)
            hist = clean_history(t.history(period="5d", interval="1d", timeout=8))
            if hist.empty or len(hist) < 1:
                return None

            close = float(hist["Close"].iloc[-1])
            prev = previous_close(t, hist) or close
            change = close - prev
            change_pct = (change / prev * 100) if prev > 0 else 0
            volume = int(hist["Volume"].iloc[-1]) if "Volume" in hist.columns else 0

            if not all(np.isfinite(value) for value in (close, prev, change_pct)) or close <= 0:
                return None
            return {
                "name": name,
                "ticker": ticker,
                "price": round_price(close),
                "change": round_price(change),
                "change_pct": round(change_pct, 2),
                "volume": volume,
                "prev_close": round_price(prev),
                "as_of": hist.index[-1].isoformat(),
            }
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=5, thread_name_prefix="index-quote") as pool:
        results = [row for row in pool.map(fetch_index, indices.items()) if row]
    return {"indices": results, "timestamp": datetime.now().astimezone().isoformat(),
            "partial": len(results) < len(indices)}


# ═══════════════════════════════════════════════════════════
# TOP MOVERS — Biggest gainers/losers from watchlist
# ═══════════════════════════════════════════════════════════
def get_top_movers(symbols: list = None) -> dict:
    """Get top gainers and losers from a symbol list."""
    if not HAS_YFINANCE:
        return {"error": "yfinance not installed"}

    if symbols is None:
        symbols = []
        for group in cfg.MARKET_GROUPS.values():
            symbols.extend(group["symbols"][:5])
    symbols = list(symbols)

    def mover(sym):
        try:
            ticker_sym, mt = resolve_ticker(sym)
            t = yf.Ticker(ticker_sym)
            hist = clean_history(t.history(period="5d", interval="1d"))
            if hist.empty or len(hist) < 1:
                return None
            close = float(hist["Close"].iloc[-1])
            prev = previous_close(t, hist) or close
            return {
                "symbol": sym,
                "price": round_price(close),
                "change_pct": round(((close - prev) / prev * 100) if prev > 0 else 0, 2),
                "volume": int(hist["Volume"].iloc[-1]) if "Volume" in hist.columns else 0,
                "market": mt,
            }
        except Exception:
            return None

    def fetch():
        movers = [row for row in _fetch_many(mover, symbols) if row]
        if not movers:
            return {}
        movers.sort(key=lambda x: x["change_pct"], reverse=True)
        return {
            "gainers": movers[:5],
            "losers": movers[-5:][::-1] if len(movers) >= 5 else [],
            "all": movers,
            "timestamp": datetime.now().isoformat(),
        }

    key = "top_movers_" + hashlib.sha256(",".join(symbols).encode()).hexdigest()[:12]
    return _serve_stale_while_refreshing(key, 60, fetch) or {
        "gainers": [], "losers": [], "all": [], "timestamp": datetime.now().isoformat()}


# ═══════════════════════════════════════════════════════════
# REAL QUOTE — Single symbol detailed quote
# ═══════════════════════════════════════════════════════════
def get_real_quote(symbol: str) -> dict:
    """Get detailed real-time quote for a single symbol."""
    cache_key = f"quote_{symbol}"
    cached = _cached(cache_key, 30)
    if cached:
        return cached

    if not HAS_YFINANCE:
        return {"error": "yfinance not installed"}

    yft, mt = resolve_ticker(symbol)

    try:
        ticker = yf.Ticker(yft)
        info = ticker.info or {}

        # Get intraday data
        hist = clean_history(ticker.history(period="5d", interval="1d"))
        if hist.empty:
            return {"error": f"No data for {symbol}"}

        close = float(hist["Close"].iloc[-1])
        prev = previous_close(ticker, hist) or close
        change = close - prev
        change_pct = (change / prev * 100) if prev > 0 else 0

        result = {
            "symbol": symbol,
            "ticker": yft,
            "market": mt,
            "price": round_price(close),
            "change": round_price(change),
            "change_pct": round(change_pct, 2),
            "prev_close": round_price(prev),
            "open": round_price(hist["Open"].iloc[-1]),
            "high": round_price(hist["High"].iloc[-1]),
            "low": round_price(hist["Low"].iloc[-1]),
            "volume": int(hist["Volume"].iloc[-1]) if "Volume" in hist.columns else 0,

            # Fundamentals (may not be available for all)
            "market_cap": info.get("marketCap", 0),
            "pe_ratio": info.get("trailingPE", 0),
            "dividend_yield": dividend_yield_pct(info, close) or 0,
            "52w_high": info.get("fiftyTwoWeekHigh", 0),
            "52w_low": info.get("fiftyTwoWeekLow", 0),
            "avg_volume": info.get("averageVolume", 0),
            "beta": info.get("beta", 0),
            "sector": info.get("sector", ""),
            "industry": info.get("industry", ""),
            "name": info.get("longName", info.get("shortName", symbol)),
        }
        _set_cache(cache_key, result)
        return result
    except Exception as e:
        return {"error": str(e), "symbol": symbol}


def dividend_yield_pct(info: dict, price=None) -> Optional[float]:
    """Trailing dividend yield in percent.

    Yahoo's `dividendYield` switched from a fraction to a percentage in
    yfinance 0.2.5x, so derive it from the dividend rate where possible.
    """
    def finite(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None

    rate = finite(info.get("dividendRate"))
    price = finite(price) or finite(info.get("currentPrice")) or finite(info.get("regularMarketPrice"))
    if rate is not None and price:
        return round(rate / price * 100, 2)
    trailing = finite(info.get("trailingAnnualDividendYield"))
    if trailing:
        return round(trailing * 100, 2)
    return None


# ═══════════════════════════════════════════════════════════
# SYMBOL RESOLUTION + CHART BARS
# ═══════════════════════════════════════════════════════════
_NSE_SYMBOLS = None


def _nse_symbols() -> set:
    global _NSE_SYMBOLS
    if _NSE_SYMBOLS is None:
        from symbol_search import NSE_STOCKS_FILE
        try:
            with open(NSE_STOCKS_FILE) as f:
                _NSE_SYMBOLS = {row["symbol"] for row in json.load(f)}
        except (OSError, ValueError, KeyError, TypeError):
            _NSE_SYMBOLS = set()
    return _NSE_SYMBOLS


def resolve_ticker(symbol: str) -> tuple:
    """(Yahoo ticker, market) for a console symbol.

    A plain ticker that is neither configured nor an NSE listing is a US one,
    unless the list of NSE listings has not been downloaded yet. Yahoo-style
    tickers (RELIANCE.NS, ^NSEI, BTC-USD, GC=F) pass through.
    """
    sym = symbol.strip().upper()
    if sym.endswith(".NS"):
        return sym, "NSE"
    if sym.endswith(".BO"):
        return sym, "BSE"
    for group in cfg.MARKET_GROUPS.values():
        if sym in group["symbols"]:
            return _yf_ticker(sym, group["type"]), group["type"]
    if sym.startswith("^") or "=" in sym:
        return sym, "INDEX"
    if sym.endswith(("-USD", "-USDT", "-INR", "-EUR")):
        return sym, "CRYPTO"
    listings = _nse_symbols()
    if sym in listings or sym in cfg.SJ_SWING_UNIVERSE or not (listings or sym in _us_symbols()):
        return _yf_ticker(sym, "NSE"), "NSE"
    return sym, "US"


@functools.lru_cache(maxsize=1)
def _us_symbols() -> frozenset:
    from symbol_search import _OTHER_SYMBOLS
    return frozenset(e["symbol"] for e in _OTHER_SYMBOLS if e["market"] == "US")


def exchange_rate(base: str, quote: str):
    """Units of `quote` that one unit of `base` buys at the last daily close, None when Yahoo has no answer."""
    if base == quote:
        return 1.0

    def fetch():
        try:
            rate = float(clean_history(yf.Ticker(f"{base}{quote}=X").history(period="5d", interval="1d"))["Close"].iloc[-1])
        except Exception:
            return None
        return rate if np.isfinite(rate) and rate > 0 else None

    return _serve_stale_while_refreshing(f"fx_{base}{quote}", 1800, fetch, keep_stale_for=86400) if HAS_YFINANCE else None


# interval -> (Yahoo interval, lookback period, resample rule, cache seconds)
CHART_INTERVALS = {
    "1m": ("1m", "5d", None, 20),
    "5m": ("5m", "1mo", None, 30),
    "15m": ("15m", "1mo", None, 45),
    "30m": ("30m", "1mo", None, 60),
    "1h": ("1h", "6mo", None, 60),
    "4h": ("1h", "1y", "4h", 120),
    "1d": ("1d", "2y", None, 300),
    "1wk": ("1wk", "10y", None, 900),
    "1mo": ("1mo", "max", None, 1800),
}


def _bars_from_history(hist) -> list:
    """OHLCV rows with `time` in exchange-local seconds (charts label UTC)."""
    bars = []
    for idx, row in hist.iterrows():
        offset = idx.utcoffset()
        bars.append({
            "time": int(idx.timestamp() + (offset.total_seconds() if offset else 0)),
            "open": _fine_price(row["Open"]),
            "high": _fine_price(row["High"]),
            "low": _fine_price(row["Low"]),
            "close": _fine_price(row["Close"]),
            "volume": float(row["Volume"]) if "Volume" in row else 0.0,
        })
    return bars


def get_chart_bars(symbol: str, interval: str = "1d") -> dict:
    """OHLCV bars for the charting page, cached per symbol and interval."""
    spec = CHART_INTERVALS.get(interval)
    if spec is None:
        return {"error": f"Unsupported interval {interval}"}
    yf_interval, period, rule, ttl = spec
    cache_key = f"chart_{symbol}_{interval}"
    cached = _cached(cache_key, ttl)
    if cached:
        return cached
    if not HAS_YFINANCE:
        return {"error": "yfinance not installed"}

    ticker_sym, market = resolve_ticker(symbol)
    try:
        hist = clean_history(yf.Ticker(ticker_sym).history(period=period, interval=yf_interval))
    except Exception as e:
        return {"error": str(e), "symbol": symbol}
    if hist is None or hist.empty:
        return {"error": f"No data for {symbol}", "symbol": symbol}
    if rule:
        hist = hist.resample(rule, origin="start_day").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna(subset=["Close"])

    result = {
        "symbol": symbol,
        "ticker": ticker_sym,
        "market": market,
        "interval": interval,
        "timezone": str(hist.index.tz) if hist.index.tz is not None else None,
        "bars": _bars_from_history(hist),
    }
    _set_cache(cache_key, result)
    return result


def _quote_row(symbol: str) -> dict:
    cache_key = f"lite_quote_{symbol}"
    cached = _cached(cache_key, 60)
    if cached:
        return cached
    ticker_sym, market = resolve_ticker(symbol)
    try:
        t = yf.Ticker(ticker_sym)
        hist = clean_history(t.history(period="5d", interval="1d"))
        if hist is None or hist.empty:
            return {"symbol": symbol, "error": "No data"}
        close = float(hist["Close"].iloc[-1])
        prev = previous_close(t, hist) or close
    except Exception as e:
        return {"symbol": symbol, "error": str(e)}
    row = {
        "symbol": symbol,
        "market": market,
        "price": _fine_price(close),
        "prev_close": _fine_price(prev),
        "change": _fine_price(close - prev),
        "change_pct": round((close - prev) / prev * 100, 2) if prev else 0.0,
    }
    _set_cache(cache_key, row)
    return row


def get_quotes(symbols: list) -> list:
    """Light last-price quotes (no fundamentals) for watchlists."""
    if not HAS_YFINANCE:
        return [{"symbol": s, "error": "yfinance not installed"} for s in symbols]
    with ThreadPoolExecutor(max_workers=6, thread_name_prefix="quote") as pool:
        return list(pool.map(_quote_row, symbols))


# ═══════════════════════════════════════════════════════════
# HISTORICAL DATA — For backtesting with real prices
# ═══════════════════════════════════════════════════════════
def get_historical_data(symbol: str, period: str = "6mo",
                       interval: str = "1d", refresh: bool = False) -> dict:
    """Get historical OHLCV data for a symbol."""
    cache_key = f"hist_{symbol}_{period}_{interval}"
    cached = _cached(cache_key, 300)  # 5 min cache for historical
    if cached:
        return cached
    try:
        from market_history_service import get_historical_data_payload
        result = get_historical_data_payload(symbol, period, interval, refresh=refresh)
        _set_cache(cache_key, result)
        return result
    except Exception as e:
        return {"error": str(e)}


# ═══════════════════════════════════════════════════════════
# TECHNICAL SCAN — Run indicators on real data
# ═══════════════════════════════════════════════════════════
def scan_symbol_real(symbol: str) -> dict:
    """Run full technical analysis on real market data for a symbol."""
    if not HAS_YFINANCE:
        return {"error": "yfinance not installed"}

    yft, mt = resolve_ticker(symbol)

    try:
        ticker = yf.Ticker(yft)
        hist = clean_history(ticker.history(period="3mo", interval="1d"))
        if hist.empty or len(hist) < 30:
            return {"error": f"Insufficient data for {symbol}"}

        from indicators import (rsi as calc_rsi, bollinger_bands, macd,
                                atr, relative_volume, adx, stochastic,
                                supertrend, ema)

        c = np.array(hist["Close"], dtype=float)
        h = np.array(hist["High"], dtype=float)
        l = np.array(hist["Low"], dtype=float)
        v = np.array(hist["Volume"], dtype=float)

        rsi_vals = calc_rsi(c)
        bb = bollinger_bands(c)
        m = macd(c)
        atr_vals = atr(h, l, c)
        rvol = relative_volume(v)
        adx_r = adx(h, l, c)
        stoch = stochastic(h, l, c)
        st = supertrend(h, l, c)
        ema_20 = ema(c, 20)
        ema_50 = ema(c, 50)

        close = float(c[-1])
        prev = float(c[-2])
        change_pct = (close - prev) / prev * 100

        # Signal scoring
        signal_strength = 0
        signals_list = []

        current_rsi = float(rsi_vals[-1])
        if current_rsi < 30:
            signal_strength += 2
            signals_list.append("RSI Oversold")
        elif current_rsi < 40:
            signal_strength += 1
            signals_list.append("RSI Weak")
        elif current_rsi > 70:
            signal_strength -= 2
            signals_list.append("RSI Overbought")
        elif current_rsi > 60:
            signal_strength -= 1
            signals_list.append("RSI Strong")

        bb_pct = float(bb.percent_b[-1]) if not np.isnan(bb.percent_b[-1]) else 0.5
        if bb_pct < 0.05:
            signal_strength += 2
            signals_list.append("Below BB Lower")
        elif bb_pct > 0.95:
            signal_strength -= 2
            signals_list.append("Above BB Upper")

        macd_h = float(m.histogram[-1]) if not np.isnan(m.histogram[-1]) else 0
        prev_macd_h = float(m.histogram[-2]) if len(m.histogram) > 1 and not np.isnan(m.histogram[-2]) else 0
        if macd_h > 0 and prev_macd_h <= 0:
            signal_strength += 2
            signals_list.append("MACD Bullish Cross")
        elif macd_h < 0 and prev_macd_h >= 0:
            signal_strength -= 2
            signals_list.append("MACD Bearish Cross")
        elif macd_h > 0:
            signal_strength += 1
        else:
            signal_strength -= 1

        current_rvol = float(rvol[-1])
        if current_rvol > 2.0:
            signals_list.append(f"Volume Surge ({current_rvol:.1f}x)")
        elif current_rvol > 1.5:
            signals_list.append(f"High Vol ({current_rvol:.1f}x)")

        current_adx = float(adx_r.adx[-1])
        if current_adx > 30:
            signals_list.append(f"Strong Trend (ADX={current_adx:.0f})")
        elif current_adx > 25:
            signals_list.append(f"Trending (ADX={current_adx:.0f})")

        st_dir = float(st.direction[-1])
        if st_dir == 1:
            signal_strength += 1
            signals_list.append("SuperTrend Bullish")
        else:
            signal_strength -= 1
            signals_list.append("SuperTrend Bearish")

        # EMA trend
        if not np.isnan(ema_20[-1]) and not np.isnan(ema_50[-1]):
            if ema_20[-1] > ema_50[-1]:
                signal_strength += 1
                signals_list.append("EMA20 > EMA50")
            else:
                signal_strength -= 1
                signals_list.append("EMA20 < EMA50")

        # Stochastic
        stoch_k = float(stoch.k[-1])
        if stoch_k < 20:
            signal_strength += 1
            signals_list.append(f"Stoch Oversold ({stoch_k:.0f})")
        elif stoch_k > 80:
            signal_strength -= 1
            signals_list.append(f"Stoch Overbought ({stoch_k:.0f})")

        direction = "BULLISH" if signal_strength > 0 else "BEARISH" if signal_strength < 0 else "NEUTRAL"

        # 5-day price data for sparkline
        sparkline = [round_price(x) for x in c[-20:]]

        return {
            "symbol": symbol,
            "market": mt,
            "price": round_price(close),
            "change_pct": round(change_pct, 2),
            "rsi": round(current_rsi, 1),
            "bb_pct_b": round(bb_pct, 3),
            "bb_bandwidth": round(float(bb.bandwidth[-1]), 4) if not np.isnan(bb.bandwidth[-1]) else 0,
            "macd_hist": round_price(macd_h),
            "macd_pct": round(macd_h / close * 100, 4) if close else 0,
            "rvol": round(current_rvol, 1),
            "adx": round(current_adx, 1),
            "stoch_k": round(stoch_k, 1),
            "stoch_d": round(float(stoch.d[-1]), 1),
            "supertrend_dir": "UP" if st_dir == 1 else "DOWN",
            "atr": round_price(atr_vals[-1]),
            "ema_20": round_price(ema_20[-1]) if not np.isnan(ema_20[-1]) else 0,
            "ema_50": round_price(ema_50[-1]) if not np.isnan(ema_50[-1]) else 0,
            "signal": direction,
            "signal_strength": signal_strength,
            "signals": signals_list,
            "sparkline": sparkline,
        }
    except Exception as e:
        return {"error": str(e), "symbol": symbol}


# ═══════════════════════════════════════════════════════════
# FULL MARKET SCAN — All watchlist symbols with real data
# ═══════════════════════════════════════════════════════════
def scan_all_real(symbols: list = None) -> list:
    """Scan all symbols with real market data."""
    if symbols is None:
        symbols = []
        for group_name in cfg.ACTIVE_MARKETS:
            symbols.extend(cfg.MARKET_GROUPS[group_name]["symbols"])
    symbols = list(symbols)

    def fetch():
        results = [r for r in _fetch_many(scan_symbol_real, symbols) if "error" not in r]
        results.sort(key=lambda x: abs(x.get("signal_strength", 0)), reverse=True)
        return results

    key = "scan_real_" + hashlib.sha256(",".join(symbols).encode()).hexdigest()[:12]
    return _serve_stale_while_refreshing(key, 60, fetch)


# ═══════════════════════════════════════════════════════════
# SECTOR PERFORMANCE (NSE)
# ═══════════════════════════════════════════════════════════
# NSE sectoral indices on Yahoo
SECTOR_INDICES = {
    "NIFTY IT": "^CNXIT",
    "NIFTY BANK": "^NSEBANK",
    "NIFTY PHARMA": "^CNXPHARMA",
    "NIFTY AUTO": "^CNXAUTO",
    "NIFTY METAL": "^CNXMETAL",
    "NIFTY FMCG": "^CNXFMCG",
    "NIFTY REALTY": "^CNXREALTY",
    "NIFTY ENERGY": "^CNXENERGY",
}


# Bars behind the day, week and month change. Coins trade every day of the week.
_MOVE_BARS = {"d1": 1, "w1": 5, "m1": 21}
_MOVE_BARS_CRYPTO = {"d1": 1, "w1": 7, "m1": 30}


def _group_members(group: str) -> list:
    """(symbol, name, sector, Yahoo ticker) for each member of a heatmap group."""
    from symbol_search import NAMES, listed
    if group == "sectors":
        return [(name, name, "", ticker) for name, ticker in SECTOR_INDICES.items()]
    if group in ("us_stocks", "crypto"):
        return [(e["symbol"], e["name"], e["sector"], e["symbol"]) for e in listed("US" if group == "us_stocks" else "CRYPTO")]
    known = cfg.MARKET_GROUPS[group]
    return [(s, NAMES.get(s, s), "", _yf_ticker(s, known["type"])) for s in known["symbols"]]


def group_moves(group: str) -> list:
    """Price and change over a day, a week and a month for each member of a heatmap group, from Yahoo."""
    if not HAS_YFINANCE:
        return []
    bars = _MOVE_BARS_CRYPTO if group == "crypto" else _MOVE_BARS

    def one(member):
        symbol, name, sector, ticker = member
        try:
            t = yf.Ticker(ticker)
            hist = clean_history(t.history(period="3mo", interval="1d", timeout=8))
            closes = hist["Close"].to_numpy(dtype=float)
            last = float(closes[-1])
            before = {key: float(closes[-1 - n]) if len(closes) > n else None for key, n in bars.items()}
            before["d1"] = previous_close(t, hist)
            if not np.isfinite(last) or not before["d1"]:
                return None
            return {"symbol": symbol, "ticker": ticker, "name": name, "sector": sector, "price": round_price(last),
                    "as_of": hist.index[-1].strftime("%Y-%m-%d"),
                    **{key: round((last / then - 1) * 100, 2) if then else None for key, then in before.items()}}
        except Exception:
            return None

    return _serve_stale_while_refreshing(f"moves_{group}", 120, lambda: [r for r in _fetch_many(one, _group_members(group)) if r])


def get_sector_performance() -> list:
    """Get sector-level performance using sectoral index ETFs."""
    if not HAS_YFINANCE:
        return []

    def sector(item):
        name, ticker = item
        try:
            t = yf.Ticker(ticker)
            hist = clean_history(t.history(period="5d", interval="1d"))
            if hist.empty or len(hist) < 1:
                return None
            close = float(hist["Close"].iloc[-1])
            prev = previous_close(t, hist) or close
            return {
                "sector": name,
                "ticker": ticker,
                "value": round(close, 2),
                "change_pct": round(((close - prev) / prev * 100) if prev > 0 else 0, 2),
            }
        except Exception:
            return None

    def fetch():
        results = [row for row in _fetch_many(sector, SECTOR_INDICES.items()) if row]
        results.sort(key=lambda x: x["change_pct"], reverse=True)
        return results

    return _serve_stale_while_refreshing("sectors", 120, fetch)
