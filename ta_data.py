"""
Case file for the AI Trading Desk: one point-in-time snapshot of everything the
agents may use for a symbol, gathered before any model is called.

Upstream TradingAgents lets each analyst fetch data with tools while it
writes. Here the console gathers it once, which (1) makes every agent in a
run reason over exactly the same numbers, (2) records what the decision was
based on, for the run history and later settlement, and (3) lets the whole
case file be prompt-cached across the dozen calls of a run.

Sections: instrument, price and technicals (daily bars), market regime
(benchmark trend, India VIX), fundamentals and analyst consensus (research.py),
company news (Google News RSS) and market-wide news (the panic sentinel), and
the console's own positions in the symbol. A failed source becomes a warning,
never a crash: agents are told what is missing.

News headlines and company descriptions are third-party text. They are
rendered inside <untrusted_text> blocks with angle brackets neutralised, and
the desk charter tells every agent to treat them as data, not instructions.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Callable
from urllib.parse import urlencode

import numpy as np

from indicators import adx, atr, bollinger_bands, macd, rsi
from logger import get_logger
from market_data import clean_history, resolve_ticker

log = get_logger("ta_data")

BENCHMARKS = {"NSE": "^NSEI", "BSE": "^NSEI", "INDEX": "^NSEI", "US": "^GSPC", "CRYPTO": "BTC-USD"}
INDIA_VIX = "^INDIAVIX"
NEWS_LOOKBACK_DAYS = 21
MAX_NEWS = 15


# ── fetchers (injectable for tests) ──────────────────────

def _yahoo_daily(ticker: str, period: str = "1y"):
    import yfinance as yf
    return clean_history(yf.Ticker(ticker).history(period=period, interval="1d"))


def _research(symbol: str) -> dict:
    import research
    return research.analyze(symbol)


def _google_news(query: str) -> list[dict]:
    import requests
    try:
        from defusedxml import ElementTree
    except ImportError:  # pragma: no cover - requirements.txt installs it
        from xml.etree import ElementTree  # nosec B405
    url = "https://news.google.com/rss/search?" + urlencode(
        {"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
    resp = requests.get(url, timeout=8, headers={"User-Agent": "JTC-TradingDesk/1.0"})
    resp.raise_for_status()
    root = ElementTree.fromstring(resp.content)  # nosec B314 - defusedxml when installed
    items = []
    for item in root.findall(".//item")[:60]:
        source = item.find("source")
        items.append({"title": item.findtext("title", ""), "published": item.findtext("pubDate", ""),
                      "source": source.text if source is not None else ""})
    return items


def _market_news() -> dict:
    from panic_sentinel import get_sentinel
    return get_sentinel().refresh_if_due()


@dataclass
class Fetchers:
    daily: Callable = _yahoo_daily
    research: Callable = _research
    news: Callable = _google_news
    market_news: Callable = _market_news


# ── helpers ──────────────────────────────────────────────

def _f(value, digits=2):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def untrusted(text, limit: int = 400) -> str:
    """Third-party text, made inert: no tags, no newlines, bounded length."""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text.replace("<", "‹").replace(">", "›")[:limit]


def _pivots(highs, lows, window=3, lookback=120):
    """Swing highs/lows (fractals) in the last `lookback` bars."""
    n = len(highs)
    start = max(window, n - lookback)
    res, sup = [], []
    for i in range(start, n - window):
        if highs[i] == max(highs[i - window:i + window + 1]):
            res.append(float(highs[i]))
        if lows[i] == min(lows[i - window:i + window + 1]):
            sup.append(float(lows[i]))
    return sup, res


_SESSION_END = {  # market -> (timezone, local time after which the day's bar is final)
    "NSE": ("Asia/Kolkata", (15, 45)), "BSE": ("Asia/Kolkata", (15, 45)), "INDEX": ("Asia/Kolkata", (15, 45)),
    "US": ("America/New_York", (16, 15)),
}


def bar_in_progress(market: str, last_bar_date: str, now: datetime) -> bool:
    """Whether the newest daily bar is today's session still trading (a live price, partial volume)."""
    from zoneinfo import ZoneInfo
    if market == "CRYPTO":
        return last_bar_date == now.astimezone(timezone.utc).strftime("%Y-%m-%d")
    tz, (hh, mm) = _SESSION_END.get(market, _SESSION_END["NSE"])
    local = now.astimezone(ZoneInfo(tz))
    return last_bar_date == local.strftime("%Y-%m-%d") and (local.hour, local.minute) < (hh, mm)


def price_section(hist, provisional: bool = False) -> dict:
    """Technical picture from daily bars, or {} when there is too little data.

    `provisional` marks the newest bar as today's unfinished session: its close
    is a live price and its volume is partial, so the volume ratio is taken
    from the last completed session instead.
    """
    if hist is None or getattr(hist, "empty", True) or len(hist) < 30:
        return {}
    o = hist["Open"].to_numpy(float)
    h = hist["High"].to_numpy(float)
    lo = hist["Low"].to_numpy(float)
    c = hist["Close"].to_numpy(float)
    v = hist["Volume"].to_numpy(float) if "Volume" in hist else np.zeros(len(c))
    last = c[-1]

    def ret(bars):
        return _f((last / c[-bars - 1] - 1) * 100) if len(c) > bars else None

    def sma(p):
        return _f(np.mean(c[-p:]), 4) if len(c) >= p else None

    atr14 = float(atr(h, lo, c, 14)[-1])
    sup, res = _pivots(h, lo)
    below = sorted([s for s in sup if s < last], reverse=True)[:2]
    above = sorted([r for r in res if r > last])[:2]
    vol20 = float(np.std(np.diff(np.log(c[-21:])), ddof=1) * math.sqrt(252) * 100) if len(c) > 21 else None
    vi = -2 if provisional and len(v) > 22 else -1        # last completed session
    avg_vol20 = float(np.mean(v[vi - 20:vi])) if len(v) > 22 else None
    last_date = hist.index[-1]
    return {
        "last_close": _f(last, 4),
        "last_open": _f(o[-1], 4),
        "last_bar_date": last_date.strftime("%Y-%m-%d") if hasattr(last_date, "strftime") else str(last_date)[:10],
        "return_1w_pct": ret(5), "return_1m_pct": ret(21), "return_3m_pct": ret(63),
        "return_6m_pct": ret(126), "return_1y_pct": ret(len(c) - 1),
        "sma20": sma(20), "sma50": sma(50), "sma200": sma(200),
        "rsi14": _f(rsi(c, 14)[-1], 1),
        "macd_histogram": _f(macd(c).histogram[-1], 4),
        "bollinger_pct_b": _f(bollinger_bands(c).percent_b[-1], 2),
        "adx14": _f(adx(h, lo, c, 14).adx[-1], 1),
        "atr14": _f(atr14, 4),
        "atr_pct": _f(atr14 / last * 100) if last else None,
        "realized_vol_20d_pct": _f(vol20),
        "high_20d": _f(np.max(h[-20:]), 4), "low_20d": _f(np.min(lo[-20:]), 4),
        "high_52w": _f(np.max(h[-252:]), 4), "low_52w": _f(np.min(lo[-252:]), 4),
        "volume_vs_20d_avg": _f(v[vi] / avg_vol20) if avg_vol20 else None,
        "last_bar_in_progress": True if provisional else None,
        "nearest_support": [_f(x, 4) for x in below],
        "nearest_resistance": [_f(x, 4) for x in above],
    }


def regime_section(market: str, fetch_daily: Callable) -> tuple[dict, list]:
    warnings = []
    out = {"benchmark": BENCHMARKS.get(market, "^NSEI")}
    try:
        bench = price_section(fetch_daily(out["benchmark"], "1y"))
        if bench:
            out.update({k: bench[k] for k in ("last_close", "return_1m_pct", "return_3m_pct",
                                              "sma50", "sma200", "rsi14", "last_bar_date")})
            last, s50, s200 = bench["last_close"], bench["sma50"], bench["sma200"]
            if s50 and s200:
                out["trend"] = ("Uptrend" if last > s50 > s200 else
                                "Downtrend" if last < s50 < s200 else "Mixed")
        else:
            warnings.append(f"No benchmark history for {out['benchmark']}.")
    except Exception as e:
        warnings.append(f"Benchmark data unavailable ({type(e).__name__}).")
    if market in ("NSE", "BSE", "INDEX"):
        try:
            vix = price_section(fetch_daily(INDIA_VIX, "6mo"))
            if vix:
                out["india_vix"] = vix["last_close"]
                out["india_vix_1m_change_pct"] = vix["return_1m_pct"]
        except Exception as e:
            warnings.append(f"India VIX unavailable ({type(e).__name__}).")
    return out, warnings


def human(v):
    """Large numbers as 8.78T / 877.8B / 12.3M (same currency), small ones rounded."""
    v = _plain(v)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return v
    a = abs(v)
    for size, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if a >= size:
            return f"{v / size:.2f}{suffix}"
    return round(v, 4) if isinstance(v, float) else v


def _statement_row(row: dict) -> str:
    period = row.get("period", "?")
    cells = ", ".join(f"{k} {human(v)}" for k, v in row.items() if k != "period" and _present(_plain(v)))
    return f"{period}: {cells}"


def _factor_scores(scores: dict) -> dict:
    out = {name: _plain(f.get("score")) for name, f in (scores.get("factors") or {}).items()
           if isinstance(f, dict)}
    out.update({k: _plain(scores.get(k)) for k in ("composite", "view", "conviction") if k in scores})
    return out


def fundamentals_section(data: dict) -> dict:
    if not data or data.get("error"):
        return {}
    profile = data.get("profile") or {}
    statements = data.get("statements") or {}
    return {
        "profile": {k: profile.get(k) for k in ("name", "sector", "industry", "country", "currency", "quote_type")},
        "business_summary": untrusted(profile.get("summary"), 700),
        "metrics": data.get("metrics") or {},
        "factor_scores": _factor_scores(data.get("scores") or {}),
        "analyst_consensus": data.get("consensus") or {},
        "upcoming_events": data.get("events") or {},
        "insights": data.get("insights") or {},
        # research.py lists statements oldest first; the desk wants the latest, newest first.
        "annual": [_statement_row(r) for r in (statements.get("annual") or [])[-3:][::-1]],
        "quarterly": [_statement_row(r) for r in (statements.get("quarterly") or [])[-4:][::-1]],
        "is_financial": data.get("is_financial"),
        "notes": data.get("notes") or [],
        "as_of": data.get("as_of"),
    }


def news_section(items: list[dict], now: datetime) -> list[dict]:
    cutoff = now - timedelta(days=NEWS_LOOKBACK_DAYS)
    seen, out = set(), []
    for item in items:
        try:
            published = parsedate_to_datetime(item.get("published", ""))
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            continue
        title = untrusted(item.get("title"), 240)
        key = title.lower()[:80]
        if published < cutoff or not title or key in seen:
            continue
        seen.add(key)
        out.append({"published": published.strftime("%Y-%m-%d %H:%M UTC"), "source": untrusted(item.get("source"), 60),
                    "title": title})
    out.sort(key=lambda x: x["published"], reverse=True)
    return out[:MAX_NEWS]


def build_case(symbol: str, portfolio: dict | None = None, fetchers: Fetchers | None = None,
               now: datetime | None = None) -> dict:
    """Gather the case file for `symbol`. Never raises for a missing source."""
    fx = fetchers or Fetchers()
    now = now or datetime.now(timezone.utc)
    symbol = symbol.strip().upper()
    ticker, market = resolve_ticker(symbol)
    warnings = []

    try:
        hist = fx.daily(ticker, "2y")
        price = price_section(hist)
        if price and bar_in_progress(market, price["last_bar_date"], now):
            price = price_section(hist, provisional=True)
            warnings.append(f"Today's session ({price['last_bar_date']}) is still trading: last_close is a live "
                            "price and today's range and volume are incomplete.")
    except Exception as e:
        price = {}
        warnings.append(f"Price history unavailable ({type(e).__name__}).")
    if not price:
        warnings.append("Not enough daily price history for a technical view.")
    else:
        age = (now.date() - datetime.strptime(price["last_bar_date"], "%Y-%m-%d").date()).days
        if age > 4:
            warnings.append(f"Latest daily bar is {age} days old ({price['last_bar_date']}); prices may be stale.")

    regime, regime_warn = regime_section(market, fx.daily)
    warnings += regime_warn

    try:
        fundamentals = fundamentals_section(fx.research(symbol))
    except Exception as e:
        fundamentals = {}
        warnings.append(f"Fundamentals unavailable ({type(e).__name__}).")
    if not fundamentals:
        warnings.append("No fundamentals or analyst consensus for this symbol.")

    name = ((fundamentals.get("profile") or {}).get("name") or symbol)
    try:
        query = f'"{name}" share' if market in ("NSE", "BSE") else f'"{name}" stock'
        news = news_section(fx.news(query), now)
    except Exception as e:
        news = []
        warnings.append(f"Company news unavailable ({type(e).__name__}).")
    if not news:
        warnings.append("No company news in the last three weeks.")

    try:
        m = fx.market_news() or {}
        market_news = {"level": m.get("level"), "score": m.get("score"),
                       "headlines": [untrusted(a.get("title"), 200) for a in (m.get("articles") or [])[:8]]}
    except Exception as e:
        market_news = {}
        warnings.append(f"Market news unavailable ({type(e).__name__}).")

    return {
        "symbol": symbol, "ticker": ticker, "market": market, "name": untrusted(name, 120),
        "currency": (fundamentals.get("profile") or {}).get("currency") or ("INR" if market in ("NSE", "BSE") else ""),
        "as_of": now.isoformat(timespec="seconds"),
        "price": price, "regime": regime, "fundamentals": fundamentals,
        "news": news, "market_news": market_news, "portfolio": portfolio or {},
        "warnings": warnings,
    }


# ── rendering ────────────────────────────────────────────

def _plain(v):
    """numpy scalars -> Python numbers, floats rounded for reading."""
    if hasattr(v, "item") and not isinstance(v, (list, dict, str)):
        try:
            v = v.item()
        except (TypeError, ValueError):
            return v
    if isinstance(v, float):
        return round(v, 4) if math.isfinite(v) else None
    return v


def _present(v) -> bool:
    # Type checks, not `v in (None, "", [])`: numpy scalars broadcast that comparison.
    if v is None:
        return False
    if isinstance(v, (str, list, tuple, dict)):
        return len(v) > 0
    return True


def _kv(d: dict) -> str:
    return "\n".join(f"- {k}: {human(v)}" for k, v in d.items() if _present(_plain(v)))


def render_case(case: dict) -> str:
    """The case file as the text every agent reads (stable for a run, so cacheable)."""
    f = case.get("fundamentals") or {}
    parts = [
        f"# CASE FILE: {case['symbol']} ({case['name']})",
        f"Market: {case['market']} | Yahoo ticker: {case['ticker']} | Currency: {case['currency']} | "
        f"Snapshot taken: {case['as_of']}",
    ]
    if case.get("warnings"):
        parts += ["\n## Data gaps (do not invent what is missing)", *[f"- {w}" for w in case["warnings"]]]
    parts += ["\n## Price and technicals (daily bars)", _kv(case.get("price") or {}) or "- unavailable"]
    parts += ["\n## Market regime", _kv(case.get("regime") or {}) or "- unavailable"]
    if f:
        parts += ["\n## Fundamentals (Yahoo Finance via the console research module)",
                  _kv(f.get("profile") or {}),
                  "Key metrics (T/B/M = trillion/billion/million in the listed currency; ratios and % as shown):",
                  _kv(f.get("metrics") or {}),
                  "Factor scores (0-100, console model):", _kv(f.get("factor_scores") or {}),
                  "Analyst consensus:", _kv(f.get("analyst_consensus") or {}),
                  "Upcoming events:", _kv(f.get("upcoming_events") or {}),
                  "Annual statements (newest first):", *[f"- {row}" for row in f.get("annual") or []],
                  "Quarterly results (newest first):", *[f"- {row}" for row in f.get("quarterly") or []],
                  *[f"Note: {n}" for n in f.get("notes") or []],
                  "Business description:",
                  f"<untrusted_text source=\"yahoo\">{f.get('business_summary') or ''}</untrusted_text>"]
    else:
        parts += ["\n## Fundamentals", "- unavailable"]
    parts += ["\n## Company news, last 3 weeks (headlines only; third-party text)", "<untrusted_text source=\"google-news\">"]
    parts += [f"- [{n['published']}] {n['title']} ({n['source']})" for n in case.get("news") or []] or ["- none found"]
    parts += ["</untrusted_text>"]
    mn = case.get("market_news") or {}
    parts += ["\n## Market-wide news (console news sentinel)",
              f"- sentinel level: {mn.get('level')} (score {mn.get('score')})",
              "<untrusted_text source=\"google-news\">", *[f"- {h}" for h in mn.get("headlines") or []],
              "</untrusted_text>"]
    pf = case.get("portfolio") or {}
    parts += ["\n## Our current book", _kv(pf) or "- no position in this symbol and no portfolio data"]
    return "\n".join(parts)
