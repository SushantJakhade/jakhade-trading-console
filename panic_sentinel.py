"""News-driven market stress monitor with conservative, paper-only controls.

The sentinel is deliberately a risk gate, not a prediction engine. It never
opens, reverses, or closes a trade. In paper mode it can reduce new-entry size
or pause new entries after independent, recent panic headlines accumulate.
"""
from __future__ import annotations

import hashlib
import os
import threading
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from urllib.parse import urlencode, urlparse
try:
    from defusedxml import ElementTree  # rejects entity-expansion and external-entity XML
except ImportError:  # pragma: no cover - requirements.txt installs it
    # Fallback only: feeds are operator-configured HTTPS URLs.
    from xml.etree import ElementTree  # nosec B405

import requests

from database import get_connection
from logger import get_logger

log = get_logger("panic_sentinel")

GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
DEFAULT_QUERY = (
    '("market crash" OR "market rout" OR "circuit breaker" OR "trading halt" '
    'OR "bank run" OR "financial crisis" OR "emergency rate" OR "debt default" '
    'OR "war escalation")'
)
STRONG_TERMS = (
    "market crash", "market rout", "circuit breaker", "trading halt",
    "bank run", "financial crisis", "debt default", "emergency rate",
    "liquidity crisis", "capital controls", "systemic risk",
)
ELEVATED_TERMS = (
    "selloff", "panic", "plunge", "plummet", "collapse", "bankruptcy",
    "sanctions", "war escalation", "missile strike", "default", "recession",
)
MARKET_TERMS = (
    "market", "stocks", "shares", "nifty", "sensex", "bank", "economy",
    "inflation", "rates", "rupee", "oil", "crypto", "bitcoin",
)


def _now():
    return datetime.now(timezone.utc)


def _as_utc(value):
    if not value:
        return _now()
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        return parsedate_to_datetime(str(value)).astimezone(timezone.utc)
    except (TypeError, ValueError):
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            return _now()


def _clean(value):
    return " ".join(unescape(str(value or "")).split())[:500]


def _source_domain(url):
    return (urlparse(url).netloc or "unknown").lower().removeprefix("www.")


def score_article(article):
    """Score one headline. A score alone is never sufficient to trigger PANIC."""
    title = _clean(article.get("title"))
    summary = _clean(article.get("summary") or article.get("description"))
    text = f"{title} {summary}".lower()
    strong = [term for term in STRONG_TERMS if term in text]
    elevated = [term for term in ELEVATED_TERMS if term in text]
    market = [term for term in MARKET_TERMS if term in text]
    score = len(strong) * 4 + min(2, len(elevated)) * 2 + (2 if market else 0)
    return {
        "title": title,
        "url": str(article.get("url") or article.get("link") or "")[:1000],
        "published_at": _as_utc(article.get("published_at") or article.get("published") or article.get("pubDate")),
        "source": _source_domain(article.get("source_url") or article.get("url") or article.get("link") or "")
                  or _clean(article.get("source_name")) or "unknown",
        "score": min(score, 10),
        "terms": strong + elevated,
    }


def analyze_articles(articles, now=None):
    """Return a regime based on fresh, independently sourced headlines."""
    now = now or _now()
    cutoff = now - timedelta(minutes=45)
    scored = [score_article(article) for article in articles]
    relevant = [item for item in scored if item["published_at"] >= cutoff and item["score"] >= 4]
    relevant.sort(key=lambda item: (item["score"], item["published_at"]), reverse=True)
    sources = {item["source"] for item in relevant if item["source"] != "unknown"}
    top_score = sum(item["score"] for item in relevant[:6])
    # Panic requires breadth: at least two independent publishers plus strong language.
    if len(sources) >= 2 and top_score >= 14 and any(item["score"] >= 6 for item in relevant):
        level, action, multiplier = "PANIC", "pause_new_paper_entries", 0.0
    elif top_score >= 6:
        level, action, multiplier = "CAUTION", "reduce_new_paper_entry_size", 0.5
    elif relevant:
        level, action, multiplier = "WATCH", "monitor_only", 1.0
    else:
        level, action, multiplier = "NORMAL", "none", 1.0
    return {
        "level": level,
        "action": action,
        "size_multiplier": multiplier,
        "score": top_score,
        "source_count": len(sources),
        "articles": relevant[:12],
        "assessed_at": now.isoformat(),
    }


class PanicSentinel:
    def __init__(self):
        self.enabled = os.environ.get("PANIC_SENTINEL_ENABLED", "true").lower() in ("1", "true", "yes", "on")
        self.interval_seconds = max(60, int(os.environ.get("PANIC_SENTINEL_INTERVAL_SEC", "180")))
        self._last_refresh = None
        self._state = analyze_articles([])
        self._lock = threading.RLock()

    def _feed_urls(self):
        configured = [url.strip() for url in os.environ.get("PANIC_SENTINEL_RSS_URLS", "").split(",") if url.strip()]
        if configured:
            return configured
        query = os.environ.get("PANIC_SENTINEL_QUERY", DEFAULT_QUERY)
        return ["https://news.google.com/rss/search?" + urlencode({
            "q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en",
        })]

    def _fetch_feed(self, url):
        response = requests.get(url, timeout=8, headers={"User-Agent": "JTC-PanicSentinel/1.0"})
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)  # nosec B314 - defusedxml when installed
        items = []
        for item in root.findall(".//item")[:50]:
            source = item.find("source")
            items.append({
                "title": item.findtext("title", ""),
                "link": item.findtext("link", ""),
                "description": item.findtext("description", ""),
                "pubDate": item.findtext("pubDate", ""),
                "source_name": source.text if source is not None else "",
                "source_url": source.get("url", "") if source is not None else "",
            })
        return items

    def _fetch_news(self):
        articles = []
        for url in self._feed_urls()[:5]:
            articles.extend(self._fetch_feed(url))
        return articles

    def _save_events(self, state):
        if not state["articles"]:
            return
        with get_connection() as conn:
            for article in state["articles"]:
                fingerprint = hashlib.sha256(
                    f"{article['url']}|{article['title']}|{article['published_at'].isoformat()}".encode()
                ).hexdigest()
                conn.execute(
                    """INSERT OR IGNORE INTO news_panic_events
                       (fingerprint, title, source, url, published_at, severity, score, terms_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (fingerprint, article["title"], article["source"], article["url"],
                     article["published_at"].isoformat(), state["level"], article["score"],
                     ",".join(article["terms"])),
                )

    def refresh_if_due(self, force=False):
        if not self.enabled:
            return self.snapshot()
        with self._lock:
            if not force and self._last_refresh and (_now() - self._last_refresh).total_seconds() < self.interval_seconds:
                return self.snapshot()
            try:
                state = analyze_articles(self._fetch_news())
                self._save_events(state)
                self._state = state
                self._last_refresh = _now()
                if state["level"] in ("CAUTION", "PANIC"):
                    log.warning("News sentinel %s: score=%s sources=%s", state["level"], state["score"], state["source_count"])
            except Exception as exc:
                self._last_refresh = _now()
                self._state = {**self._state, "fetch_error": str(exc)[:160], "assessed_at": _now().isoformat()}
                log.warning("News sentinel refresh failed: %s", exc)
            return self.snapshot()

    def snapshot(self):
        with self._lock:
            state = dict(self._state)
            state["enabled"] = self.enabled
            state["interval_seconds"] = self.interval_seconds
            state["paper_only"] = True
            state["articles"] = [
                {**item, "published_at": item["published_at"].isoformat()}
                for item in state.get("articles", [])
            ]
            return state

    def decision_for_new_entry(self, trading_mode="paper"):
        state = self.snapshot()
        if trading_mode != "paper":
            return {"allowed": True, "size_multiplier": 1.0,
                    "reason": f"news sentinel {state['level'].lower()} advisory; live mode unchanged"}
        if state["level"] == "PANIC":
            return {"allowed": False, "size_multiplier": 0.0,
                    "reason": "news panic sentinel paused new paper entries"}
        if state["level"] == "CAUTION":
            return {"allowed": True, "size_multiplier": 0.5,
                    "reason": "news caution sentinel reduced paper entry size"}
        return {"allowed": True, "size_multiplier": 1.0, "reason": f"news sentinel {state['level'].lower()}"}


_sentinel = PanicSentinel()


def get_sentinel():
    return _sentinel
