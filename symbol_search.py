"""
Jakhade Trading Console — Symbol Search & Autocomplete
Full NSE coverage (2200+ stocks) + US, Crypto, Indices.
Loads NSE stocks from nse_stocks.json (auto-downloaded from NSE archives).
"""

import json
import os

import config as cfg
from paths import data_path

NSE_STOCKS_FILE = data_path("nse_stocks.json")

# ═══════════════════════════════════════════════════════════
# LOAD NSE STOCKS FROM JSON (2200+ stocks)
# ═══════════════════════════════════════════════════════════

def _load_nse_stocks():
    path = NSE_STOCKS_FILE
    if os.path.exists(path):
        with open(path) as f:
            raw = json.load(f)
        return [{"symbol": s["symbol"], "name": s["name"], "market": "NSE", "sector": ""} for s in raw]
    return []


def _refresh_nse_stocks():
    """Download latest NSE stock list. Call periodically or on first run."""
    try:
        import urllib.request
        url = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        resp = urllib.request.urlopen(req, timeout=15)
        data = resp.read().decode("utf-8")
        lines = data.strip().split("\n")[1:]
        stocks = []
        for line in lines:
            parts = line.split(",")
            if len(parts) >= 3:
                sym = parts[0].strip()
                name = parts[1].strip()
                series = parts[2].strip()
                if series in ("EQ", "BE"):
                    stocks.append({"symbol": sym, "name": name})
        tmp = NSE_STOCKS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(stocks, f)
        os.replace(tmp, NSE_STOCKS_FILE)
        return len(stocks)
    except Exception:
        return 0


# ═══════════════════════════════════════════════════════════
# US + CRYPTO + INDEX + ETF (static, ~80 entries)
# ═══════════════════════════════════════════════════════════

_OTHER_SYMBOLS = [
    # US Top Stocks
    {"symbol": "AAPL", "name": "Apple Inc", "market": "US", "sector": "Technology"},
    {"symbol": "MSFT", "name": "Microsoft Corp", "market": "US", "sector": "Technology"},
    {"symbol": "GOOGL", "name": "Alphabet Google", "market": "US", "sector": "Technology"},
    {"symbol": "AMZN", "name": "Amazon", "market": "US", "sector": "Consumer"},
    {"symbol": "NVDA", "name": "NVIDIA Corp", "market": "US", "sector": "Semiconductors"},
    {"symbol": "META", "name": "Meta Platforms Facebook", "market": "US", "sector": "Technology"},
    {"symbol": "TSLA", "name": "Tesla Inc", "market": "US", "sector": "Consumer"},
    {"symbol": "BRK-B", "name": "Berkshire Hathaway", "market": "US", "sector": "Financials"},
    {"symbol": "JPM", "name": "JPMorgan Chase", "market": "US", "sector": "Financials"},
    {"symbol": "V", "name": "Visa Inc", "market": "US", "sector": "Financials"},
    {"symbol": "MA", "name": "Mastercard", "market": "US", "sector": "Financials"},
    {"symbol": "JNJ", "name": "Johnson & Johnson", "market": "US", "sector": "Healthcare"},
    {"symbol": "WMT", "name": "Walmart", "market": "US", "sector": "Consumer"},
    {"symbol": "PG", "name": "Procter & Gamble", "market": "US", "sector": "Consumer"},
    {"symbol": "UNH", "name": "UnitedHealth Group", "market": "US", "sector": "Healthcare"},
    {"symbol": "HD", "name": "Home Depot", "market": "US", "sector": "Consumer"},
    {"symbol": "DIS", "name": "Walt Disney", "market": "US", "sector": "Consumer"},
    {"symbol": "NFLX", "name": "Netflix", "market": "US", "sector": "Consumer"},
    {"symbol": "AMD", "name": "Advanced Micro Devices", "market": "US", "sector": "Semiconductors"},
    {"symbol": "INTC", "name": "Intel Corp", "market": "US", "sector": "Semiconductors"},
    {"symbol": "CRM", "name": "Salesforce", "market": "US", "sector": "Technology"},
    {"symbol": "ORCL", "name": "Oracle Corp", "market": "US", "sector": "Technology"},
    {"symbol": "ADBE", "name": "Adobe Inc", "market": "US", "sector": "Technology"},
    {"symbol": "PYPL", "name": "PayPal Holdings", "market": "US", "sector": "Financials"},
    {"symbol": "BA", "name": "Boeing", "market": "US", "sector": "Industrials"},
    {"symbol": "GS", "name": "Goldman Sachs", "market": "US", "sector": "Financials"},
    {"symbol": "MS", "name": "Morgan Stanley", "market": "US", "sector": "Financials"},
    {"symbol": "BAC", "name": "Bank of America", "market": "US", "sector": "Financials"},
    {"symbol": "KO", "name": "Coca-Cola", "market": "US", "sector": "Consumer"},
    {"symbol": "PEP", "name": "PepsiCo", "market": "US", "sector": "Consumer"},
    {"symbol": "MCD", "name": "McDonalds", "market": "US", "sector": "Consumer"},
    {"symbol": "NKE", "name": "Nike Inc", "market": "US", "sector": "Consumer"},
    {"symbol": "COST", "name": "Costco", "market": "US", "sector": "Consumer"},
    {"symbol": "UBER", "name": "Uber Technologies", "market": "US", "sector": "Technology"},
    {"symbol": "ABNB", "name": "Airbnb", "market": "US", "sector": "Consumer"},
    {"symbol": "COIN", "name": "Coinbase Global", "market": "US", "sector": "Financials"},
    {"symbol": "PLTR", "name": "Palantir Technologies", "market": "US", "sector": "Technology"},
    {"symbol": "SHOP", "name": "Shopify", "market": "US", "sector": "Technology"},
    {"symbol": "SOFI", "name": "SoFi Technologies", "market": "US", "sector": "Financials"},
    {"symbol": "ARM", "name": "ARM Holdings", "market": "US", "sector": "Semiconductors"},
    {"symbol": "AVGO", "name": "Broadcom", "market": "US", "sector": "Semiconductors"},
    {"symbol": "MU", "name": "Micron Technology", "market": "US", "sector": "Semiconductors"},

    # US ETFs
    {"symbol": "SPY", "name": "SPDR S&P 500 ETF", "market": "US", "sector": "ETF"},
    {"symbol": "QQQ", "name": "Invesco NASDAQ 100 ETF", "market": "US", "sector": "ETF"},
    {"symbol": "IWM", "name": "iShares Russell 2000 ETF", "market": "US", "sector": "ETF"},
    {"symbol": "GLD", "name": "SPDR Gold Trust ETF", "market": "US", "sector": "ETF"},
    {"symbol": "SLV", "name": "iShares Silver Trust ETF", "market": "US", "sector": "ETF"},
    {"symbol": "TLT", "name": "iShares 20+ Year Treasury Bond ETF", "market": "US", "sector": "ETF"},
    {"symbol": "ARKK", "name": "ARK Innovation ETF", "market": "US", "sector": "ETF"},
    {"symbol": "SOXX", "name": "iShares Semiconductor ETF", "market": "US", "sector": "ETF"},

    # Crypto
    {"symbol": "BTC-USD", "name": "Bitcoin", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "ETH-USD", "name": "Ethereum", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "BNB-USD", "name": "Binance Coin", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "SOL-USD", "name": "Solana", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "XRP-USD", "name": "Ripple XRP", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "ADA-USD", "name": "Cardano", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "DOGE-USD", "name": "Dogecoin", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "AVAX-USD", "name": "Avalanche", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "DOT-USD", "name": "Polkadot", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "POL28321-USD", "name": "Polygon POL (was MATIC)", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "LINK-USD", "name": "Chainlink", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "UNI7083-USD", "name": "Uniswap", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "SHIB-USD", "name": "Shiba Inu", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "LTC-USD", "name": "Litecoin", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "NEAR-USD", "name": "NEAR Protocol", "market": "CRYPTO", "sector": "Crypto"},
    {"symbol": "PEPE24478-USD", "name": "Pepe", "market": "CRYPTO", "sector": "Crypto"},

    # Indices
    {"symbol": "^NSEI", "name": "NIFTY 50", "market": "INDEX", "sector": "Index"},
    {"symbol": "^BSESN", "name": "BSE SENSEX", "market": "INDEX", "sector": "Index"},
    {"symbol": "^NSEBANK", "name": "NIFTY Bank", "market": "INDEX", "sector": "Index"},
    {"symbol": "^GSPC", "name": "S&P 500", "market": "INDEX", "sector": "Index"},
    {"symbol": "^DJI", "name": "Dow Jones Industrial", "market": "INDEX", "sector": "Index"},
    {"symbol": "^IXIC", "name": "NASDAQ Composite", "market": "INDEX", "sector": "Index"},
    {"symbol": "^VIX", "name": "CBOE Volatility VIX", "market": "INDEX", "sector": "Index"},
    {"symbol": "^FTSE", "name": "FTSE 100 London", "market": "INDEX", "sector": "Index"},
    {"symbol": "^N225", "name": "Nikkei 225 Japan", "market": "INDEX", "sector": "Index"},
]


# ═══════════════════════════════════════════════════════════
# BUILD COMBINED DATABASE (loaded once at import)
# ═══════════════════════════════════════════════════════════

_sector_of = {symbol: name for name, symbols in cfg.SECTORS.items() for symbol in symbols}
SYMBOL_DB = [{**e, "sector": _sector_of.get(e["symbol"], "")} for e in _load_nse_stocks()] + _OTHER_SYMBOLS
NAMES = {e["symbol"]: e["name"] for e in SYMBOL_DB}

# Between equally good matches the stock people mean comes first: "bank" is HDFC Bank before Dhanlaxmi Bank.
_KNOWN = {e["symbol"] for e in _OTHER_SYMBOLS}.union(cfg.SJ_SWING_UNIVERSE, *(g["symbols"] for g in cfg.MARKET_GROUPS.values()))
_SEARCH_INDEX = [(e["symbol"].upper(), " " + e["name"].upper(), e["sector"].upper(), e["market"].upper(), e["symbol"] in _KNOWN, e)
                 for e in SYMBOL_DB]


def _score(q: str, words: list, symbol: str, name: str, sector: str, market: str) -> int:
    if symbol == q:
        return 1000
    if symbol.strip("^").split("-")[0] == q:      # BTC for BTC-USD, NSEI for ^NSEI
        return 900
    if symbol.startswith(q):
        return 600 - len(symbol)
    if q in symbol:
        return 300
    if " " + q in name:                           # a word of the name starts with it
        return 250
    if q in name:
        return 200
    if len(words) > 1 and all(w in name or w in symbol for w in words):
        return 150
    if q in sector:
        return 100
    return 50 if q in market else 0


def search_symbols(query: str, limit: int = 10) -> list:
    """The best matches for a ticker, company name, sector or market, best first.

    Every symbol is scored. Stopping after the first few dozen hits hid exact matches further down the
    list: LT, V and MA could not be found at all.
    """
    q = " ".join((query or "").upper().split())
    if not q:
        return []
    words = q.split()
    hits = []
    for symbol, name, sector, market, known, entry in _SEARCH_INDEX:
        score = _score(q, words, symbol, name, sector, market)
        if score:
            hits.append((-score - 120 * known, len(symbol), symbol, entry))
    hits.sort(key=lambda hit: hit[:3])
    return [{key: entry[key] for key in ("symbol", "name", "market", "sector")} for *_, entry in hits[:limit]]


def listed(market: str) -> list:
    """The shares or coins of a market kept in this file (funds left out)."""
    return [e for e in _OTHER_SYMBOLS if e["market"] == market and e["sector"] != "ETF"]


def get_total_symbols():
    """Return count of symbols in database."""
    return len(SYMBOL_DB)
