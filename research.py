"""
Equity Research
===============
One-company tear sheet built the way a sell-side analyst reads a stock:
valuation, quality, growth, balance-sheet strength, cash generation,
momentum and risk, each scored 0-100 on published thresholds so every
number on the page can be traced to the metric that produced it.

Data comes from Yahoo Finance (via yfinance). Yahoo leaves many ratio
fields empty for Indian listings, so ROE, ROA, current ratio, free cash
flow and coverage are derived from the reported statements when needed.
Output is model-generated research, not investment advice.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime

import numpy as np

from indicators import macd, rsi
from market_data import clean_history, dividend_yield_pct, exchange_rate, resolve_ticker

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

CACHE_TTL_SEC = 1800
_cache = {}
_cache_lock = threading.Lock()

# Factor weights for the composite view. Quality and value carry the most
# weight; momentum and risk temper, they do not drive.
FACTOR_WEIGHTS = {
    "quality": 0.25,
    "value": 0.20,
    "growth": 0.20,
    "health": 0.15,
    "momentum": 0.10,
    "risk": 0.10,
}

# Piecewise-linear scales: (metric value, score) points, clamped at the ends.
SCALES = {
    "pe": [(8, 95), (15, 80), (25, 50), (40, 20), (60, 0)],
    "forward_pe": [(8, 95), (15, 80), (25, 50), (40, 20), (60, 0)],
    "ev_ebitda": [(5, 100), (10, 75), (15, 50), (25, 20), (35, 0)],
    "pb": [(1, 90), (3, 60), (6, 30), (10, 5)],
    "peg": [(0.5, 95), (1, 75), (2, 40), (3, 15)],
    "fcf_yield": [(0, 10), (1, 25), (3, 55), (5, 80), (8, 100)],
    "roe": [(0, 0), (5, 20), (10, 45), (15, 70), (25, 100)],
    "roa": [(0, 0), (2, 35), (5, 65), (10, 100)],
    "operating_margin": [(0, 0), (5, 30), (10, 50), (20, 80), (30, 100)],
    "net_margin": [(0, 0), (5, 45), (10, 70), (20, 100)],
    "fcf_conversion": [(0, 10), (0.3, 40), (0.7, 70), (1.0, 90)],
    "revenue_growth": [(-10, 0), (0, 35), (8, 60), (15, 80), (25, 100)],
    "earnings_growth": [(-20, 0), (0, 40), (5, 55), (15, 75), (30, 100)],
    "revenue_cagr": [(-5, 0), (0, 30), (6, 55), (12, 80), (20, 100)],
    "earnings_cagr": [(-5, 0), (0, 30), (8, 55), (15, 80), (25, 100)],
    "debt_to_equity": [(0, 100), (0.3, 85), (0.8, 60), (1.5, 30), (3, 0)],
    "current_ratio": [(0.7, 15), (1.0, 45), (1.5, 75), (2.0, 90)],
    "interest_coverage": [(1, 0), (2, 25), (4, 55), (8, 80), (15, 100)],
    "net_debt_to_ebitda": [(0, 100), (1, 80), (2, 60), (3, 35), (5, 0)],
    "return_6m": [(-30, 0), (-15, 20), (0, 50), (10, 70), (30, 100)],
    "return_1y": [(-40, 0), (-20, 20), (0, 50), (15, 70), (40, 100)],
    "vs_200dma": [(-15, 15), (0, 55), (15, 90)],
    "rsi": [(20, 30), (30, 35), (50, 60), (65, 80), (75, 60), (85, 40)],
    "volatility": [(15, 90), (25, 70), (35, 45), (50, 20), (70, 0)],
    "max_drawdown": [(10, 90), (20, 70), (30, 45), (45, 20), (60, 0)],
    "beta": [(0.6, 90), (1.0, 70), (1.3, 50), (1.8, 20), (2.5, 0)],
}

FACTOR_METRICS = {
    "value": ["pe", "forward_pe", "ev_ebitda", "pb", "peg", "fcf_yield"],
    "quality": ["roe", "roa", "operating_margin", "net_margin", "fcf_conversion"],
    "growth": ["revenue_growth", "earnings_growth", "revenue_cagr", "earnings_cagr"],
    "health": ["debt_to_equity", "current_ratio", "interest_coverage", "net_debt_to_ebitda"],
    "momentum": ["return_6m", "return_1y", "vs_200dma", "rsi"],
    "risk": ["volatility", "max_drawdown", "beta"],
}

# Leverage and cash-flow ratios describe an industrial company; for banks
# and insurers deposits are raw material, not debt.
FINANCIAL_SKIP = {"debt_to_equity", "current_ratio", "interest_coverage",
                  "net_debt_to_ebitda", "ev_ebitda", "fcf_yield", "fcf_conversion"}

PEER_GROUPS = {
    ("NSE", "Technology"): ["TCS", "INFY", "HCLTECH", "WIPRO", "TECHM"],
    ("NSE", "Financial Services"): ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "BAJFINANCE"],
    ("NSE", "Energy"): ["RELIANCE", "ONGC", "IOC", "BPCL", "GAIL"],
    ("NSE", "Consumer Defensive"): ["ITC", "HINDUNILVR", "NESTLEIND", "BRITANNIA", "DABUR"],
    ("NSE", "Consumer Cyclical"): ["MARUTI", "M&M", "TMPV", "BAJAJ-AUTO", "EICHERMOT", "TITAN"],
    ("NSE", "Healthcare"): ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "APOLLOHOSP"],
    ("NSE", "Basic Materials"): ["TATASTEEL", "JSWSTEEL", "HINDALCO", "ULTRACEMCO", "GRASIM"],
    ("NSE", "Industrials"): ["LT", "SIEMENS", "ABB", "BEL", "HAL"],
    ("NSE", "Utilities"): ["NTPC", "POWERGRID", "TATAPOWER", "ADANIGREEN"],
    ("NSE", "Communication Services"): ["BHARTIARTL", "INDUSTOWER", "IDEA"],
    ("NSE", "Real Estate"): ["DLF", "GODREJPROP", "OBEROIRLTY", "PRESTIGE"],
    ("US", "Technology"): ["AAPL", "MSFT", "NVDA", "ORCL", "ADBE", "CRM", "AMD"],
    ("US", "Communication Services"): ["GOOGL", "META", "NFLX", "DIS"],
    ("US", "Consumer Cyclical"): ["AMZN", "TSLA", "HD"],
    ("US", "Financial Services"): ["JPM", "V", "MA", "BRK-B"],
    ("US", "Healthcare"): ["JNJ", "UNH"],
    ("US", "Consumer Defensive"): ["WMT", "PG"],
}


# ─────────────────────────────────────────────────────────
# Small numeric helpers
# ─────────────────────────────────────────────────────────

def _num(value):
    """Finite float or None."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _pct(fraction):
    value = _num(fraction)
    return round(value * 100, 2) if value is not None else None


def _round(value, digits=2):
    value = _num(value)
    return round(value, digits) if value is not None else None


def _bounded(value, low, high, digits=2):
    """Ratio rounded, or None when outside a plausible range (Yahoo
    occasionally publishes values such as a 900x EV/EBITDA)."""
    value = _num(value)
    if value is None or not (low < value <= high):
        return None
    return round(value, digits)


def _div(a, b):
    a, b = _num(a), _num(b)
    if a is None or b is None or b == 0:
        return None
    return a / b


def scale_score(value, points):
    """Linear interpolation over (x, score) points, clamped at both ends."""
    value = _num(value)
    if value is None:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return float(np.interp(value, xs, ys))


def _cagr(first, last, years):
    first, last = _num(first), _num(last)
    if first is None or last is None or years <= 0 or first <= 0 or last <= 0:
        return None
    return ((last / first) ** (1 / years) - 1) * 100


# ─────────────────────────────────────────────────────────
# Statements
# ─────────────────────────────────────────────────────────

def _row(df, *names):
    """{period_end: value} for the first row name present (newest first)."""
    if df is None or getattr(df, "empty", True):
        return {}
    for name in names:
        if name in df.index:
            series = df.loc[name]
            return {col: _num(val) for col, val in series.items()}
    return {}


def _period_key(col):
    if isinstance(col, (datetime, date)):
        return col.strftime("%Y-%m-%d")
    return str(col)[:10]


def statement_table(income, balance, cashflow) -> list:
    """Annual rows oldest -> newest; periods without revenue are dropped."""
    fields = {
        "revenue": _row(income, "Total Revenue", "Operating Revenue"),
        "gross_profit": _row(income, "Gross Profit"),
        "operating_income": _row(income, "Operating Income", "EBIT"),
        "net_income": _row(income, "Net Income Common Stockholders", "Net Income"),
        "ebitda": _row(income, "EBITDA", "Normalized EBITDA"),
        "eps": _row(income, "Diluted EPS", "Basic EPS"),
        "interest_expense": _row(income, "Interest Expense", "Interest Expense Non Operating"),
        "total_debt": _row(balance, "Total Debt"),
        "equity": _row(balance, "Stockholders Equity", "Common Stock Equity"),
        "cash": _row(balance, "Cash And Cash Equivalents",
                     "Cash Cash Equivalents And Short Term Investments"),
        "total_assets": _row(balance, "Total Assets"),
        "current_assets": _row(balance, "Current Assets"),
        "current_liabilities": _row(balance, "Current Liabilities"),
        "inventory": _row(balance, "Inventory"),
        "operating_cf": _row(cashflow, "Operating Cash Flow"),
        "free_cf": _row(cashflow, "Free Cash Flow"),
        "capex": _row(cashflow, "Capital Expenditure"),
        "dividends_paid": _row(cashflow, "Cash Dividends Paid"),
    }
    periods = set()
    for values in fields.values():
        periods.update(values.keys())
    rows = []
    for period in sorted(periods, key=_period_key):
        row = {"period": _period_key(period)}
        for key, values in fields.items():
            row[key] = values.get(period)
        if row["revenue"] is not None:
            rows.append(row)
    return rows


def quarterly_table(quarterly) -> list:
    revenue = _row(quarterly, "Total Revenue", "Operating Revenue")
    net_income = _row(quarterly, "Net Income Common Stockholders", "Net Income")
    eps = _row(quarterly, "Diluted EPS", "Basic EPS")
    rows = []
    for period in sorted(revenue, key=_period_key):
        if revenue.get(period) is None:
            continue
        rows.append({"period": _period_key(period), "revenue": revenue.get(period),
                     "net_income": net_income.get(period), "eps": eps.get(period)})
    return rows


# ─────────────────────────────────────────────────────────
# Technicals (1y of daily bars)
# ─────────────────────────────────────────────────────────

def technical_snapshot(closes) -> dict:
    closes = np.asarray([c for c in closes if _num(c) is not None], dtype=float)
    if len(closes) < 30:
        return {}
    last = closes[-1]

    def ret(bars):
        if len(closes) <= bars:
            return None
        return round((last / closes[-bars - 1] - 1) * 100, 2)

    daily = np.diff(np.log(closes))
    vol = float(np.std(daily, ddof=1) * np.sqrt(252) * 100) if len(daily) > 2 else None
    peak = np.maximum.accumulate(closes)
    max_dd = float(np.max((peak - closes) / peak) * 100)
    sma50 = float(np.mean(closes[-50:])) if len(closes) >= 50 else None
    sma200 = float(np.mean(closes[-200:])) if len(closes) >= 200 else None
    year_return = (last / closes[0] - 1) * 100
    hist = macd(closes).histogram

    if sma50 and sma200 and last > sma50 > sma200:
        trend = "Uptrend"
    elif sma50 and sma200 and last < sma50 < sma200:
        trend = "Downtrend"
    else:
        trend = "Range / transition"
    return {
        "price": round(float(last), 4),
        "return_1m": ret(21),
        "return_3m": ret(63),
        "return_6m": ret(126),
        "return_1y": round(float(year_return), 2),
        "volatility": round(vol, 2) if vol is not None else None,
        "max_drawdown": round(max_dd, 2),
        "return_to_risk": round(float(year_return / vol), 2) if vol else None,
        "sma50": _round(sma50, 4),
        "sma200": _round(sma200, 4),
        "vs_50dma": round((last / sma50 - 1) * 100, 2) if sma50 else None,
        "vs_200dma": round((last / sma200 - 1) * 100, 2) if sma200 else None,
        "rsi": round(float(rsi(closes)[-1]), 1),
        "macd_hist": _round(hist[-1], 4),
        "high_52w": round(float(np.max(closes)), 4),
        "low_52w": round(float(np.min(closes)), 4),
        "trend": trend,
    }


# ─────────────────────────────────────────────────────────
# Metrics, scores and insights
# ─────────────────────────────────────────────────────────

def is_financial(profile: dict) -> bool:
    sector = (profile.get("sector") or "").lower()
    industry = (profile.get("industry") or "").lower()
    return sector == "financial services" or any(
        word in industry for word in ("bank", "insurance", "capital markets", "credit services"))


# Fields of Yahoo's `info` that are in the currency of the accounts, not of the share price.
_ACCOUNT_FIELDS = ("totalDebt", "totalCash", "totalRevenue", "ebitda", "freeCashflow", "operatingCashflow")


def accounts_rate(info: dict):
    """What one unit of the accounts' currency is worth in the share's, 1.0 when they are the same.

    Infosys and HCL Tech trade in rupees and file in dollars. None when the rate cannot be had.
    """
    accounts, listed = str(info.get("financialCurrency") or "").upper(), str(info.get("currency") or "").upper()
    if not accounts or not listed or accounts == listed:
        return 1.0
    return exchange_rate(accounts, listed)


def in_listed_currency(info: dict, rate) -> dict:
    """`info` with the accounts in the share's currency, and the ratios Yahoo builds from both redone."""
    if rate == 1.0:
        return info
    out = {**info, **{key: _num(info.get(key)) * rate if rate and _num(info.get(key)) is not None else None
                      for key in _ACCOUNT_FIELDS}}
    cap, debt, cash = _num(info.get("marketCap")), out["totalDebt"], out["totalCash"]
    value = cap + debt - cash if None not in (cap, debt, cash) else None
    return {**out, "enterpriseValue": value, "enterpriseToEbitda": _div(value, out["ebitda"]),
            "enterpriseToRevenue": _div(value, out["totalRevenue"]), "priceToSalesTrailing12Months": _div(cap, out["totalRevenue"])}


def _converted(rows: list, rate) -> list:
    """Statement rows times the exchange rate; none at all when it is unknown."""
    if rate == 1.0:
        return rows
    return [{key: value * rate if isinstance(value, (int, float)) else value for key, value in row.items()}
            for row in rows] if rate else []


def build_metrics(info: dict, annual: list, tech: dict) -> dict:
    """Every scored metric in display units (percent where noted)."""
    latest = annual[-1] if annual else {}
    prior = annual[-2] if len(annual) > 1 else {}
    price = _num(info.get("currentPrice")) or _num(info.get("regularMarketPrice")) or tech.get("price")
    market_cap = _num(info.get("marketCap"))

    net_income = latest.get("net_income")
    equity = latest.get("equity")
    avg_equity = np.mean([e for e in (equity, prior.get("equity")) if e]) if equity else None
    revenue = latest.get("revenue")
    fcf = _num(info.get("freeCashflow")) or latest.get("free_cf")
    ebitda = _num(info.get("ebitda")) or latest.get("ebitda")
    total_debt = _num(info.get("totalDebt")) or latest.get("total_debt")
    cash = _num(info.get("totalCash")) or latest.get("cash")
    interest = latest.get("interest_expense")

    roe = _pct(info.get("returnOnEquity"))
    if roe is None and net_income is not None and avg_equity:
        roe = round(net_income / avg_equity * 100, 2)
    roa = _pct(info.get("returnOnAssets"))
    if roa is None:
        ratio = _div(net_income, latest.get("total_assets"))
        roa = round(ratio * 100, 2) if ratio is not None else None
    current_ratio = _num(info.get("currentRatio"))
    if current_ratio is None:
        current_ratio = _div(latest.get("current_assets"), latest.get("current_liabilities"))
    debt_to_equity = _num(info.get("debtToEquity"))
    debt_to_equity = debt_to_equity / 100 if debt_to_equity is not None else _div(total_debt, equity)

    years = len(annual) - 1
    revenue_cagr = _cagr(annual[0]["revenue"], revenue, years) if years >= 2 else None
    earnings_cagr = _cagr(annual[0].get("net_income"), net_income, years) if years >= 2 else None
    op_margins = [_div(r.get("operating_income"), r.get("revenue")) for r in annual]
    op_margins = [m * 100 for m in op_margins if m is not None]

    net_debt = (total_debt - cash) if total_debt is not None and cash is not None else None
    interest_cov = _div(latest.get("operating_income"), abs(interest)) if interest else None
    pe = _num(info.get("trailingPE"))
    return {
        "price": _round(price, 4),
        "market_cap": market_cap,
        "enterprise_value": _num(info.get("enterpriseValue")),
        "pe": _bounded(pe, -1000, 1000),
        "forward_pe": _round(info.get("forwardPE")),
        "peg": _round(info.get("pegRatio") or info.get("trailingPegRatio")),
        "pb": _bounded(info.get("priceToBook"), 0, 200),
        "ps": _bounded(info.get("priceToSalesTrailing12Months"), 0, 200),
        "ev_ebitda": _bounded(info.get("enterpriseToEbitda"), 0, 150),
        "ev_revenue": _bounded(info.get("enterpriseToRevenue"), 0, 100),
        "earnings_yield": round(100 / pe, 2) if pe and pe > 0 else None,
        "fcf_yield": round(fcf / market_cap * 100, 2) if fcf is not None and market_cap else None,
        "gross_margin": _pct(info.get("grossMargins")),
        "operating_margin": _pct(info.get("operatingMargins")) if info.get("operatingMargins") is not None
        else (round(op_margins[-1], 2) if op_margins else None),
        "net_margin": _pct(info.get("profitMargins")),
        "ebitda_margin": _pct(info.get("ebitdaMargins")),
        "roe": roe,
        "roa": roa,
        "operating_margin_trend": round(op_margins[-1] - op_margins[0], 2) if len(op_margins) > 1 else None,
        "revenue_growth": _pct(info.get("revenueGrowth")),
        "earnings_growth": _pct(info.get("earningsGrowth")),
        "revenue_cagr": _round(revenue_cagr),
        "earnings_cagr": _round(earnings_cagr),
        "cagr_years": years if years >= 2 else None,
        "debt_to_equity": _round(debt_to_equity),
        "current_ratio": _round(current_ratio),
        "quick_ratio": _round(info.get("quickRatio")),
        "interest_coverage": _round(interest_cov, 1),
        "net_debt": net_debt,
        "net_debt_to_ebitda": _round(_div(net_debt, ebitda)) if net_debt is not None else None,
        "total_cash": cash,
        "total_debt": total_debt,
        "operating_cf": _num(info.get("operatingCashflow")) or latest.get("operating_cf"),
        "free_cf": fcf,
        "fcf_margin": round(fcf / revenue * 100, 2) if fcf is not None and revenue else None,
        "fcf_conversion": _round(_div(fcf, net_income)) if net_income and net_income > 0 else None,
        "dividend_yield": dividend_yield_pct(info, price),
        "payout_ratio": _pct(info.get("payoutRatio")),
        "five_year_avg_dividend_yield": _round(info.get("fiveYearAvgDividendYield")),
        "insiders": _pct(info.get("heldPercentInsiders")),
        "institutions": _pct(info.get("heldPercentInstitutions")),
        "beta": _round(info.get("beta")),
        "return_6m": tech.get("return_6m"),
        "return_1y": tech.get("return_1y"),
        "vs_200dma": tech.get("vs_200dma"),
        "rsi": tech.get("rsi"),
        "volatility": tech.get("volatility"),
        "max_drawdown": tech.get("max_drawdown"),
    }


def score_factors(metrics: dict, financial: bool = False) -> dict:
    """Factor scores 0-100 with the metric scores behind each one."""
    factors = {}
    for factor, names in FACTOR_METRICS.items():
        parts = []
        for name in names:
            if financial and name in FINANCIAL_SKIP:
                continue
            value = metrics.get(name)
            if name == "pe" and value is not None and value <= 0:
                score = 0.0  # loss-making on trailing earnings
            else:
                score = scale_score(value, SCALES[name])
            if score is not None:
                parts.append({"metric": name, "value": value, "score": round(score, 1)})
        factors[factor] = {
            "score": round(float(np.mean([p["score"] for p in parts])), 1) if parts else None,
            "drivers": parts,
        }
    weighted = [(FACTOR_WEIGHTS[f], v["score"]) for f, v in factors.items() if v["score"] is not None]
    composite = None
    if weighted:
        total = sum(w for w, _ in weighted)
        composite = round(sum(w * s for w, s in weighted) / total, 1)
    coverage = len(weighted)
    if composite is None:
        view = "Insufficient data"
    elif composite >= 65:
        view = "Positive"
    elif composite >= 45:
        view = "Neutral"
    else:
        view = "Negative"
    conviction = "High" if composite is not None and coverage >= 5 and abs(composite - 55) >= 15 else \
        ("Medium" if coverage >= 4 else "Low")
    return {"factors": factors, "composite": composite, "view": view,
            "conviction": conviction, "coverage": coverage}


def build_insights(metrics: dict, consensus: dict, events: dict, financial: bool) -> dict:
    bull, bear, watch = [], [], []
    m = metrics.get

    if m("roe") is not None:
        if m("roe") >= 18:
            bull.append(f"High return on equity of {m('roe'):.1f}% signals efficient use of capital.")
        elif m("roe") < 8:
            bear.append(f"Return on equity of {m('roe'):.1f}% is below a typical cost of equity.")
    if m("operating_margin_trend") is not None and abs(m("operating_margin_trend")) >= 2:
        verb = "expanded" if m("operating_margin_trend") > 0 else "compressed"
        (bull if m("operating_margin_trend") > 0 else bear).append(
            f"Operating margin {verb} by {abs(m('operating_margin_trend')):.1f} pts over the reported years.")
    if m("revenue_cagr") is not None:
        if m("revenue_cagr") >= 10:
            bull.append(f"Revenue compounded {m('revenue_cagr'):.1f}% a year over {m('cagr_years')} years.")
        elif m("revenue_cagr") < 0:
            bear.append(f"Revenue shrank {abs(m('revenue_cagr')):.1f}% a year over {m('cagr_years')} years.")
    if m("earnings_growth") is not None and m("earnings_growth") <= -10:
        bear.append(f"Latest quarterly earnings fell {abs(m('earnings_growth')):.1f}% year on year.")
    elif m("earnings_growth") is not None and m("earnings_growth") >= 15:
        bull.append(f"Latest quarterly earnings grew {m('earnings_growth'):.1f}% year on year.")
    if m("pe") is not None:
        if m("pe") <= 0:
            bear.append("Loss-making on trailing earnings; valuation rests on a recovery.")
        elif m("pe") >= 40:
            bear.append(f"Rich valuation at {m('pe'):.1f}x trailing earnings leaves little room for misses.")
        elif m("pe") <= 15:
            bull.append(f"Undemanding valuation at {m('pe'):.1f}x trailing earnings.")
    if m("forward_pe") and m("pe") and 0 < m("forward_pe") < m("pe") * 0.85:
        bull.append(f"Forward P/E of {m('forward_pe'):.1f}x implies consensus expects earnings growth.")
    if not financial:
        if m("net_debt") is not None and m("net_debt") < 0:
            bull.append("Net cash balance sheet gives flexibility through a downturn.")
        elif m("net_debt_to_ebitda") is not None and m("net_debt_to_ebitda") > 3:
            bear.append(f"Leverage of {m('net_debt_to_ebitda'):.1f}x net debt/EBITDA is elevated.")
        if m("free_cf") is not None and m("free_cf") < 0:
            bear.append("Free cash flow is negative; growth is being funded externally.")
        elif m("fcf_yield") is not None and m("fcf_yield") >= 5:
            bull.append(f"Free cash flow yield of {m('fcf_yield'):.1f}% supports the valuation.")
    if m("dividend_yield") is not None and m("dividend_yield") >= 2:
        bull.append(f"Dividend yield of {m('dividend_yield'):.2f}% adds to total return.")
    if m("vs_200dma") is not None:
        if m("vs_200dma") < -5:
            bear.append(f"Price is {abs(m('vs_200dma')):.1f}% below its 200-day average: the trend is down.")
        elif m("vs_200dma") > 5:
            bull.append(f"Price is {m('vs_200dma'):.1f}% above its 200-day average: the trend is up.")
    if m("volatility") is not None and m("volatility") >= 40:
        bear.append(f"Annualized volatility of {m('volatility'):.0f}% means wide swings around any thesis.")
    if m("rsi") is not None:
        if m("rsi") >= 70:
            watch.append(f"RSI {m('rsi'):.0f} is overbought; chasing here risks a pullback.")
        elif m("rsi") <= 30:
            watch.append(f"RSI {m('rsi'):.0f} is oversold; watch for a base before adding.")
    if m("insiders") is not None and m("insiders") >= 40:
        watch.append(f"Promoters/insiders hold {m('insiders'):.1f}%: aligned, but free float is thinner.")

    upside = consensus.get("upside_pct")
    analysts = consensus.get("analysts")
    if upside is not None and analysts:
        if upside >= 15:
            bull.append(f"Street mean target implies {upside:+.1f}% upside ({analysts} analysts).")
        elif upside <= -5:
            bear.append(f"Street mean target implies {upside:+.1f}% downside ({analysts} analysts).")
    if events.get("next_earnings"):
        days = (date.fromisoformat(events["next_earnings"]) - date.today()).days
        if 0 <= days <= 21:
            watch.append(f"Results due {events['next_earnings']} ({days} days): expect event volatility.")
    return {"bull": bull, "bear": bear, "watch": watch}


def _consensus(info: dict, recs, price) -> dict:
    target_mean = _num(info.get("targetMeanPrice"))
    breakdown = None
    if recs is not None and not getattr(recs, "empty", True):
        row = recs.iloc[0]
        breakdown = {k: int(row[k]) for k in ("strongBuy", "buy", "hold", "sell", "strongSell") if k in row}
    return {
        "recommendation": (info.get("recommendationKey") or "").replace("_", " ") or None,
        "recommendation_mean": _round(info.get("recommendationMean")),
        "analysts": info.get("numberOfAnalystOpinions"),
        "target_low": _num(info.get("targetLowPrice")),
        "target_mean": target_mean,
        "target_median": _num(info.get("targetMedianPrice")),
        "target_high": _num(info.get("targetHighPrice")),
        "upside_pct": round((target_mean / price - 1) * 100, 2) if target_mean and price else None,
        "breakdown": breakdown,
    }


def _events(calendar) -> dict:
    if not isinstance(calendar, dict):
        return {}
    earnings = calendar.get("Earnings Date") or []
    next_date = earnings[0] if earnings else None
    ex_div = calendar.get("Ex-Dividend Date")
    return {
        "next_earnings": next_date.isoformat() if isinstance(next_date, date) else None,
        "eps_estimate": _num(calendar.get("Earnings Average")),
        "revenue_estimate": _num(calendar.get("Revenue Average")),
        "ex_dividend": ex_div.isoformat() if isinstance(ex_div, date) else None,
    }


# ─────────────────────────────────────────────────────────
# Fetch + assemble
# ─────────────────────────────────────────────────────────

def _cache_get(key):
    with _cache_lock:
        hit = _cache.get(key)
    if hit and time.time() - hit[1] < CACHE_TTL_SEC:
        return hit[0]
    return None


def _cache_put(key, value):
    with _cache_lock:
        _cache[key] = (value, time.time())


def _fetch_raw(ticker_sym: str) -> tuple:
    # One Ticker per request: yfinance memoizes lazily on the instance.
    jobs = {
        "info": lambda: yf.Ticker(ticker_sym).info,
        "income": lambda: yf.Ticker(ticker_sym).income_stmt,
        "balance": lambda: yf.Ticker(ticker_sym).balance_sheet,
        "cashflow": lambda: yf.Ticker(ticker_sym).cashflow,
        "quarterly": lambda: yf.Ticker(ticker_sym).quarterly_income_stmt,
        "recs": lambda: yf.Ticker(ticker_sym).recommendations_summary,
        "calendar": lambda: yf.Ticker(ticker_sym).calendar,
        "history": lambda: clean_history(yf.Ticker(ticker_sym).history(period="1y", interval="1d")),
    }
    raw, missing = {}, []
    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="research") as pool:
        futures = {name: pool.submit(fn) for name, fn in jobs.items()}
        for name, future in futures.items():
            try:
                raw[name] = future.result(timeout=25)
            except Exception:
                raw[name] = None
                missing.append(name)
    return raw, missing


def analyze(symbol: str) -> dict:
    """Full research payload for one symbol (cached for 30 minutes)."""
    symbol = symbol.strip().upper()
    cached = _cache_get(("research", symbol))
    if cached:
        return cached
    if not HAS_YFINANCE:
        return {"error": "yfinance not installed", "symbol": symbol}

    ticker_sym, market = resolve_ticker(symbol)
    raw, missing = _fetch_raw(ticker_sym)
    info = raw.get("info") or {}
    history = raw.get("history")
    if not info and (history is None or history.empty):
        return {"error": f"No data for {symbol}", "symbol": symbol}

    rate = accounts_rate(info)
    info = in_listed_currency(info, rate)
    closes = history["Close"].tolist() if history is not None and not history.empty else []
    tech = technical_snapshot(closes)
    quote_type = info.get("quoteType") or ("CRYPTOCURRENCY" if market == "CRYPTO" else None)
    profile = {
        "name": info.get("longName") or info.get("shortName") or symbol,
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "country": info.get("country"),
        "currency": info.get("currency"),
        "exchange": info.get("fullExchangeName") or info.get("exchange"),
        "website": info.get("website"),
        "employees": info.get("fullTimeEmployees"),
        "summary": info.get("longBusinessSummary"),
        "quote_type": quote_type,
    }
    annual = _converted(statement_table(raw.get("income"), raw.get("balance"), raw.get("cashflow")), rate)
    if rate != 1.0 and annual and annual[-1].get("equity"):
        info["priceToBook"] = _div(info.get("marketCap"), annual[-1]["equity"])
    metrics = build_metrics(info, annual, tech)
    price = metrics["price"]
    prev_close = _num(info.get("previousClose")) or _num(info.get("regularMarketPreviousClose"))
    financial = is_financial(profile)
    consensus = _consensus(info, raw.get("recs"), price)
    events = _events(raw.get("calendar"))
    scores = score_factors(metrics, financial)
    notes = []
    if rate is None:
        notes.append(f"The accounts are in {info['financialCurrency']} and today's exchange rate is unavailable, so they are left out.")
    elif rate != 1.0:
        notes.append(f"The accounts are in {info['financialCurrency']}, shown in {info['currency']} at today's rate of {rate:.4g} "
                     "for every year.")
    if quote_type and quote_type not in ("EQUITY",):
        notes.append(f"{quote_type.title()} has no company fundamentals; the view rests on price behaviour.")
    if financial:
        notes.append("Financial company: leverage, liquidity and cash-flow ratios are excluded from scoring.")
    if missing:
        notes.append("Unavailable from the data source: " + ", ".join(sorted(missing)) + ".")

    result = {
        "symbol": symbol,
        "ticker": ticker_sym,
        "market": market,
        "profile": profile,
        "price": {
            "last": price,
            "prev_close": prev_close,
            "change": round(price - prev_close, 4) if price and prev_close else None,
            "change_pct": round((price / prev_close - 1) * 100, 2) if price and prev_close else None,
            "high_52w": _num(info.get("fiftyTwoWeekHigh")) or tech.get("high_52w"),
            "low_52w": _num(info.get("fiftyTwoWeekLow")) or tech.get("low_52w"),
            "volume": _num(info.get("volume") or info.get("regularMarketVolume")),
            "avg_volume": _num(info.get("averageVolume")),
        },
        "metrics": metrics,
        "technicals": tech,
        "scores": scores,
        "consensus": consensus,
        "events": events,
        "insights": build_insights(metrics, consensus, events, financial),
        "statements": {"annual": annual, "quarterly": _converted(quarterly_table(raw.get("quarterly")), rate)},
        "is_financial": financial,
        "notes": notes,
        "as_of": datetime.now().isoformat(timespec="seconds"),
        "source": "Yahoo Finance",
    }
    _cache_put(("research", symbol), result)
    return result


def default_peers(symbol: str, market: str, sector: str) -> list:
    group = PEER_GROUPS.get((market, sector or ""), [])
    return [s for s in group if s != symbol.upper()][:4]


def _peer_row(symbol: str) -> dict:
    cached = _cache_get(("peer", symbol))
    if cached:
        return cached
    ticker_sym, market = resolve_ticker(symbol)
    try:
        info = yf.Ticker(ticker_sym).info or {}
    except Exception as e:
        return {"symbol": symbol, "error": str(e)}
    if not info:
        return {"symbol": symbol, "error": "No data"}
    info = in_listed_currency(info, accounts_rate(info))
    price = _num(info.get("currentPrice")) or _num(info.get("regularMarketPrice"))
    d2e = _num(info.get("debtToEquity"))
    row = {
        "symbol": symbol,
        "name": info.get("shortName") or info.get("longName") or symbol,
        "price": price,
        "currency": info.get("currency"),
        "market_cap": _num(info.get("marketCap")),
        "pe": _bounded(info.get("trailingPE"), -1000, 1000),
        "forward_pe": _bounded(info.get("forwardPE"), -1000, 1000),
        "ev_ebitda": _bounded(info.get("enterpriseToEbitda"), 0, 150),
        "pb": _bounded(info.get("priceToBook"), 0, 200),
        "roe": _pct(info.get("returnOnEquity")),
        "operating_margin": _pct(info.get("operatingMargins")),
        "revenue_growth": _pct(info.get("revenueGrowth")),
        "debt_to_equity": _round(d2e / 100) if d2e is not None else None,
        "dividend_yield": dividend_yield_pct(info, price),
        "return_1y": _pct(info.get("52WeekChange")),
    }
    _cache_put(("peer", symbol), row)
    return row


def peer_comparison(symbol: str, peers: list) -> list:
    if not HAS_YFINANCE:
        return []
    symbols = [symbol.upper()] + [p for p in peers if p.upper() != symbol.upper()]
    with ThreadPoolExecutor(max_workers=6, thread_name_prefix="peers") as pool:
        return list(pool.map(_peer_row, symbols))
