"""
Professional Trading Algorithm Configuration
Multi-Strategy: ORB + VWAP + SuperTrend + RSI Confluence
Target: 100%+ annualized returns on INR 1K-2K starting capital
"""

import os

import market_calendar
from paths import data_path   # also loads .env, so settings below can read it

# ═══════════════════════════════════════════════════════════
# CAPITAL MANAGEMENT
# ═══════════════════════════════════════════════════════════
INITIAL_CAPITAL = 1000              # Starting capital INR
COMPOUNDING = True                  # Reinvest profits
RISK_PER_TRADE_PCT = 0.04           # 4% risk per trade (aggressive for small capital)
MAX_POSITION_PCT = 0.60             # Max 60% capital in one trade
MAX_OPEN_TRADES = 3                 # Max simultaneous positions
MAX_DAILY_LOSS_PCT = 0.06           # 6% daily loss limit -> stop trading
PROFIT_COMPOUND_STEP = 0.06         # Scale up after every 6% profit (faster compounding)
COMPOUND_MULTIPLIER = 1.35          # 35% position increase per step

# ═══════════════════════════════════════════════════════════
# STRATEGY 1: OPENING RANGE BREAKOUT (ORB)
# The first 15-min candle high/low defines the range.
# Breakout above = LONG, breakdown below = SHORT.
# Best on Nifty50 / BankNifty / large caps.
# ═══════════════════════════════════════════════════════════
ORB_PERIOD_MINUTES = 15             # First 15 minutes
ORB_BUFFER_PCT = 0.001              # 0.1% buffer above/below range
ORB_VOLUME_MULTIPLIER = 1.2         # Require 1.2x avg volume on breakout
ORB_STOP_LOSS_PCT = 0.012           # 1.2% SL (tight for ORB - quick exit on failure)
ORB_TARGET_1_PCT = 0.018            # Target 1: 1.8% (book 50% fast)
ORB_TARGET_2_PCT = 0.04             # Target 2: 4% (let winners run)
ORB_MAX_ENTRY_TIME_MINUTES = 120    # Don't enter ORB after first 2 hours

# ═══════════════════════════════════════════════════════════
# STRATEGY 2: VWAP + SUPERTREND CONFLUENCE
# BUY:  Price above VWAP + SuperTrend is GREEN + RSI > 50
# SELL: Price below VWAP + SuperTrend is RED + RSI < 50
# ═══════════════════════════════════════════════════════════
SUPERTREND_PERIOD = 10
SUPERTREND_MULTIPLIER = 3.0
VWAP_DEVIATION_PCT = 0.003          # Min 0.3% away from VWAP for entry
RSI_PERIOD = 14
RSI_BUY_MIN = 45                    # RSI must be > 45 for buy
RSI_BUY_MAX = 70                    # RSI must be < 70 (not overbought)
RSI_SELL_MIN = 30                   # RSI must be > 30 (not oversold)
RSI_SELL_MAX = 55                   # RSI must be < 55 for sell
VST_STOP_LOSS_PCT = 0.018           # 1.8% SL
VST_TARGET_1_PCT = 0.022            # Target 1: 2.2%
VST_TARGET_2_PCT = 0.05             # Target 2: 5% (let runners go)

# ═══════════════════════════════════════════════════════════
# STRATEGY 3: RSI DIVERGENCE + MOMENTUM
# Catches reversals: RSI makes higher low while price makes lower low
# ═══════════════════════════════════════════════════════════
RSI_DIV_LOOKBACK = 20               # Candles to look back for divergence
RSI_DIV_OVERSOLD = 30               # Trigger zone
RSI_DIV_OVERBOUGHT = 70
MOMENTUM_EMA_FAST = 5
MOMENTUM_EMA_SLOW = 13
MOM_STOP_LOSS_PCT = 0.02
MOM_TARGET_PCT = 0.045              # 4.5% target

# ═══════════════════════════════════════════════════════════
# STRATEGY 4: BOLLINGER BAND SQUEEZE BREAKOUT
# Squeeze = low bandwidth (consolidation), breakout = expansion
# ═══════════════════════════════════════════════════════════
BB_PERIOD = 20
BB_STD_DEV = 2.0
BB_SQUEEZE_THRESHOLD = 0.03        # Bandwidth below 3% = squeeze
BB_SQUEEZE_LOOKBACK = 10           # Min candles in squeeze before breakout
BB_STOP_LOSS_PCT = 0.015           # 1.5% SL
BB_TARGET_1_PCT = 0.02             # Target 1: 2%
BB_TARGET_2_PCT = 0.045            # Target 2: 4.5%

# ═══════════════════════════════════════════════════════════
# STRATEGY 5: MACD CROSSOVER + VOLUME
# Classic MACD cross with volume confirmation
# ═══════════════════════════════════════════════════════════
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
MACD_MIN_RVOL = 1.3               # Min relative volume for entry (stricter)
MACD_STOP_LOSS_PCT = 0.015        # 1.5% SL
MACD_TARGET_1_PCT = 0.02          # Target 1: 2%
MACD_TARGET_2_PCT = 0.045         # Target 2: 4.5%

# ═══════════════════════════════════════════════════════════
# STRATEGY 6: MEAN REVERSION (Stochastic + BB)
# Oversold at lower band = buy, overbought at upper band = sell
# ═══════════════════════════════════════════════════════════
MR_STOCH_K = 14
MR_STOCH_D = 3
MR_OVERSOLD = 8                    # Stochastic below 8 (extreme only)
MR_OVERBOUGHT = 92                 # Stochastic above 92
MR_BB_PERCENT_B_LOW = -0.05       # Must breach lower BB significantly
MR_BB_PERCENT_B_HIGH = 1.05       # Must breach upper BB significantly
MR_STOP_LOSS_PCT = 0.012
MR_TARGET_1_PCT = 0.018
MR_TARGET_2_PCT = 0.04

# ═══════════════════════════════════════════════════════════
# STRATEGY 7: SCALPING (EMA Cross + ATR Breakout)
# Quick in-out trades on tight EMA crossovers
# ═══════════════════════════════════════════════════════════
SCALP_EMA_FAST = 3
SCALP_EMA_SLOW = 8
SCALP_ATR_MULTIPLIER = 0.8        # Entry if move > 0.8x ATR (stricter)
SCALP_MIN_ADX = 28                 # Need stronger trend
SCALP_STOP_LOSS_PCT = 0.008       # 0.8% tight SL
SCALP_TARGET_1_PCT = 0.01         # Target 1: 1%
SCALP_TARGET_2_PCT = 0.022        # Target 2: 2.2%

# ═══════════════════════════════════════════════════════════
# STRATEGY 8: MOMENTUM BREAKOUT (ADX + Volume Surge)
# Strong trend + volume = ride the momentum
# ═══════════════════════════════════════════════════════════
MBREAK_ADX_MIN = 28                # ADX above 28 = strong trend
MBREAK_RVOL_MIN = 1.6             # Volume surge required (stricter)
MBREAK_LOOKBACK = 20              # Breakout of N-candle high/low
MBREAK_STOP_LOSS_PCT = 0.02       # 2% SL
MBREAK_TARGET_1_PCT = 0.03        # Target 1: 3%
MBREAK_TARGET_2_PCT = 0.06        # Target 2: 6%

# ═══════════════════════════════════════════════════════════
# STRATEGY 9: SJ ALGO — Smart Structure + Multi-Layer Confluence
# Designed for small capital (INR 1K-10K).
# 3 modes: Trend-Pullback, Momentum Breakout, Extreme Reversal
# Key: fewer trades, higher quality, strict R:R enforcement
# ═══════════════════════════════════════════════════════════

# -- Mode weights (probability of each mode being primary) --
SJ_MODE = "auto"                      # "auto", "trend", "breakout", "reversal"

# -- Regime Filter --
SJ_ADX_TREND_THRESHOLD = 20           # ADX above this = trending market
SJ_EMA_ALIGNMENT_MIN = 0.50           # Min EMA alignment score for trend trades

# -- Trend-Pullback Entry --
SJ_PULLBACK_EMA = 21                  # Pullback to this EMA
SJ_PULLBACK_TOLERANCE = 0.004         # 0.4% tolerance zone around EMA
SJ_PULLBACK_RSI_MIN = 35              # RSI must be above this (not crashed)
SJ_PULLBACK_RSI_MAX = 65              # RSI must be below this (not exhausted)
SJ_PULLBACK_RVOL_MIN = 0.8            # Minimum relative volume (not dead)

# -- Momentum Breakout Entry --
SJ_BREAK_LOOKBACK = 15                # Candles for high/low breakout detection
SJ_BREAK_RVOL_MIN = 1.4               # Strong volume needed for breakout
SJ_BREAK_ADX_MIN = 22                 # Minimum trend for breakout confirmation
SJ_BREAK_STRUCTURE_MIN = 0.5          # Min structure break strength (ATR multiple)

# -- Extreme Reversal Entry --
SJ_REV_RSI_OVERSOLD = 22              # Extreme oversold only
SJ_REV_RSI_OVERBOUGHT = 78            # Extreme overbought only
SJ_REV_STOCH_EXTREME = 10             # Stochastic extreme level
SJ_REV_BB_BREACH = 0.15               # %B must breach band by this much
SJ_REV_CANDLE_MIN = 0.3               # Min candle strength for reversal confirm

# -- Risk Management (strict for small capital) --
SJ_RISK_PER_TRADE = 0.02              # 2% risk per trade (conservative)
SJ_MAX_POSITION_PCT = 0.40            # Max 40% capital per position
SJ_MAX_OPEN_TRADES = 2                # Max 2 simultaneous positions
SJ_MAX_DAILY_LOSS = 0.04              # 4% daily loss circuit breaker
SJ_MAX_DAILY_TRADES = 4               # Quality over quantity
SJ_MIN_RR_RATIO = 2.5                 # ENFORCED minimum risk:reward ratio

# -- Dynamic Stop Loss (ATR-based) --
SJ_SL_ATR_MULTIPLIER = 1.5            # Stop loss = 1.5x ATR from entry
SJ_SL_MAX_PCT = 0.025                 # Maximum 2.5% stop loss (cap)
SJ_SL_MIN_PCT = 0.006                 # Minimum 0.6% stop loss (floor)

# -- Target System --
SJ_T1_ATR_MULTIPLIER = 2.5            # Target 1 = 2.5x ATR (book 40%)
SJ_T2_ATR_MULTIPLIER = 5.0            # Target 2 = 5x ATR (trail rest)

# -- Confidence Thresholds --
SJ_MIN_CONFIDENCE = 0.65              # Only take signals with 65%+ confidence

# -- Time Filters --
SJ_SKIP_FIRST_CANDLES = 3             # Skip first 3 candles (let market settle)
SJ_SKIP_LAST_CANDLES = 6              # Skip last 6 candles (thin volume)

# -- Compounding (aggressive but controlled) --
SJ_COMPOUND_MULTIPLIER = 1.25         # 25% position increase per compounding level
SJ_COMPOUND_MAX_LEVEL = 5             # Cap compounding at 5 levels

# ═══════════════════════════════════════════════════════════
# SJ ALGO v2 — QUALITY DIP REVERSAL (swing, daily bars)
# Buy a sharp 5-day drop in a stock that is still above its 200-day
# average while NIFTY 50 is above its own; sell on the first close back
# above the 5-day average. Validated 2016-2026 on the universe below
# (see sj_swing.py and sj_research.py). The intraday settings above
# describe SJ v1, which lost money after costs on real 15m/5m data.
# ═══════════════════════════════════════════════════════════
SJ_SWING_DIP_LOOKBACK = 5             # trading days for the drop
SJ_SWING_DIP_THRESHOLD = -0.08        # drop at or below -8% qualifies; deeper dips pay for
                                     # fixed delivery costs better (see sj_research.py)
SJ_SWING_TREND_SMA = 200              # stock must close above this average
SJ_SWING_MARKET_SMA = 200             # NIFTY 50 must close above this average
SJ_SWING_EXIT_SMA = 5                 # sell after the first close above this average
SJ_SWING_MAX_HOLD_DAYS = 10           # time exit
SJ_SWING_STOP_ATR = 3.0               # disaster stop below entry, in daily ATRs (0 = off)
SJ_SWING_SLOTS = 15                   # max concurrent positions; each gets 1/slots of equity
SJ_SWING_ENTRY = "open"               # "open" = next session open; "close" = signal-day close
SJ_SWING_CONFIRM_UPPER_HALF = False   # also require the signal day to close in its upper half
SJ_SWING_RANK_BY = "fall"             # which dips to buy first when slots run out: "fall" = biggest
                                     # percentage drop, "atr" = biggest drop in ATR units
SJ_SWING_MIN_BREADTH = 1              # trade only when at least this many stocks qualify that day
# Sell-off days: most of the edge comes from days when many stocks dip together
# (a market-wide sell-off), so positions opened on those days are larger.
SJ_SWING_PANIC_BREADTH = 8            # a sell-off day: this many stocks qualify at once (0 = off)
SJ_SWING_PANIC_SLOTS = 6              # on a sell-off day each position gets 1/this of equity
SJ_SWING_CAPITAL = 100000.0           # paper book starting capital (INR)
SJ_SWING_PAPER_ENABLED = True         # run the SJ v2 paper book from the scheduler
SJ_SWING_EVENING_BRIEF = True         # send tomorrow's SJ orders to the bell (and Telegram) after each close
SJ_SWING_CASH_YIELD = 0.06            # liquid-fund yield shown for idle cash in backtests
SJ_SWING_HISTORY_YEARS = 10
SJ_SWING_LARGE_CAPS = [
    # NIFTY 50
    "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "BHARTIARTL", "ITC", "SBIN", "LT", "HINDUNILVR",
    "KOTAKBANK", "AXISBANK", "BAJFINANCE", "MARUTI", "SUNPHARMA", "TITAN", "ULTRACEMCO", "ASIANPAINT", "NTPC",
    "POWERGRID", "M&M", "TATASTEEL", "ONGC", "HCLTECH", "WIPRO", "ADANIENT", "ADANIPORTS", "JSWSTEEL",
    "COALINDIA", "NESTLEIND", "GRASIM", "TECHM", "HINDALCO", "BAJAJFINSV", "DRREDDY", "CIPLA", "EICHERMOT",
    "HEROMOTOCO", "BRITANNIA", "APOLLOHOSP", "DIVISLAB", "BPCL", "INDUSINDBK", "TATACONSUM", "SBILIFE",
    "HDFCLIFE", "SHRIRAMFIN", "BEL", "TRENT", "BAJAJ-AUTO",
]
SJ_SWING_MIDCAPS = [
    # Liquid midcaps
    "PERSISTENT", "COFORGE", "MPHASIS", "TATAELXSI", "DIXON", "POLYCAB", "CUMMINSIND", "SIEMENS", "BHEL",
    "HAL", "IRCTC", "IRFC", "PFC", "RECLTD", "BANKBARODA", "CANBK", "PNB", "IDFCFIRSTB", "FEDERALBNK",
    "AUBANK", "LUPIN", "AUROPHARMA", "ALKEM", "TORNTPHARM", "ZYDUSLIFE", "GODREJPROP", "DLF", "OBEROIRLTY",
    "TATAPOWER", "ADANIGREEN", "ADANIPOWER", "JINDALSTEL", "SAIL", "NMDC", "VEDL", "TVSMOTOR", "ASHOKLEY",
    "BHARATFORG", "MOTHERSON", "VOLTAS", "INDHOTEL", "NAUKRI", "GODREJCP", "MARICO", "DABUR", "PIDILITIND",
    "SRF", "PIIND", "UPL", "ASTRAL", "LAURUSLABS", "MAXHEALTH", "BANDHANBNK", "LICHSGFIN", "MUTHOOTFIN",
    "CHOLAFIN", "HDFCAMC", "JUBLFOOD", "IGL", "PETRONET", "GAIL", "IOC", "HINDPETRO", "CONCOR", "APOLLOTYRE",
    "KPITTECH", "ABB", "DMART", "TATACOMM",
]
SJ_SWING_UNIVERSE = SJ_SWING_LARGE_CAPS + SJ_SWING_MIDCAPS

# Sector of each stock above, for the Market Internals page. A stock missing
# here is shown under "Other"; a test checks the two lists agree.
SECTORS = {
    "Banks": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK", "BANKBARODA", "CANBK", "PNB",
              "IDFCFIRSTB", "FEDERALBNK", "AUBANK", "BANDHANBNK"],
    "Financial services": ["BAJFINANCE", "BAJAJFINSV", "SHRIRAMFIN", "SBILIFE", "HDFCLIFE", "IRFC", "PFC", "RECLTD",
                           "LICHSGFIN", "MUTHOOTFIN", "CHOLAFIN", "HDFCAMC"],
    "IT": ["INFY", "TCS", "HCLTECH", "WIPRO", "TECHM", "PERSISTENT", "COFORGE", "MPHASIS", "TATAELXSI", "KPITTECH"],
    "Auto": ["MARUTI", "M&M", "EICHERMOT", "HEROMOTOCO", "BAJAJ-AUTO", "TVSMOTOR", "ASHOKLEY", "BHARATFORG", "MOTHERSON",
             "APOLLOTYRE"],
    "Pharma & hospitals": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "APOLLOHOSP", "LUPIN", "AUROPHARMA", "ALKEM",
                           "TORNTPHARM", "ZYDUSLIFE", "LAURUSLABS", "MAXHEALTH"],
    "FMCG": ["ITC", "HINDUNILVR", "NESTLEIND", "BRITANNIA", "TATACONSUM", "GODREJCP", "MARICO", "DABUR"],
    "Retail & leisure": ["TITAN", "TRENT", "DMART", "ASIANPAINT", "DIXON", "VOLTAS", "INDHOTEL", "JUBLFOOD", "NAUKRI",
                         "IRCTC"],
    "Oil, gas & coal": ["RELIANCE", "ONGC", "BPCL", "IOC", "HINDPETRO", "GAIL", "PETRONET", "IGL", "COALINDIA"],
    "Power": ["NTPC", "POWERGRID", "TATAPOWER", "ADANIGREEN", "ADANIPOWER"],
    "Metals": ["TATASTEEL", "JSWSTEEL", "HINDALCO", "JINDALSTEL", "SAIL", "NMDC", "VEDL"],
    "Industrials": ["LT", "BEL", "HAL", "SIEMENS", "ABB", "CUMMINSIND", "POLYCAB", "BHEL", "ADANIPORTS", "CONCOR",
                    "ADANIENT"],
    "Cement & chemicals": ["ULTRACEMCO", "GRASIM", "PIDILITIND", "SRF", "PIIND", "UPL", "ASTRAL"],
    "Realty": ["DLF", "GODREJPROP", "OBEROIRLTY"],
    "Telecom": ["BHARTIARTL", "TATACOMM"],
}

# Delivery (overnight) equity charges for swing trades
DELIVERY_BROKERAGE_PER_ORDER = 0.0    # most discount brokers charge zero for delivery
DELIVERY_STT_PCT = 0.001              # 0.1% on buy and on sell
DELIVERY_STAMP_BUY_PCT = 0.00015      # 0.015% on buy-side turnover
DP_CHARGE_PER_SELL = 15.93            # depository charge per scrip sold (incl. GST)

# ── Income tax on trading gains (tax.py; shown as after-tax returns, not advice) ──
TAX_TREATMENT = os.environ.get("TAX_TREATMENT", "capital_gains")      # or "business"
TAX_SURCHARGE_PCT = float(os.environ.get("TAX_SURCHARGE_PCT", 0.0))   # 0.10 = 10% surcharge on the tax
TAX_BUSINESS_RATE = float(os.environ.get("TAX_BUSINESS_RATE", 0.30))  # slab rate when taxed as business income

# ═══════════════════════════════════════════════════════════
# RISK MANAGEMENT
# ═══════════════════════════════════════════════════════════
TRAILING_STOP_ACTIVATE_PCT = 0.015  # Activate trailing after 1.5% profit
TRAILING_STOP_DISTANCE_PCT = 0.008  # Trail by 0.8% (tight trail to lock profit)
PARTIAL_BOOK_AT_TARGET_1 = 0.50     # Book 50% at target 1
EOD_EXIT_MINUTES_BEFORE_CLOSE = 15  # Exit 15 min before market close (3:15 PM)
MAX_EFFECTIVE_RISK_PCT = 0.06       # Hard ceiling on risk/trade after compounding + confidence scaling
                                    # (1.35 ** level is unbounded: level 5 alone would mean ~18% risk)

# ═══════════════════════════════════════════════════════════
# TRANSACTION COSTS (NSE intraday equity, discount-broker schedule)
# Applied to every realized P&L so paper/backtest results are net of charges.
# ═══════════════════════════════════════════════════════════
APPLY_TRANSACTION_COSTS = True
BROKERAGE_PER_ORDER = 20.0          # INR flat cap per executed order
BROKERAGE_PCT = 0.0003              # 0.03% — brokerage = min(flat, pct * turnover)
STT_SELL_PCT = 0.00025              # 0.025% on sell-side turnover (intraday)
EXCHANGE_TXN_PCT = 0.0000297        # NSE transaction charge
SEBI_FEE_PCT = 0.000001             # INR 10 per crore
STAMP_DUTY_BUY_PCT = 0.00003        # 0.003% on buy-side turnover
GST_PCT = 0.18                      # On brokerage + exchange + SEBI fees
SLIPPAGE_PCT = 0.0005               # 0.05% adverse fill per side (market orders)

# ═══════════════════════════════════════════════════════════
# TRADE TRIBUNAL — multi-desk pre-trade review (paper + live)
# ═══════════════════════════════════════════════════════════
TRIBUNAL_ENABLED = True
TRIBUNAL_MIN_NET_RR = 1.2           # Net-of-cost reward:risk to Target 1 required
TRIBUNAL_MIN_STOP_ATR = 0.5         # Stop tighter than 0.5 ATR = inside noise
TRIBUNAL_MAX_CORRELATION = 0.80     # Same-direction correlation ceiling vs open book
TRIBUNAL_MAX_VOLUME_SHARE = 0.01    # Order qty <= 1% of avg candle volume

# ═══════════════════════════════════════════════════════════
# PAPER TRADING (Live via tradingview-mcp + yfinance)
# ═══════════════════════════════════════════════════════════
PAPER_TRADING_CAPITAL = 100000      # INR 1 lakh virtual capital
PAPER_STATE_FILE = data_path("paper_state.json")
PAPER_TIMEFRAME = "15m"             # 5m, 15m, 30m, 1h
PAPER_POLL_INTERVAL = 60            # Seconds between data refreshes
PAPER_LOG_FILE = data_path("paper_trades.log")

# ═══════════════════════════════════════════════════════════
# WEBHOOK / SERVER
# ═══════════════════════════════════════════════════════════
WEBHOOK_PORT = 5000

# ═══════════════════════════════════════════════════════════
# TRADING MODE
# "paper"  → all orders are simulated (safe default)
# "live"   → real orders via Dhan (enable only after 14+ days paper testing)
# ═══════════════════════════════════════════════════════════
# NSE/BSE equity trading holidays that fall on weekdays. The engine treats these
# days as closed. The yearly list lives in market_calendar.py (add the next year
# each December from NSE's circular); announce one-off closures without a code
# change via NSE_EXTRA_HOLIDAYS=YYYY-MM-DD,YYYY-MM-DD.
NSE_EXTRA_HOLIDAYS = frozenset(d.strip() for d in os.environ.get("NSE_EXTRA_HOLIDAYS", "").split(",") if d.strip())
NSE_HOLIDAYS = frozenset(market_calendar.NSE_HOLIDAYS) | NSE_EXTRA_HOLIDAYS

TRADING_MODE = "paper"          # Change to "live" when ready
# TRADING_MODE=paper in the environment always wins: it is the documented kill
# switch. The environment can only force paper, never switch live trading on.
if os.environ.get("TRADING_MODE", "").strip().lower() == "paper":
    TRADING_MODE = "paper"

# ═══════════════════════════════════════════════════════════
# DHAN BROKER CREDENTIALS
# Get from: https://web.dhan.co → My Profile → API Token
# ═══════════════════════════════════════════════════════════
DHAN_CLIENT_ID = ""             # Your Dhan Client ID (e.g. "1234567890")
DHAN_ACCESS_TOKEN = ""          # Paste your Dhan access token here

# ═══════════════════════════════════════════════════════════
# MULTI-MARKET SYMBOL GROUPS
# Each group has a "type" key that determines market hours and
# how the yfinance ticker is formatted.
#
# Types:
#   NSE    → append .NS suffix, open 9:15–15:30 IST Mon-Fri
#   BSE    → append .BO suffix, same hours as NSE
#   US     → no suffix, open 9:30–16:00 ET Mon-Fri
#   CRYPTO → no suffix (BTC-USD format), open 24/7
#   INDEX  → pass-through (^NSEI, ^GSPC), hours follow exchange
# ═══════════════════════════════════════════════════════════
MARKET_GROUPS = {
    "nse_stocks": {
        "type": "NSE",
        "symbols": ["RELIANCE", "SBIN", "TCS", "HDFCBANK", "INFY", "ITC", "BAJFINANCE"],
    },
    "us_stocks": {
        "type": "US",
        "symbols": ["AAPL", "MSFT", "TSLA", "NVDA", "GOOGL", "AMZN", "META"],
    },
    "us_etfs": {
        "type": "US",
        "symbols": ["SPY", "QQQ", "GLD", "IWM", "TLT", "ARKK"],
    },
    "crypto": {
        "type": "CRYPTO",
        "symbols": ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD", "ADA-USD"],
    },
    "indices": {
        "type": "INDEX",
        "symbols": ["^NSEI", "^GSPC", "^DJI", "^IXIC"],
    },
}

# Which market groups to actively trade (toggle any on/off here)
ACTIVE_MARKETS = ["nse_stocks", "crypto"]

# Flat list derived from ACTIVE_MARKETS (used by engine + backtest)
SYMBOLS = [
    sym
    for group in ACTIVE_MARKETS
    for sym in MARKET_GROUPS[group]["symbols"]
]

# Linked from every page. The AGPL asks anyone who runs a modified copy for other
# people to offer them its source: point this at your fork.
SOURCE_URL = os.environ.get("SOURCE_URL", "https://github.com/SushantJakhade/jakhade-trading-console")
