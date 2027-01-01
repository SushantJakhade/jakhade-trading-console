"""
Live Paper Trading Engine
=========================
Fetches real-time NSE / stock data via yfinance, runs the full
strategy suite (ORB + VWAP/SuperTrend + RSI Divergence), and
paper-trades using the existing risk manager.

Designed to work alongside tradingview-mcp for additional
market intelligence (sentiment, screener, backtesting).

Usage:
    from paper_trader import PaperTradingEngine
    engine = PaperTradingEngine()
    engine.start()  # Runs until market close or Ctrl+C
"""

from enum import Enum as _Enum
import logging
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date, timedelta, timezone
from zoneinfo import ZoneInfo


try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

from indicators import price_text, round_price, rsi, vwap, supertrend, atr
from market_data import clean_history, resolve_ticker
from strategies import SignalAggregator, Side
from risk_manager import RiskManager
from live_execution import LiveExecutor
import config as cfg
import evolution
import decision_memory
import market_calendar
import trade_tribunal
from panic_sentinel import get_sentinel


# ═══════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════
def _configure_logging():
    """Console + trade-log file handlers, attached when an engine starts rather
    than at import, so importing this module opens no files."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(cfg.PAPER_LOG_FILE, mode="a"),
        ]
    )
log = logging.getLogger("paper_trader")

LIVE_CONFIRM_PHRASE = "I_ACCEPT_REAL_ORDERS"


def _live_alert(message: str):
    """Telegram alert for live-order failures; a no-op when Telegram is not set up."""
    from alerts import TelegramBot
    TelegramBot().send(message)


# ═══════════════════════════════════════════════════════════
# MARKET TYPE + SYMBOL ROUTING
# ═══════════════════════════════════════════════════════════

class MarketType(_Enum):
    NSE    = "NSE"     # Indian stocks  9:15-15:30 IST  Mon-Fri
    BSE    = "BSE"     # Indian stocks  9:15-15:30 IST  Mon-Fri (.BO)
    US     = "US"      # US stocks/ETFs 9:30-16:00 ET   Mon-Fri
    CRYPTO = "CRYPTO"  # Crypto         24 / 7
    INDEX  = "INDEX"   # Auto-detected from exchange of underlying

# Build a fast {symbol: MarketType} lookup from config
_SYMBOL_MARKET: dict = {}
for _, _meta in cfg.MARKET_GROUPS.items():
    _t = _meta["type"]
    _mt = MarketType[_t] if _t in MarketType._value2member_map_ else MarketType.NSE
    for _s in _meta["symbols"]:
        _SYMBOL_MARKET[_s] = _mt

def market_type_for(symbol: str) -> MarketType:
    """Return MarketType for any symbol."""
    # "INDEX" says what a symbol is, not when it trades: ^GSPC keeps New York hours.
    if _SYMBOL_MARKET.get(symbol, MarketType.INDEX) != MarketType.INDEX:
        return _SYMBOL_MARKET[symbol]
    # Heuristics for symbols not in config
    if "-USD" in symbol or "-BTC" in symbol or "-ETH" in symbol:
        return MarketType.CRYPTO
    if symbol.startswith("^"):
        # Indian indices
        if symbol.startswith(("^NSE", "^BSE", "^CNX", "^INDIAVIX")):
            return MarketType.NSE
        return MarketType.US
    market = resolve_ticker(symbol)[1]
    return MarketType.US if market == "INDEX" else MarketType(market)      # what is left of INDEX is futures and FX

def yf_symbol(symbol: str, mt: MarketType = None) -> str:
    """Return the Yahoo Finance ticker string for any symbol."""
    # Already fully-qualified
    if symbol.startswith("^") or "." in symbol:
        return symbol
    mt = mt or market_type_for(symbol)
    if mt == MarketType.NSE:
        return f"{symbol}.NS"
    if mt == MarketType.BSE:
        return f"{symbol}.BO"
    return symbol  # US stocks / ETFs need no suffix

_SERIES_KEYS = ("opens", "highs", "lows", "closes", "volumes", "timestamps")


def closed_bar_view(data: dict) -> dict:
    """Copy of a fetch payload with the still-forming last bar removed."""
    if data.get("last_bar_complete", True):
        return data
    view = dict(data)
    for key in _SERIES_KEYS:
        series = data.get(key)
        if series is not None and len(series) > 0:
            view[key] = series[:-1]
    return view


def candle_index_in_session(timestamps, idx: int, candles_per_day: int) -> int:
    """Zero-based position of candle `idx` within its own trading day.

    Counting bars that share the day's date is correct across half-days,
    missing bars and partial first days; `idx % candles_per_day` silently
    drifts whenever any earlier day is not exactly full, which moves the
    opening-range window.
    """
    if timestamps and len(timestamps) > idx:
        day = str(timestamps[idx])[:10]
        position = 0
        for back in range(idx - 1, -1, -1):
            if str(timestamps[back])[:10] != day:
                break
            position += 1
        return position
    return idx % candles_per_day


def timeframe_minutes(timeframe: str) -> int:
    return {"5m": 5, "15m": 15, "30m": 30, "1h": 60}.get(timeframe, 15)


def is_bar_complete(bar_start: datetime, timeframe: str, now: datetime | None = None) -> bool:
    """True once the bar that opened at `bar_start` has closed.

    yfinance returns the in-progress bar as the last row; its close, high,
    low and volume keep changing until the bar ends, so a signal computed
    on it can appear and then vanish (repaint).
    """
    if bar_start.tzinfo is None:
        return True  # Cannot tell; treat as settled rather than stall trading
    now = now or datetime.now(bar_start.tzinfo)
    return bar_start + timedelta(minutes=timeframe_minutes(timeframe)) <= now


def candles_per_day_for(mt: MarketType, timeframe: str) -> int:
    """Estimate how many candles fit in one trading day for a market."""
    tf_minutes = timeframe_minutes(timeframe)
    trading_minutes = {
        MarketType.NSE:    375,   # 9:15 – 15:30 = 6h15m
        MarketType.BSE:    375,
        MarketType.US:     390,   # 9:30 – 16:00 = 6h30m
        MarketType.CRYPTO: 1440,  # 24 h
        MarketType.INDEX:  375,   # default to NSE-like
    }[mt]
    return max(1, trading_minutes // tf_minutes)


# ═══════════════════════════════════════════════════════════
# DATA FETCHER
# ═══════════════════════════════════════════════════════════
class LiveDataFetcher:
    """Fetches intraday OHLCV data from yfinance for any market."""

    # Max history yfinance returns per interval
    PERIOD_MAP = {"5m": "5d", "15m": "5d", "30m": "30d", "1h": "30d"}

    def __init__(self, symbols: list, timeframe: str = "15m"):
        self.symbols = symbols
        self.timeframe = timeframe
        self.yf_interval = timeframe          # yfinance uses same strings
        self.yf_period = self.PERIOD_MAP.get(timeframe, "5d")
        self._cache: dict = {}                # symbol -> last good payload

    def _fetch_symbol(self, sym: str) -> tuple[str, dict | None]:
        """Fetch one symbol so the outer fetch can run several requests at once."""
        mt = market_type_for(sym)
        ticker_str = yf_symbol(sym, mt)
        try:
            ticker = yf.Ticker(ticker_str)
            # A NaN bar would freeze stop checks (NaN comparisons are False)
            # and poison every indicator, so drop bars without prices.
            df = clean_history(ticker.history(
                period=self.yf_period,
                interval=self.yf_interval,
            ))
            if df.empty:
                log.warning("No data for %s (%s)", sym, ticker_str)
                return sym, None

            payload = {
                "symbol": sym,
                "market_type": mt,
                "opens": df["Open"].values.astype(float),
                "highs": df["High"].values.astype(float),
                "lows": df["Low"].values.astype(float),
                "closes": df["Close"].values.astype(float),
                "volumes": df["Volume"].values.astype(float),
                "timestamps": [ts.strftime("%Y-%m-%d %H:%M") for ts in df.index],
                "candles_per_day": candles_per_day_for(mt, self.timeframe),
                "last_price": float(df["Close"].iloc[-1]),
                "last_timestamp": df.index[-1].strftime("%Y-%m-%d %H:%M"),
                "last_bar_complete": is_bar_complete(
                    df.index[-1].to_pydatetime(), self.timeframe),
            }
            log.debug("Fetched %s candles for %s [%s]", len(df), sym, mt.value)
            return sym, payload
        except Exception as exc:
            log.error("Error fetching %s (%s): %s", sym, ticker_str, exc)
            return sym, None

    def fetch(self, symbols: list | None = None) -> dict:
        """
        Fetch latest OHLCV data for requested symbols across all markets.
        Returns: {symbol: {opens, highs, lows, closes, volumes,
                            timestamps, candles_per_day, last_price,
                            last_timestamp, market_type}}
        """
        requested = list(symbols if symbols is not None else self.symbols)
        if not requested:
            return {}

        result = {}
        started = time.monotonic()
        worker_count = min(6, len(requested))
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="market-fetch",
        ) as executor:
            futures = {
                executor.submit(self._fetch_symbol, sym): sym for sym in requested
            }
            for future in as_completed(futures):
                sym = futures[future]
                try:
                    _, payload = future.result()
                except Exception as exc:
                    log.error("Unexpected fetch failure for %s: %s", sym, exc)
                    payload = None

                if payload is not None:
                    self._cache[sym] = payload
                    result[sym] = payload
                elif sym in self._cache:
                    result[sym] = self._cache[sym]

        log.info(
            "Market data fetched: %s/%s instruments in %.2fs",
            len(result), len(requested), time.monotonic() - started,
        )
        return result

    def get_current_prices(self) -> dict:
        """Quick last-price lookup for all symbols."""
        prices = {}
        for sym in self.symbols:
            try:
                mt = market_type_for(sym)
                info = yf.Ticker(yf_symbol(sym, mt)).fast_info
                prices[sym] = float(
                    info.get("lastPrice", 0) or info.get("last_price", 0)
                )
            except Exception:
                if sym in self._cache:
                    prices[sym] = self._cache[sym]["last_price"]
        return prices


# ═══════════════════════════════════════════════════════════
# MARKET HOURS  (per-symbol, per-market-type)
# ═══════════════════════════════════════════════════════════
_IST = timezone(timedelta(hours=5, minutes=30))
_ET  = ZoneInfo("America/New_York")            # DST-aware: EDT (-4) Mar–Nov, EST (-5) otherwise

def _now_ist() -> datetime:
    return datetime.now(_IST)

def _us_close_minute(day) -> int:
    """Minutes after midnight New York time when the US session ends: 16:00, or 13:00 on early closes."""
    return 13 * 60 if market_calendar.nyse_early_close(day) else 16 * 60

def is_market_open_for(mt: MarketType) -> bool:
    """Return True if the given market type is currently open."""
    if mt == MarketType.CRYPTO:
        return True                             # 24 / 7

    if mt == MarketType.US:
        # Weekday must be judged in New York: Friday's US session runs into
        # Saturday morning IST.
        now_et = datetime.now(_ET)
        if not market_calendar.is_trading_day("US", now_et.date()):
            return False
        cur_et = now_et.hour * 60 + now_et.minute
        return (9 * 60 + 30) <= cur_et <= _us_close_minute(now_et.date())

    now = _now_ist()
    if now.weekday() >= 5:                      # Saturday / Sunday
        return False
    if now.strftime("%Y-%m-%d") in cfg.NSE_HOLIDAYS:
        return False

    cur = now.hour * 60 + now.minute

    if mt in (MarketType.NSE, MarketType.BSE):
        return (9 * 60 + 15) <= cur <= (15 * 60 + 30)

    if mt == MarketType.INDEX:
        return (9 * 60 + 15) <= cur <= (15 * 60 + 30)

    return False

def _is_stale_session(symbol: str, data: dict) -> bool:
    """True when an Indian-market symbol's newest bar is not from today (IST).

    That happens on an exchange holiday missing from cfg.NSE_HOLIDAYS: the
    clock says the market is open but Yahoo only has yesterday's bars, which
    must not be traded on as if they were live.
    """
    mt = data.get("market_type", market_type_for(symbol))
    if mt in (MarketType.CRYPTO, MarketType.US):
        return False
    last = str(data.get("last_timestamp") or "")[:10]
    if last and last != _now_ist().strftime("%Y-%m-%d"):
        log.warning(f"{symbol}: newest bar is from {last}, not today; treating its market as closed")
        return True
    return False


def any_market_open(symbols: list) -> bool:
    """True if at least one symbol's market is currently open."""
    return any(is_market_open_for(market_type_for(s)) for s in symbols)

def is_market_open() -> bool:
    """Legacy helper — True if NSE is open."""
    return is_market_open_for(MarketType.NSE)

def minutes_to_close_for(mt: MarketType) -> int:
    """Minutes until the given market closes (0 for crypto)."""
    if mt == MarketType.CRYPTO:
        return 0

    now = _now_ist()
    if mt in (MarketType.NSE, MarketType.BSE, MarketType.INDEX):
        close = now.replace(hour=15, minute=30, second=0, microsecond=0)
    else:  # US
        now_et = datetime.now(_ET)
        close = now_et.replace(hour=_us_close_minute(now_et.date()) // 60, minute=0, second=0, microsecond=0)
        delta = (close - now_et).total_seconds() / 60
        return max(0, int(delta))

    delta = (close - now).total_seconds() / 60
    return max(0, int(delta))

def minutes_to_close() -> int:
    """Legacy helper — minutes to NSE close."""
    return minutes_to_close_for(MarketType.NSE)


def local_time(stamp):
    """A trade's time as a naive local datetime, or None when it cannot be read."""
    try:
        when = datetime.fromisoformat(str(stamp))
    except ValueError:
        return None
    return when.astimezone().replace(tzinfo=None) if when.tzinfo else when


def realised_curve(state, started, now, points: int = 400) -> list:
    """[{timestamp, capital}] at even steps of time, plus one at every close.

    Capital only moves when a position is closed or half closed, so the trade
    history holds the whole curve: it survives a restart, and its size does not
    depend on how long the engine has been running.
    """
    moves, begins = [], [started]
    for trade in state.trade_history:
        begins.append(local_time(trade.get("entry_time")))
        half = trade.get("partial_pnl") or 0.0 if trade.get("partial_time") else 0.0
        moves += [(trade.get("partial_time"), half), (trade.get("exit_time"), (trade.get("pnl") or 0.0) - half)]
    for position in state.positions.values():
        moves.append((position.get("partial_time") or now, position.get("pnl_realized") or 0.0))
    # A move whose time is lost stays in the opening level: the curve always ends at today's capital.
    moves = sorted((when, pnl) for when, pnl in ((local_time(stamp), pnl) for stamp, pnl in moves) if when and pnl)
    start = min(when for when in (*begins, *(when for when, _ in moves), now) if when)
    level = state.capital - sum(pnl for _, pnl in moves)
    at = sorted({start + (now - start) * i / (points - 1) for i in range(points)} | {when for when, _ in moves})
    curve, k = {}, 0
    for when in at:
        while k < len(moves) and moves[k][0] <= when:
            level += moves[k][1]
            k += 1
        curve[when.strftime("%Y-%m-%d %H:%M:%S")] = round(level, 2)
    return [{"timestamp": stamp, "capital": capital} for stamp, capital in curve.items()]



# ═══════════════════════════════════════════════════════════
# PAPER TRADING ENGINE
# ═══════════════════════════════════════════════════════════
class PaperTradingEngine:
    """
    Main engine that:
    - Polls live data at configurable intervals
    - Runs strategy signals through risk manager
    - Paper-trades with persistent state
    - Exposes state for the dashboard
    """

    def __init__(self, capital: float = None, symbols: list = None,
                 timeframe: str = None, poll_interval: int = None,
                 trading_mode: str = None):
        _configure_logging()
        self.capital = capital or cfg.PAPER_TRADING_CAPITAL
        self.symbols = symbols or cfg.SYMBOLS
        self.timeframe = timeframe or cfg.PAPER_TIMEFRAME
        self.poll_interval = poll_interval or cfg.PAPER_POLL_INTERVAL
        self.state_file = cfg.PAPER_STATE_FILE
        self.trading_mode = trading_mode or cfg.TRADING_MODE  # "paper" or "live"
        if self.trading_mode == "live" and os.environ.get("LIVE_TRADING_CONFIRM") != LIVE_CONFIRM_PHRASE:
            # Live mode sends real orders. Editing config alone is not enough to
            # turn it on; the operator must also set the confirmation variable.
            log.error("TRADING_MODE is live but LIVE_TRADING_CONFIRM is not set to %r. "
                      "Running in PAPER mode.", LIVE_CONFIRM_PHRASE)
            self.trading_mode = "paper"

        self.symbols = list(self.symbols)   # own copy so mutations don't alias cfg.SYMBOLS
        self.fetcher = LiveDataFetcher(self.symbols, self.timeframe)
        self.rm = RiskManager(
            initial_capital=self.capital,
            state_file=self.state_file
        )
        self.agg = SignalAggregator(timeframe_minutes(self.timeframe))

        # Dhan client — only instantiated in live mode
        self._dhan = None
        self._live = None
        if self.trading_mode == "live":
            self._init_dhan()

        self._running = False
        self._thread = None
        self._signal_log = []           # Last 100 signals
        self.started_at = datetime.now()
        self._last_update = None
        self._current_data = {}
        self._disabled_strategies = set()  # Strategies turned off from UI
        self._tribunal_log = []            # Last 100 tribunal verdicts
        self._last_signal_bar = {}         # symbol -> timestamp of last closed bar evaluated
        self._evolution_policy = evolution.load_policy()
        self.panic_sentinel = get_sentinel()

        mode_label = "LIVE ⚡" if self.trading_mode == "live" else "PAPER"
        log.info(f"Trading Engine initialized [{mode_label}]")
        log.info(f"  Capital:    INR {self.capital:,.0f}")
        log.info(f"  Symbols:    {', '.join(self.symbols)}")
        log.info(f"  Timeframe:  {self.timeframe}")
        log.info(f"  Poll:       Every {self.poll_interval}s")

    def _init_dhan(self):
        """Initialize the Dhan live broker client."""
        self._dhan = None
        try:
            from broker_connection import load_saved_credentials, check_credentials
            credentials = load_saved_credentials() or {
                "client_id": os.environ.get("DHAN_CLIENT_ID") or cfg.DHAN_CLIENT_ID,
                "access_token": os.environ.get("DHAN_ACCESS_TOKEN") or cfg.DHAN_ACCESS_TOKEN,
            }
            if not credentials["client_id"] or not credentials["access_token"]:
                raise ValueError("Dhan credentials are not configured")
            check_credentials(credentials)
            from dhan_client import DhanClient
            self._dhan = DhanClient(
                client_id=credentials["client_id"],
                access_token=credentials["access_token"],
            )
            self._live = LiveExecutor(self._dhan, alert=_live_alert)
            log.info("Dhan live broker connected.")
        except ImportError:
            log.error("dhanhq not installed. Run: pip install dhanhq")
            log.error("Falling back to PAPER mode.")
            self.trading_mode = "paper"
        except Exception as e:
            log.error(f"Dhan connection failed: {e}. Falling back to PAPER mode.")
            self.trading_mode = "paper"

    def _place_live_order(self, signal, qty: int, price: float | None = None):
        """Open the position at the broker (LIVE mode only).

        Returns {qty, price, sl_order_id, entry_order_id} once the broker has
        filled the entry and accepted the protective stop, otherwise None. The
        caller books the position only on a non-None result.
        """
        if getattr(self, "_live", None) is None:
            if self._dhan is None:
                log.warning("Live order skipped — Dhan client not initialized.")
                return None
            self._live = LiveExecutor(self._dhan, alert=_live_alert)
        ref = signal.entry_price if price is None else price
        return self._live.enter(signal.symbol, signal.side.value, qty, ref, signal.stop_loss)

    def _apply_exit(self, sym: str, close_fn):
        """Run a RiskManager exit and mirror it at the broker in LIVE mode."""
        before = dict(self.rm.state.positions.get(sym) or {})
        result = close_fn()
        if result and self.trading_mode == "live" and getattr(self, "_live", None) is not None and before:
            after = self.rm.state.positions.get(sym)
            if self._live.exit(sym, before, result, after) and sym in self.rm.state.positions:
                price = result.get("price") or before.get("entry_price")
                self.rm.force_close_all({sym: price})
        return result

    def _close_symbols(self, prices: dict) -> list:
        results = []
        for sym in list(prices):
            if sym in self.rm.state.positions:
                closed = self._apply_exit(sym, lambda s=sym: (self.rm.force_close_all({s: prices[s]}) or [None])[0])
                if closed:
                    results.append(closed)
        return results

    def start(self, blocking: bool = True):
        """Start the paper trading loop."""
        self._running = True
        if blocking:
            self._run_loop()
        else:
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
            log.info("Paper trading started in background thread")

    def stop(self):
        """Stop the paper trading loop."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=10)
        log.info("Paper trading stopped")

    def is_running(self) -> bool:
        """True while the trading loop is alive (not merely started once)."""
        return self._running and (self._thread is None or self._thread.is_alive())

    def set_disabled_strategies(self, disabled: set):
        """Update the set of disabled strategy names (called from dashboard API)."""
        self._disabled_strategies = set(disabled)
        log.info(f"Disabled strategies updated: {self._disabled_strategies}")

    def reload_evolution_policy(self):
        """Reload saved paper-only evolution rules from the database."""
        self._evolution_policy = evolution.load_policy()
        enabled = bool(self._evolution_policy.get("enabled"))
        log.info(f"Evolution policy reloaded: enabled={enabled}")

    def _run_loop(self):
        """Main polling loop — multi-market aware."""
        log.info("="*60)
        log.info("  PAPER TRADING LIVE  [multi-market]")
        log.info("="*60)

        prev_date = None

        while self._running:
            try:
                now = datetime.now()

                # If no market at all is open, sleep and retry
                if not any_market_open(self.symbols):
                    log.info("All markets closed. Waiting for next session...")
                    time.sleep(300)
                    continue

                # New calendar day reset
                today = date.today().isoformat()
                if today != prev_date:
                    prev_date = today
                    self.rm.new_day(today)
                    for sym in self.symbols:
                        self.agg.reset_day(sym)
                    log.info(f"New trading day: {today}")

                if self.rm.is_day_stopped():
                    # Keep managing open positions (stops, EOD exit); can_open()
                    # already blocks new entries. Sleeping here would leave
                    # positions unmanaged and carry intraday risk overnight.
                    log.warning("Daily loss limit hit. No new entries until tomorrow.")

                # Fetch data only for symbols whose market is open
                open_symbols = [
                    s for s in self.symbols
                    if is_market_open_for(market_type_for(s))
                ]
                log.info(
                    f"Fetching live data ({self.timeframe}) for "
                    f"{len(open_symbols)}/{len(self.symbols)} open markets..."
                )
                fetched = self.fetcher.fetch(open_symbols)
                # Only keep symbols that are currently tradeable
                self._current_data = {
                    s: d for s, d in fetched.items()
                    if s in open_symbols and not _is_stale_session(s, d)
                }

                if not self._current_data:
                    log.warning("No data received, retrying...")
                    time.sleep(self.poll_interval)
                    continue

                self._observe_counterfactual_paths()

                # Process signals for open-market symbols
                self._process_signals()

                # EOD check per non-crypto symbol (15 min before that market's close)
                eod_prices = {}
                for sym, d in self._current_data.items():
                    mt = d.get("market_type", market_type_for(sym))
                    if mt != MarketType.CRYPTO:
                        if minutes_to_close_for(mt) <= cfg.EOD_EXIT_MINUTES_BEFORE_CLOSE:
                            eod_prices[sym] = d["last_price"]

                if eod_prices:
                    log.info("Approaching close — forcing EOD exits for: "
                             + ", ".join(eod_prices))
                    for r in self._close_symbols(eod_prices):
                        log.info(f"  EOD EXIT {r['symbol']} | PnL: INR {r['pnl']:+.2f}")

                self._last_update = now.strftime("%Y-%m-%d %H:%M:%S")

                self.rm.save()
                time.sleep(self.poll_interval)

            except KeyboardInterrupt:
                log.info("Shutting down paper trader...")
                self.stop()
                break
            except Exception as e:
                log.error(f"Error in trading loop: {e}", exc_info=True)
                time.sleep(self.poll_interval)

    def _observe_counterfactual_paths(self):
        """Advance paper-only shadow outcomes without affecting execution."""
        if self.trading_mode != "paper":
            return
        for symbol, data in self._current_data.items():
            try:
                decision_memory.observe_prices({symbol: {
                    "close": data["last_price"],
                    "high": data["highs"][-1],
                    "low": data["lows"][-1],
                }}, observed_at=data["last_timestamp"])
            except Exception:
                log.exception("Decision-memory observation failed for %s", symbol)

    def _remember_candidate(self, signal, timestamp, decision, reason="",
                            size_multiplier=1.0):
        if self.trading_mode != "paper":
            return None
        try:
            return decision_memory.record_candidate(
                signal, timestamp, decision, reason,
                policy=self._evolution_policy,
                size_multiplier=size_multiplier,
            )
        except Exception:
            log.exception("Decision-memory write failed for %s", signal.symbol)
            return None

    def _process_signals(self):
        """Run strategy evaluation on latest data for all symbols."""
        # Runs at the engine poll cadence, but the sentinel makes at most one
        # network request per configured interval.
        self.panic_sentinel.refresh_if_due()
        panic_decision = self.panic_sentinel.decision_for_new_entry(self.trading_mode)
        for sym, d in self._current_data.items():
            cpd = d["candles_per_day"]
            current_price = d["last_price"]

            # Exits react to the live price every poll; stops must not wait
            # for a bar to close.
            exit_result = self._apply_exit(sym, lambda s=sym, p=current_price: self.rm.update_position(s, p))
            if exit_result:
                self._log_trade(d["last_timestamp"], sym, exit_result, "EXIT")
                continue

            # Entries are decided only on CLOSED bars. The forming bar is
            # dropped so indicators and strategies never see values that can
            # still change (no repainting), and each closed bar is evaluated
            # once so a single bar cannot trigger repeated entries.
            sd = closed_bar_view(d)
            c, h, l, v = sd["closes"], sd["highs"], sd["lows"], sd["volumes"]
            timestamps = sd.get("timestamps") or []

            if len(c) < 50:
                log.debug(f"Not enough closed data for {sym} ({len(c)} candles)")
                continue

            ts = timestamps[-1] if timestamps else d["last_timestamp"]
            if self._last_signal_bar.get(sym) == ts:
                continue
            self._last_signal_bar[sym] = ts

            # Compute indicators
            ind_rsi = rsi(c, cfg.RSI_PERIOD)
            ind_vwap = vwap(h, l, c, v, cpd, timestamps=timestamps or None)
            ind_st = supertrend(h, l, c, cfg.SUPERTREND_PERIOD, cfg.SUPERTREND_MULTIPLIER)
            ind_atr = atr(h, l, c, 14)

            # Get data slices for signal evaluation
            idx = len(c) - 1
            candle_in_day = candle_index_in_session(timestamps, idx, cpd)
            start = max(0, idx - 100)

            candidates = self.agg.evaluate_all(
                sym, idx, candle_in_day,
                c[start:idx+1], h[start:idx+1], l[start:idx+1], v[start:idx+1],
                ind_vwap[start:idx+1], ind_st.direction[start:idx+1],
                ind_rsi[start:idx+1]
            )
            eligible = []
            for candidate in sorted(candidates, key=lambda item: item.confidence, reverse=True):
                if candidate.strategy.value in self._disabled_strategies:
                    self._remember_candidate(candidate, ts, "strategy_disabled", "Disabled by operator")
                    continue
                decision = evolution.decision_for_signal(
                    candidate,
                    trading_mode=self.trading_mode,
                    policy=self._evolution_policy,
                )
                if not decision["allowed"]:
                    self._remember_candidate(candidate, ts, "policy_blocked", decision["reason"], 0.0)
                    log.info(f"Signal from {candidate.strategy.value} ignored — {decision['reason']}")
                    continue
                if not panic_decision["allowed"]:
                    self._remember_candidate(candidate, ts, "news_panic_blocked", panic_decision["reason"], 0.0)
                    log.warning("Signal from %s ignored — %s", candidate.strategy.value, panic_decision["reason"])
                    continue
                eligible.append((candidate, decision))

            if not eligible:
                continue

            signal = self.agg.choose_best([item[0] for item in eligible])
            chosen_decision = next(item[1] for item in eligible if item[0] is signal)
            for candidate, candidate_decision in eligible:
                if candidate is not signal:
                    self._remember_candidate(
                        candidate, ts, "not_selected",
                        f"Higher-ranked eligible candidate: {signal.strategy.value}",
                        candidate_decision.get("size_multiplier", 1.0),
                    )

            size_multiplier = chosen_decision.get("size_multiplier", 1.0) * panic_decision.get("size_multiplier", 1.0)
            signal._evolution_size_multiplier = size_multiplier
            signal.reason += f" [{chosen_decision['reason']}; {panic_decision['reason']}]"

            can_open, reason = self.rm.can_open()
            if not can_open:
                self._remember_candidate(signal, ts, "risk_blocked", reason, size_multiplier)
                continue
            if sym in self.rm.state.positions:
                self._remember_candidate(signal, ts, "position_blocked", "Position already open", size_multiplier)
                continue
            if signal.confidence < 0.5:
                self._remember_candidate(signal, ts, "confidence_blocked", "Confidence below engine floor", size_multiplier)
                continue

            if signal:
                atr_val = ind_atr[idx]
                # The signal was priced on the last closed bar; the order fills
                # near the live price. Skip it if the market has already moved
                # through the stop or the first target, otherwise book at the
                # live price and size on it.
                if not self._entry_still_valid(signal, current_price):
                    self._remember_candidate(signal, ts, "price_moved",
                                             f"Live price {round_price(current_price):g} already past stop or target",
                                             size_multiplier)
                    continue
                qty = self.rm.calculate_quantity(current_price, signal.confidence, atr_val,
                                                 stop_loss=signal.stop_loss, size_multiplier=size_multiplier)
                if qty <= 0:
                    self._remember_candidate(signal, ts, "size_blocked", "Calculated quantity was zero", size_multiplier)
                    continue

                if cfg.TRIBUNAL_ENABLED:
                    verdict = self._convene_tribunal(signal, qty, sd, atr_val, ts)
                    if verdict["verdict"] == trade_tribunal.VETO:
                        # The VETO[desks] prefix lets the ghost ledger grade each desk on its own.
                        desks = ",".join(v["desk"] for v in verdict["votes"] if v["vote"] == trade_tribunal.VETO)
                        self._remember_candidate(signal, ts, "tribunal_vetoed",
                                                 f"VETO[{desks}] {verdict['summary']}", 0.0)
                        log.info("Tribunal vetoed %s %s — %s", signal.side.value, sym, verdict["summary"])
                        continue
                    size_multiplier *= verdict["size_multiplier"]
                    # Re-size through the risk caps rather than scaling qty after them.
                    qty = self.rm.calculate_quantity(current_price, signal.confidence, atr_val,
                                                     stop_loss=signal.stop_loss, size_multiplier=size_multiplier)
                    if qty <= 0:
                        self._remember_candidate(signal, ts, "tribunal_vetoed",
                                                 "VETO[floor] Tribunal size cut left zero quantity", 0.0)
                        continue

                entry_price = current_price
                if self.trading_mode == "live":
                    fill = self._place_live_order(signal, qty, current_price)
                    if fill is None:
                        self._remember_candidate(signal, ts, "broker_failed", "Live entry not filled or not protected",
                                                 size_multiplier)
                        continue
                    qty, entry_price = int(fill["qty"]), float(fill["price"])

                self.rm.open_position(signal, qty, entry_price=entry_price)
                if self.trading_mode == "live":
                    self.rm.state.positions[sym]["broker"] = {
                        "entry_order_id": fill["entry_order_id"], "sl_order_id": fill["sl_order_id"]}
                    self.rm.save()
                self._remember_candidate(signal, ts, "taken",
                                         "Opened at the broker" if self.trading_mode == "live"
                                         else "Opened in paper portfolio", size_multiplier)
                self._log_signal(ts, signal, qty)

    @staticmethod
    def _entry_still_valid(signal, price) -> bool:
        if not isinstance(price, (int, float)) or not price > 0:
            return False
        if signal.side == Side.LONG:
            return signal.stop_loss < price < signal.target_1
        return signal.target_1 < price < signal.stop_loss

    def _convene_tribunal(self, signal, qty: int, data: dict, atr_val: float, ts: str) -> dict:
        timestamps = data.get("timestamps") or []
        session_open = None
        if timestamps:
            day = str(timestamps[-1])[:10]
            first = next((i for i, t in enumerate(timestamps) if str(t)[:10] == day), None)
            opens = data.get("opens")
            if first is not None and opens is not None and len(opens) > first:
                session_open = float(opens[first])
        verdict = trade_tribunal.convene(
            signal, qty, data["closes"], data["volumes"], float(atr_val),
            open_positions=self.rm.state.positions,
            price_history={s: closed_bar_view(d)["closes"] for s, d in self._current_data.items()},
            session_open=session_open,
        )
        verdict["timestamp"] = ts
        verdict["proposed_qty"] = qty
        self._tribunal_log.append(verdict)
        if len(self._tribunal_log) > 100:
            self._tribunal_log = self._tribunal_log[-100:]
        return verdict

    def get_tribunal(self) -> list:
        """Recent tribunal verdicts, newest first."""
        return list(reversed(self._tribunal_log))

    def _log_signal(self, ts: str, signal, qty: int):
        """Log a new trade entry."""
        side = "LONG" if signal.side == Side.LONG else "SHORT"
        entry = {
            "timestamp": ts,
            "action": "ENTRY",
            "symbol": signal.symbol,
            "side": side,
            "strategy": signal.strategy.value,
            "price": signal.entry_price,
            "quantity": qty,
            "stop_loss": signal.stop_loss,
            "target_1": signal.target_1,
            "target_2": signal.target_2,
            "confidence": signal.confidence,
            "reason": signal.reason,
        }
        self._signal_log.append(entry)
        if len(self._signal_log) > 100:
            self._signal_log = self._signal_log[-100:]

        log.info(f"  {side} {signal.symbol:12s} @ {signal.entry_price:>8.2f} "
                 f"x{qty} | SL={price_text(signal.stop_loss)} T1={price_text(signal.target_1)} "
                 f"T2={price_text(signal.target_2)} | conf={signal.confidence:.2f}")
        log.info(f"    {signal.reason}")

    def _log_trade(self, ts: str, symbol: str, result: dict, action: str):
        """Log a trade exit."""
        pnl = result.get("pnl", 0)
        marker = "+" if pnl > 0 else ""
        entry = {
            "timestamp": ts,
            "action": action,
            "symbol": symbol,
            "pnl": pnl,
            "reason": result.get("reason", ""),
            "strategy": result.get("strategy", ""),
        }
        self._signal_log.append(entry)
        if len(self._signal_log) > 100:
            self._signal_log = self._signal_log[-100:]

        log.info(f"  EXIT  {symbol:12s} | PnL: {marker}INR {pnl:>8.2f} | "
                 f"{result.get('reason', '')}")

    # ── Dashboard API Helpers ──
    def get_status(self) -> dict:
        """Get current portfolio status for dashboard."""
        stats = self.rm.get_stats()
        stats["last_update"] = self._last_update
        stats["market_open"] = any_market_open(self.symbols)
        stats["minutes_to_close"] = minutes_to_close_for(MarketType.NSE)
        stats["timeframe"] = self.timeframe
        stats["symbols"] = self.symbols
        stats["trading_mode"] = self.trading_mode
        stats["disabled_strategies"] = list(self._disabled_strategies)
        stats["evolution_policy"] = {
            "enabled": bool(self._evolution_policy.get("enabled")),
            "paper_only": self._evolution_policy.get("paper_only", True),
            "strategies": len(self._evolution_policy.get("strategies", {})),
        }
        stats["news_panic_sentinel"] = self.panic_sentinel.snapshot()
        stats["open_markets"] = {
            mt.value: is_market_open_for(mt)
            for mt in MarketType
        }

        # Current prices for open positions
        positions = []
        for sym, pos in self.rm.state.positions.items():
            current = self._current_data.get(sym, {}).get("last_price", pos["entry_price"])
            if pos["side"] == "LONG":
                unrealized = (current - pos["entry_price"]) * pos["quantity"]
            else:
                unrealized = (pos["entry_price"] - current) * pos["quantity"]
            positions.append({
                **pos,
                "current_price": current,
                "unrealized_pnl": round(unrealized, 2),
            })
        stats["positions"] = positions
        return stats

    def add_symbol(self, symbol: str) -> dict:
        """Dynamically add a symbol to the watchlist at runtime."""
        sym = symbol.strip().upper()
        if sym in self.symbols:
            return {"ok": False, "error": f"{sym} already in watchlist"}
        self.symbols.append(sym)
        # fetcher.symbols is the same list object — no second append needed
        self.agg.reset_day(sym)
        log.info(f"Symbol added dynamically: {sym}")
        return {"ok": True, "symbols": self.symbols}

    def remove_symbol(self, symbol: str) -> dict:
        """Dynamically remove a symbol from the watchlist at runtime."""
        sym = symbol.strip().upper()
        if sym not in self.symbols:
            return {"ok": False, "error": f"{sym} not in watchlist"}
        # Force-close any open position first
        if sym in self.rm.state.positions:
            price = self._current_data.get(sym, {}).get("last_price", 0)
            if not price:
                # Removing it anyway would orphan the position: nothing would
                # ever fetch its price again to run stops or the EOD exit.
                return {"ok": False, "error": f"{sym} has an open position and no live price; close it first"}
            self._close_symbols({sym: price})
        self.symbols.remove(sym)
        # fetcher.symbols is the same list object
        self._current_data.pop(sym, None)
        log.info(f"Symbol removed dynamically: {sym}")
        return {"ok": True, "symbols": self.symbols}

    def get_trades(self) -> list:
        """Get trade history."""
        return self.rm.state.trade_history

    def get_signals(self) -> list:
        """Get recent signal log."""
        return list(reversed(self._signal_log))

    def get_equity_curve(self) -> list:
        """Realised capital from the account's first trade to this minute, oldest first."""
        return realised_curve(self.rm.state, self.started_at, datetime.now().replace(second=0, microsecond=0))

    @property
    def equity(self) -> float:
        """Realized capital; the hourly snapshot and metrics read this."""
        return float(self.rm.state.capital)

    @property
    def drawdown_pct(self) -> float:
        peak = self.rm.state.peak_capital
        return (peak - self.rm.state.capital) / peak * 100 if peak > 0 else 0.0
