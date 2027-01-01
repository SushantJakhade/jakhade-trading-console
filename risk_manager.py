"""
Professional Risk & Capital Manager
- Aggressive compounding for small accounts
- Partial profit booking (50% at T1, trail rest)
- Daily loss limits
- Position sizing based on ATR + confidence
"""

import json
import logging
import os
import math
import tempfile
from datetime import datetime, date
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

import config as cfg
from costs import round_trip_charges
from paths import data_path
from risk_analytics import profit_factor
from strategies import Signal

log = logging.getLogger("risk_manager")


@dataclass
class Position:
    symbol: str
    side: str               # "LONG" / "SHORT"
    strategy: str           # Strategy name
    entry_price: float
    quantity: int
    stop_loss: float
    target_1: float
    target_2: float
    confidence: float
    entry_time: str
    partial_booked: bool = False    # T1 hit, 50% booked
    trailing_active: bool = False
    trailing_stop: float = 0.0
    highest_since_entry: float = 0.0
    lowest_since_entry: float = 999999.0
    pnl_realized: float = 0.0      # From partial booking
    initial_quantity: int = 0
    original_stop_loss: float = 0.0


@dataclass
class DayStats:
    date: str = ""
    trades: int = 0
    wins: int = 0
    losses: int = 0
    pnl: float = 0.0
    stopped: bool = False   # Daily loss limit hit
    start_capital: float = 0.0  # Equity at session start; basis for the daily loss limit


@dataclass
class PortfolioState:
    initial_capital: float = cfg.INITIAL_CAPITAL
    capital: float = cfg.INITIAL_CAPITAL
    peak_capital: float = cfg.INITIAL_CAPITAL
    total_pnl: float = 0.0
    total_trades: int = 0
    total_wins: int = 0
    total_losses: int = 0
    positions: dict = field(default_factory=dict)
    trade_history: list = field(default_factory=list)
    day_stats: dict = field(default_factory=dict)  # Serialized DayStats
    compound_level: int = 0
    max_drawdown_pct: float = 0.0   # Worst peak-to-trough seen, not just current
    total_charges: float = 0.0      # Cumulative fees + slippage deducted


class RiskManager:

    LIMIT_NAMES = ("RISK_PER_TRADE_PCT", "MAX_POSITION_PCT", "MAX_OPEN_TRADES")

    def __init__(self, initial_capital: float = cfg.INITIAL_CAPITAL,
                 state_file: str | None = data_path("portfolio_state.json"),
                 limits: dict | None = None):
        # Per-instance overrides of the config limits above, so a research run
        # can use other limits without changing settings the engine shares.
        unknown = set(limits or {}) - set(self.LIMIT_NAMES)
        if unknown:
            raise ValueError(f"Unknown risk limits: {sorted(unknown)}")
        self._limits = dict(limits or {})
        # Simulations set this to the bar being processed so trade logs carry
        # market time; live and paper runs leave it None and use the clock.
        self.bar_time = None
        # Called as on_event(name, details) when a trade opens or closes and when
        # the daily loss limit trips. The dashboard points it at the alert bell.
        self.on_event = None
        self.state_file = state_file
        self.state = self._load(initial_capital)
        saved_day = self.state.day_stats
        self._today = DayStats(**{k: v for k, v in saved_day.items()
                                 if k in DayStats.__dataclass_fields__})

    def _load(self, cap: float) -> PortfolioState:
        if self.state_file is not None and os.path.exists(self.state_file):
            try:
                with open(self.state_file) as f:
                    d = json.load(f)
                return PortfolioState(**{k: v for k, v in d.items()
                                         if k in PortfolioState.__dataclass_fields__})
            except (OSError, ValueError, TypeError) as exc:
                raise RuntimeError("Cannot restore portfolio state; refusing to reset capital") from exc
        return PortfolioState(initial_capital=cap, capital=cap, peak_capital=cap)

    def _now_iso(self) -> str:
        return str(self.bar_time) if self.bar_time is not None else datetime.now().isoformat()

    def save(self):
        self.state.day_stats = asdict(self._today)
        if self.state_file is None:
            return
        directory = os.path.dirname(os.path.abspath(self.state_file))
        fd, temporary = tempfile.mkstemp(prefix=".portfolio-", dir=directory)
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(asdict(self.state), f, indent=2, default=str, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, self.state_file)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _tell(self, event: str, details: dict):
        if self.on_event is None:
            return
        try:
            self.on_event(event, details)
        except Exception:
            log.exception("Could not report %s", event)      # reporting never blocks trading

    # ── Day Management ──
    def new_day(self, date_str: str = ""):
        dt = date_str or date.today().isoformat()
        if self._today.date == dt:
            return
        self._today = DayStats(date=dt, start_capital=self.state.capital)

    def is_day_stopped(self) -> bool:
        return self._today.stopped

    # ── Position Sizing ──
    def calculate_quantity(self, price: float, confidence: float,
                           atr_value: float = 0, stop_loss: float | None = None,
                           size_multiplier: float = 1.0) -> int:
        """
        Risk-based position sizing with confidence scaling.
        When the signal's stop is known, size so that a stop-out loses the
        intended risk amount; otherwise fall back to an ATR/percent estimate.
        size_multiplier (evolution policy, news sentinel) scales the risk before
        the MAX_EFFECTIVE_RISK_PCT and MAX_POSITION_PCT caps, so no multiplier
        can push a stop-out past them.
        """
        if (not all(math.isfinite(v) for v in (price, confidence, atr_value, self.state.capital,
                                                size_multiplier))
                or price <= 0 or self.state.capital <= 0 or not 0 <= confidence <= 1
                or atr_value < 0 or size_multiplier < 0):
            return 0
        if stop_loss is not None and (not math.isfinite(stop_loss) or stop_loss <= 0):
            return 0
        # Base risk amount
        risk_pct = self._limit("RISK_PER_TRADE_PCT")

        # Compound scaling
        self._update_compound_level()
        scale = cfg.COMPOUND_MULTIPLIER ** self.state.compound_level

        risk_amount = self.state.capital * risk_pct * scale

        # Confidence adjustment (0.6x to 1.4x)
        risk_amount *= (0.6 + confidence * 0.8)
        risk_amount *= size_multiplier
        risk_amount = min(risk_amount, self.state.capital * cfg.MAX_EFFECTIVE_RISK_PCT)

        if stop_loss is not None and stop_loss != price:
            # The real loss on a stop-out is the distance to the signal's stop.
            # Floor at 0.2% so a pathological tight stop cannot explode size.
            stop_distance = max(abs(price - stop_loss), price * 0.002)
        elif atr_value > 0:
            stop_distance = max(atr_value * 1.5, price * 0.015)
        else:
            stop_distance = price * 0.02

        # Position value
        position_value = risk_amount / (stop_distance / price)

        # Cap at max position
        max_val = self.state.capital * self._limit("MAX_POSITION_PCT")
        position_value = min(position_value, max_val)

        qty = int(position_value / price)
        return max(0, qty)

    def _limit(self, name: str):
        return getattr(self, "_limits", {}).get(name, getattr(cfg, name))

    def _update_compound_level(self):
        if not cfg.COMPOUNDING:
            self.state.compound_level = 0
            return
        profit_pct = (self.state.capital - self.state.initial_capital) / self.state.initial_capital
        if profit_pct > 0:
            self.state.compound_level = int(profit_pct / cfg.PROFIT_COMPOUND_STEP)
        else:
            self.state.compound_level = 0

    # ── Trade Execution ──
    def can_open(self) -> tuple[bool, str]:
        if self._today.stopped:
            return False, "Daily loss limit reached"
        if len(self.state.positions) >= self._limit("MAX_OPEN_TRADES"):
            return False, f"Max {self._limit('MAX_OPEN_TRADES')} positions open"
        if self.state.capital < self.state.initial_capital * 0.3:
            return False, "Capital too low"
        return True, "OK"

    def open_position(self, signal: Signal, quantity: int, entry_price: float | None = None) -> Position:
        """Book a position. entry_price is the price actually paid (live price or
        broker fill); it defaults to the signal's price."""
        if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity <= 0:
            raise ValueError("Position quantity must be a positive integer")
        if signal.symbol in self.state.positions:
            raise ValueError("Position already exists for this symbol")
        entry = signal.entry_price if entry_price is None else float(entry_price)
        if not math.isfinite(entry) or entry <= 0:
            raise ValueError("Entry price must be a positive number")
        pos = Position(
            symbol=signal.symbol,
            side=signal.side.value,
            strategy=signal.strategy.value,
            entry_price=entry,
            quantity=quantity,
            stop_loss=signal.stop_loss,
            target_1=signal.target_1,
            target_2=signal.target_2,
            confidence=signal.confidence,
            entry_time=self._now_iso(),
            highest_since_entry=entry,
            lowest_since_entry=entry,
            initial_quantity=quantity,
            original_stop_loss=signal.stop_loss,
        )
        self.state.positions[signal.symbol] = asdict(pos)
        self.save()
        self._tell("opened", asdict(pos))
        return pos

    def update_position(self, symbol: str, current_price: float) -> Optional[dict]:
        """
        Update position with current price. Check all exit conditions.
        Returns action dict if exit triggered, else None.
        """
        if symbol not in self.state.positions:
            return None
        # A missing or zero tick from the data feed is not a price anyone can
        # trade at; acting on it would book a total loss.
        try:
            current_price = float(current_price)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(current_price) or current_price <= 0:
            return None

        pos = self.state.positions[symbol]
        side = pos["side"]
        entry = pos["entry_price"]

        # Track extremes
        if current_price > pos["highest_since_entry"]:
            pos["highest_since_entry"] = current_price
        if current_price < pos["lowest_since_entry"]:
            pos["lowest_since_entry"] = current_price

        if side == "LONG":
            unrealized_pct = (current_price - entry) / entry

            # ── STOP LOSS ──
            if current_price <= pos["stop_loss"]:
                return self._close(symbol, current_price, "STOP_LOSS")

            # ── TARGET 1: Partial booking ──
            if not pos["partial_booked"] and current_price >= pos["target_1"]:
                return self._partial_book(symbol, current_price)

            # ── TARGET 2: Full exit ──
            if current_price >= pos["target_2"]:
                return self._close(symbol, current_price, "TARGET_2")

            # ── TRAILING STOP ──
            if unrealized_pct >= cfg.TRAILING_STOP_ACTIVATE_PCT:
                pos["trailing_active"] = True
                new_trail = pos["highest_since_entry"] * (1 - cfg.TRAILING_STOP_DISTANCE_PCT)
                if new_trail > pos.get("trailing_stop", 0):
                    pos["trailing_stop"] = new_trail

            if pos["trailing_active"] and current_price <= pos.get("trailing_stop", 0):
                return self._close(symbol, current_price, "TRAILING_STOP")

        else:  # SHORT
            unrealized_pct = (entry - current_price) / entry

            if current_price >= pos["stop_loss"]:
                return self._close(symbol, current_price, "STOP_LOSS")

            if not pos["partial_booked"] and current_price <= pos["target_1"]:
                return self._partial_book(symbol, current_price)

            if current_price <= pos["target_2"]:
                return self._close(symbol, current_price, "TARGET_2")

            if unrealized_pct >= cfg.TRAILING_STOP_ACTIVATE_PCT:
                pos["trailing_active"] = True
                new_trail = pos["lowest_since_entry"] * (1 + cfg.TRAILING_STOP_DISTANCE_PCT)
                if pos.get("trailing_stop", 999999) == 0 or new_trail < pos.get("trailing_stop", 999999):
                    pos["trailing_stop"] = new_trail

            if pos["trailing_active"] and pos.get("trailing_stop", 0) > 0 and current_price >= pos["trailing_stop"]:
                return self._close(symbol, current_price, "TRAILING_STOP")

        return None

    def _partial_book(self, symbol: str, price: float) -> dict:
        """Book 50% at Target 1, move SL to entry (break-even)."""
        pos = self.state.positions[symbol]
        entry = pos["entry_price"]
        total_qty = pos["quantity"]
        book_qty = max(1, int(total_qty * cfg.PARTIAL_BOOK_AT_TARGET_1))
        if book_qty >= total_qty:
            # A 1-lot position cannot be split; booking "half" would leave a
            # zero-quantity ghost position that later closes as a 0-P&L trade.
            return self._close(symbol, price, "TARGET_1")

        if pos["side"] == "LONG":
            partial_pnl = (price - entry) * book_qty
        else:
            partial_pnl = (entry - price) * book_qty
        charges = round_trip_charges(entry, price, book_qty, pos["side"])
        partial_pnl -= charges
        self.state.total_charges += charges

        # Update position
        pos["partial_booked"] = True
        pos["quantity"] = total_qty - book_qty
        pos["stop_loss"] = entry  # Move SL to breakeven
        pos["pnl_realized"] = partial_pnl
        pos["partial_time"] = self._now_iso()

        # Update capital with partial profit
        self.state.capital += partial_pnl
        self.state.total_pnl += partial_pnl
        self._today.pnl += partial_pnl
        self._mark_equity()

        self.save()

        result = {
            "action": "PARTIAL_BOOK",
            "symbol": symbol,
            "price": price,
            "quantity_booked": book_qty,
            "quantity_remaining": pos["quantity"],
            "new_stop_loss": pos["stop_loss"],
            "pnl": round(partial_pnl, 2),
            "reason": "Target 1 hit - 50% booked, SL moved to breakeven",
        }
        self._tell("part_closed", result)
        return result

    def _close(self, symbol: str, price: float, reason: str) -> dict:
        """Full position close."""
        pos = self.state.positions[symbol]
        entry = pos["entry_price"]
        qty = pos["quantity"]

        if pos["side"] == "LONG":
            pnl = (price - entry) * qty
        else:
            pnl = (entry - price) * qty
        charges = round_trip_charges(entry, price, qty, pos["side"])
        pnl -= charges
        self.state.total_charges += charges

        # Add previously realized partial P&L
        total_pnl = pnl + pos.get("pnl_realized", 0)

        self.state.capital += pnl
        self.state.total_pnl += pnl
        self.state.total_trades += 1
        self._today.trades += 1
        self._today.pnl += pnl

        if total_pnl > 0:
            self.state.total_wins += 1
            self._today.wins += 1
        else:
            self.state.total_losses += 1
            self._today.losses += 1

        was_stopped = self._today.stopped
        self._mark_equity()

        # Record trade
        trade = {
            "symbol": symbol, "side": pos["side"], "strategy": pos["strategy"],
            "entry": entry, "exit": price,
            "quantity": pos.get("initial_quantity") or qty,
            "pnl": round(total_pnl, 2), "reason": reason,
            "confidence": pos["confidence"],
            "stop_loss": pos.get("original_stop_loss") or pos.get("stop_loss"),
            "target_1": pos.get("target_1"),
            "target_2": pos.get("target_2"),
            "entry_time": pos.get("entry_time"),
            "exit_time": self._now_iso(),
            "highest_since_entry": pos.get("highest_since_entry"),
            "lowest_since_entry": pos.get("lowest_since_entry"),
            "partial_pnl": round(pos.get("pnl_realized", 0), 2),
        }
        if pos.get("partial_time"):
            trade["partial_time"] = pos["partial_time"]
        self.state.trade_history.append(trade)

        del self.state.positions[symbol]
        self.save()

        result = {
            "action": "CLOSE", "symbol": symbol, "price": price,
            "pnl": round(total_pnl, 2), "reason": reason,
            "strategy": pos["strategy"],
        }
        self._tell("closed", result)
        if self._today.stopped and not was_stopped:
            self._tell("day_stopped", {"pnl": round(self._today.pnl, 2)})
        return result

    def _mark_equity(self):
        """Update peak, worst drawdown and the daily loss switch after any realization."""
        if self.state.capital > self.state.peak_capital:
            self.state.peak_capital = self.state.capital
        if self.state.peak_capital > 0:
            dd = (self.state.peak_capital - self.state.capital) / self.state.peak_capital * 100
            self.state.max_drawdown_pct = max(self.state.max_drawdown_pct, dd)
        # Limit is a fraction of equity at session start, not of already-reduced equity.
        basis = self._today.start_capital or (self.state.capital - self._today.pnl)
        if self._today.pnl < -(basis * cfg.MAX_DAILY_LOSS_PCT):
            self._today.stopped = True

    def force_close_all(self, prices: dict) -> list:
        """Force close all positions (EOD)."""
        results = []
        for sym in list(self.state.positions.keys()):
            price = prices.get(sym)
            if isinstance(price, (int, float)) and math.isfinite(price) and price > 0:
                r = self._close(sym, float(price), "EOD_EXIT")
                results.append(r)
        return results

    # ── Stats ──
    def get_stats(self) -> dict:
        total = self.state.total_trades
        win_rate = (self.state.total_wins / total * 100) if total > 0 else 0
        current_dd = ((self.state.peak_capital - self.state.capital) /
                      self.state.peak_capital * 100) if self.state.peak_capital > 0 else 0
        dd = max(current_dd, self.state.max_drawdown_pct)
        ret = ((self.state.capital - self.state.initial_capital) /
               self.state.initial_capital * 100)

        winners = [t["pnl"] for t in self.state.trade_history if t["pnl"] > 0]
        losers = [abs(t["pnl"]) for t in self.state.trade_history if t["pnl"] < 0]

        # Avg win / avg loss
        avg_win = np.mean(winners) if winners else 0
        avg_loss = np.mean(losers) if losers else 0

        # Max consecutive wins/losses
        max_consec_win = max_consec_loss = consec_win = consec_loss = 0
        for t in self.state.trade_history:
            if t["pnl"] > 0:
                consec_win += 1
                consec_loss = 0
                max_consec_win = max(max_consec_win, consec_win)
            else:
                consec_loss += 1
                consec_win = 0
                max_consec_loss = max(max_consec_loss, consec_loss)

        return {
            "initial_capital": self.state.initial_capital,
            "current_capital": round(self.state.capital, 2),
            "total_pnl": round(self.state.total_pnl, 2),
            "total_return_pct": round(ret, 2),
            "total_trades": total,
            "wins": self.state.total_wins,
            "losses": self.state.total_losses,
            "win_rate_pct": round(win_rate, 2),
            "profit_factor": profit_factor(sum(winners), sum(losers)),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "max_drawdown_pct": round(dd, 2),
            "current_drawdown_pct": round(current_dd, 2),
            "total_charges": round(self.state.total_charges, 2),
            "max_consecutive_wins": max_consec_win,
            "max_consecutive_losses": max_consec_loss,
            "compound_level": self.state.compound_level,
            "open_positions": len(self.state.positions),
        }


