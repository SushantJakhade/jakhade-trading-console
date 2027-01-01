"""
SJ ALGO v1 - Smart Structure Multi-Layer Confluence (RETIRED)
=============================================================
This strategy LOST MONEY after costs on real 15-minute data: 347 trades,
-0.24R each (t = -3.8). sj_swing.py replaced it. Kept as a worked example of a
plausible design that failed testing; the notes below are its original intent.

Designed for small capital (INR 1K-10K) with strict risk management.

3 Trading Modes:
  1. TREND PULLBACK  — Buy dips in confirmed trends (primary, ~60% of trades)
  2. MOMENTUM BREAK  — Ride structure breaks with volume (secondary, ~30%)
  3. EXTREME REVERSAL — Catch extremes with divergence confirm (selective, ~10%)

Key Edges:
  - Market regime detection (only trades when conditions are favorable)
  - Multi-layer confluence scoring (5+ factors must align)
  - Dynamic ATR-based stops & targets (adapts to volatility)
  - Enforced minimum 1:2.5 risk-reward ratio
  - Aggressive compounding with circuit breakers

Author: SJ (Sushant Jakhade)
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

from indicators import (
    round_price, volume_ratio,
    atr, adx, bollinger_bands, stochastic,
    detect_structure_break,
    ema_alignment_score, volume_imbalance, is_pullback_to_ema,
    candle_strength, detect_rsi_divergence,
)
from strategies import Signal, Side, StrategyName
import config as cfg


# ═══════════════════════════════════════════════════════════
# SJ ALGO SIGNAL QUALITY SCORER
# ═══════════════════════════════════════════════════════════
@dataclass
class ConfluenceScore:
    """Tracks individual confluence factors and computes final score."""
    factors: dict           # {factor_name: (score, weight)}
    total: float            # Weighted total confidence
    mode: str               # "trend", "breakout", "reversal"
    details: str            # Human-readable breakdown

    @staticmethod
    def compute(factors: dict, mode: str) -> 'ConfluenceScore':
        weighted_sum = 0.0
        weight_sum = 0.0
        parts = []

        for name, (score, weight) in factors.items():
            weighted_sum += score * weight
            weight_sum += weight
            if score > 0:
                parts.append(f"{name}={score:.2f}")

        total = weighted_sum / weight_sum if weight_sum > 0 else 0.0
        total = max(0.0, min(1.0, total))
        details = f"[{mode.upper()}] " + ", ".join(parts)

        return ConfluenceScore(factors=factors, total=total,
                               mode=mode, details=details)


# ═══════════════════════════════════════════════════════════
# SJ ALGO CORE ENGINE
# ═══════════════════════════════════════════════════════════
class SJAlgo:
    """
    The SJ Algorithm.
    Call evaluate() each candle to get a signal or None.
    """

    def __init__(self):
        self._daily_trades = {}     # {date_str: count}
        self._daily_pnl = {}        # {date_str: float}
        self._current_date = ""

    def reset_day(self, date_str: str = ""):
        self._current_date = date_str
        if date_str not in self._daily_trades:
            self._daily_trades[date_str] = 0
            self._daily_pnl[date_str] = 0.0

    def record_trade_result(self, pnl: float):
        if self._current_date:
            self._daily_pnl[self._current_date] = (
                self._daily_pnl.get(self._current_date, 0) + pnl
            )

    def _can_trade(self, candle_in_day: int, candles_per_day: int,
                   capital: float) -> tuple[bool, str]:
        """Check all pre-trade filters."""
        # Time filter: skip first and last candles
        if candle_in_day < cfg.SJ_SKIP_FIRST_CANDLES:
            return False, "Too early in session"
        if candle_in_day > candles_per_day - cfg.SJ_SKIP_LAST_CANDLES:
            return False, "Too late in session"

        # Daily trade limit
        dt = self._current_date
        if self._daily_trades.get(dt, 0) >= cfg.SJ_MAX_DAILY_TRADES:
            return False, "Daily trade limit reached"

        # Daily loss limit
        daily_loss = self._daily_pnl.get(dt, 0)
        if capital > 0 and daily_loss < -(capital * cfg.SJ_MAX_DAILY_LOSS):
            return False, "Daily loss limit hit"

        return True, "OK"

    def evaluate(self, symbol: str, idx: int, candle_in_day: int,
                 candles_per_day: int, capital: float,
                 opens: np.ndarray, closes: np.ndarray,
                 highs: np.ndarray, lows: np.ndarray,
                 volumes: np.ndarray, vwap_vals: np.ndarray,
                 st_directions: np.ndarray, rsi_vals: np.ndarray) -> Optional[Signal]:
        """
        Main evaluation function. Returns Signal or None.
        Requires at least 60 candles of data.
        """
        if len(closes) < 60:
            return None

        # Pre-trade filters
        can_trade, reason = self._can_trade(candle_in_day, candles_per_day, capital)
        if not can_trade:
            return None

        close = closes[-1]
        atr_vals = atr(highs, lows, closes, 14)
        atr_val = atr_vals[-1]
        if atr_val <= 0 or close <= 0:
            return None

        # ── Compute regime ──
        adx_r = adx(highs, lows, closes)
        adx_val = adx_r.adx[-1]
        plus_di = adx_r.plus_di[-1]
        minus_di = adx_r.minus_di[-1]
        ema_align = ema_alignment_score(closes)

        # ── Compute shared indicators ──
        current_rsi = rsi_vals[-1] if len(rsi_vals) > 0 else 50
        rvol = volume_ratio(volumes)
        vwap_val = vwap_vals[-1] if len(vwap_vals) > 0 else close
        st_dir = st_directions[-1] if len(st_directions) > 0 else 0
        vol_imb = volume_imbalance(closes, volumes, 15)

        # Determine which mode to try based on regime
        signal = None

        if cfg.SJ_MODE == "auto":
            # Try modes in priority order
            if adx_val >= cfg.SJ_ADX_TREND_THRESHOLD and abs(ema_align) >= cfg.SJ_EMA_ALIGNMENT_MIN:
                signal = self._trend_pullback(
                    symbol, idx, close, atr_val, adx_val, plus_di, minus_di,
                    ema_align, current_rsi, rvol, vwap_val, st_dir, vol_imb,
                    opens, closes, highs, lows, volumes, rsi_vals
                )

            if signal is None:
                signal = self._momentum_breakout(
                    symbol, idx, close, atr_val, adx_val, plus_di, minus_di,
                    ema_align, current_rsi, rvol, vwap_val, st_dir, vol_imb,
                    closes, highs, lows, volumes
                )

            if signal is None:
                signal = self._extreme_reversal(
                    symbol, idx, close, atr_val, adx_val,
                    current_rsi, rvol, vol_imb,
                    opens, closes, highs, lows, volumes, rsi_vals
                )

        elif cfg.SJ_MODE == "trend":
            signal = self._trend_pullback(
                symbol, idx, close, atr_val, adx_val, plus_di, minus_di,
                ema_align, current_rsi, rvol, vwap_val, st_dir, vol_imb,
                opens, closes, highs, lows, volumes, rsi_vals
            )
        elif cfg.SJ_MODE == "breakout":
            signal = self._momentum_breakout(
                symbol, idx, close, atr_val, adx_val, plus_di, minus_di,
                ema_align, current_rsi, rvol, vwap_val, st_dir, vol_imb,
                closes, highs, lows, volumes
            )
        elif cfg.SJ_MODE == "reversal":
            signal = self._extreme_reversal(
                symbol, idx, close, atr_val, adx_val,
                current_rsi, rvol, vol_imb,
                opens, closes, highs, lows, volumes, rsi_vals
            )

        if signal:
            self._daily_trades[self._current_date] = (
                self._daily_trades.get(self._current_date, 0) + 1
            )

        return signal

    # ──────────────────────────────────────────────────────
    # MODE 1: TREND PULLBACK
    # Buy the dip in a confirmed uptrend (or sell rally in downtrend)
    # ──────────────────────────────────────────────────────
    def _trend_pullback(self, symbol, idx, close, atr_val, adx_val,
                        plus_di, minus_di, ema_align, rsi_val, rvol,
                        vwap_val, st_dir, vol_imb,
                        opens, closes, highs, lows, volumes,
                        rsi_vals) -> Optional[Signal]:

        # Pullback detection
        is_pb, pb_distance = is_pullback_to_ema(closes, cfg.SJ_PULLBACK_EMA,
                                                 cfg.SJ_PULLBACK_TOLERANCE)
        if not is_pb:
            return None

        # ── LONG PULLBACK ──
        if ema_align > 0 and plus_di > minus_di:
            # Build confluence score
            factors = {}

            # Factor 1: EMA alignment (0-1)
            factors["ema_align"] = (min(ema_align * 1.2, 1.0), 1.0)

            # Factor 2: ADX trend strength
            adx_score = min((adx_val - 15) / 30, 1.0) if adx_val > 15 else 0
            factors["adx"] = (adx_score, 0.8)

            # Factor 3: RSI in sweet spot (not oversold, not overbought)
            rsi_score = 0
            if cfg.SJ_PULLBACK_RSI_MIN < rsi_val < cfg.SJ_PULLBACK_RSI_MAX:
                # Ideal: RSI 45-55 (room to run)
                rsi_center = abs(rsi_val - 50)
                rsi_score = max(0, 1.0 - rsi_center / 20)
            factors["rsi"] = (rsi_score, 0.7)

            # Factor 4: VWAP alignment
            vwap_score = 0.8 if close > vwap_val else 0.2
            factors["vwap"] = (vwap_score, 0.6)

            # Factor 5: SuperTrend confirms
            st_score = 0.9 if st_dir == 1 else 0.1
            factors["supertrend"] = (st_score, 0.7)

            # Factor 6: Volume health
            vol_score = min(rvol / 1.5, 1.0) if rvol >= cfg.SJ_PULLBACK_RVOL_MIN else 0
            factors["volume"] = (vol_score, 0.5)

            # Factor 7: Volume imbalance (buying pressure)
            imb_score = max(0, vol_imb)  # 0-1 for buying pressure
            factors["vol_imbalance"] = (imb_score, 0.4)

            # Factor 8: Candle strength (bullish candle on pullback = confirmation)
            cs = candle_strength(opens, highs, lows, closes)
            cs_score = max(0, cs)  # positive = bullish
            factors["candle"] = (cs_score, 0.5)

            conf = ConfluenceScore.compute(factors, "trend_pullback")

            if conf.total >= cfg.SJ_MIN_CONFIDENCE:
                sl, t1, t2 = self._compute_levels(close, atr_val, Side.LONG)
                return Signal(
                    strategy=StrategyName.SJ_ALGO, side=Side.LONG, symbol=symbol,
                    entry_price=close,
                    stop_loss=round_price(sl),
                    target_1=round_price(t1),
                    target_2=round_price(t2),
                    confidence=conf.total,
                    candle_index=idx,
                    reason=f"SJ Trend-PB LONG {conf.details}"
                )

        # ── SHORT PULLBACK ──
        if ema_align < 0 and minus_di > plus_di:
            factors = {}
            factors["ema_align"] = (min(abs(ema_align) * 1.2, 1.0), 1.0)

            adx_score = min((adx_val - 15) / 30, 1.0) if adx_val > 15 else 0
            factors["adx"] = (adx_score, 0.8)

            rsi_score = 0
            if cfg.SJ_PULLBACK_RSI_MIN < rsi_val < cfg.SJ_PULLBACK_RSI_MAX:
                rsi_center = abs(rsi_val - 50)
                rsi_score = max(0, 1.0 - rsi_center / 20)
            factors["rsi"] = (rsi_score, 0.7)

            vwap_score = 0.8 if close < vwap_val else 0.2
            factors["vwap"] = (vwap_score, 0.6)

            st_score = 0.9 if st_dir == -1 else 0.1
            factors["supertrend"] = (st_score, 0.7)

            vol_score = min(rvol / 1.5, 1.0) if rvol >= cfg.SJ_PULLBACK_RVOL_MIN else 0
            factors["volume"] = (vol_score, 0.5)

            imb_score = max(0, -vol_imb)
            factors["vol_imbalance"] = (imb_score, 0.4)

            cs = candle_strength(opens, highs, lows, closes)
            cs_score = max(0, -cs)
            factors["candle"] = (cs_score, 0.5)

            conf = ConfluenceScore.compute(factors, "trend_pullback")

            if conf.total >= cfg.SJ_MIN_CONFIDENCE:
                sl, t1, t2 = self._compute_levels(close, atr_val, Side.SHORT)
                return Signal(
                    strategy=StrategyName.SJ_ALGO, side=Side.SHORT, symbol=symbol,
                    entry_price=close,
                    stop_loss=round_price(sl),
                    target_1=round_price(t1),
                    target_2=round_price(t2),
                    confidence=conf.total,
                    candle_index=idx,
                    reason=f"SJ Trend-PB SHORT {conf.details}"
                )

        return None

    # ──────────────────────────────────────────────────────
    # MODE 2: MOMENTUM BREAKOUT
    # Ride structure breaks with volume confirmation
    # ──────────────────────────────────────────────────────
    def _momentum_breakout(self, symbol, idx, close, atr_val, adx_val,
                           plus_di, minus_di, ema_align, rsi_val, rvol,
                           vwap_val, st_dir, vol_imb,
                           closes, highs, lows, volumes) -> Optional[Signal]:

        # Need sufficient volume for breakout
        if rvol < cfg.SJ_BREAK_RVOL_MIN:
            return None

        # Detect structure break
        bos_dir, bos_strength = detect_structure_break(
            highs, lows, closes, lookback=5
        )

        if bos_dir == 0 or bos_strength < cfg.SJ_BREAK_STRUCTURE_MIN:
            return None

        # Check N-bar breakout
        lb = cfg.SJ_BREAK_LOOKBACK
        if len(highs) < lb + 5:
            return None

        lookback_high = np.max(highs[-lb - 1:-1])
        lookback_low = np.min(lows[-lb - 1:-1])

        # ── BULLISH BREAKOUT ──
        if bos_dir == 1 and close > lookback_high and plus_di > minus_di:
            factors = {}

            # Structure break strength
            factors["structure"] = (min(bos_strength / 2.0, 1.0), 1.0)

            # Volume surge
            vol_score = min((rvol - 1.0) / 1.5, 1.0)
            factors["volume"] = (vol_score, 0.9)

            # ADX confirmation
            adx_score = min((adx_val - 15) / 25, 1.0) if adx_val >= cfg.SJ_BREAK_ADX_MIN else 0
            factors["adx"] = (adx_score, 0.7)

            # DI spread (trend direction strength)
            di_spread = (plus_di - minus_di) / (plus_di + minus_di + 1e-10)
            factors["di_spread"] = (max(0, di_spread), 0.6)

            # SuperTrend alignment
            st_score = 0.8 if st_dir == 1 else 0.3
            factors["supertrend"] = (st_score, 0.5)

            # RSI not exhausted (under 70 preferred)
            rsi_score = 0.8 if rsi_val < 70 else max(0, 1.0 - (rsi_val - 70) / 15)
            factors["rsi"] = (rsi_score, 0.5)

            # Volume imbalance
            imb_score = max(0, vol_imb)
            factors["vol_imbalance"] = (imb_score, 0.4)

            conf = ConfluenceScore.compute(factors, "momentum_break")

            if conf.total >= cfg.SJ_MIN_CONFIDENCE:
                # Wider stops for breakout (1.8x ATR)
                sl_dist = atr_val * 1.8
                sl_dist = max(close * cfg.SJ_SL_MIN_PCT, min(sl_dist, close * cfg.SJ_SL_MAX_PCT))
                sl = close - sl_dist
                t1 = close + sl_dist * 3.0   # 1:3 R:R at T1
                t2 = close + sl_dist * 5.0   # 1:5 R:R at T2

                return Signal(
                    strategy=StrategyName.SJ_ALGO, side=Side.LONG, symbol=symbol,
                    entry_price=close,
                    stop_loss=round_price(sl),
                    target_1=round_price(t1),
                    target_2=round_price(t2),
                    confidence=conf.total,
                    candle_index=idx,
                    reason=f"SJ Breakout LONG {conf.details}"
                )

        # ── BEARISH BREAKOUT ──
        if bos_dir == -1 and close < lookback_low and minus_di > plus_di:
            factors = {}
            factors["structure"] = (min(bos_strength / 2.0, 1.0), 1.0)

            vol_score = min((rvol - 1.0) / 1.5, 1.0)
            factors["volume"] = (vol_score, 0.9)

            adx_score = min((adx_val - 15) / 25, 1.0) if adx_val >= cfg.SJ_BREAK_ADX_MIN else 0
            factors["adx"] = (adx_score, 0.7)

            di_spread = (minus_di - plus_di) / (plus_di + minus_di + 1e-10)
            factors["di_spread"] = (max(0, di_spread), 0.6)

            st_score = 0.8 if st_dir == -1 else 0.3
            factors["supertrend"] = (st_score, 0.5)

            rsi_score = 0.8 if rsi_val > 30 else max(0, 1.0 - (30 - rsi_val) / 15)
            factors["rsi"] = (rsi_score, 0.5)

            imb_score = max(0, -vol_imb)
            factors["vol_imbalance"] = (imb_score, 0.4)

            conf = ConfluenceScore.compute(factors, "momentum_break")

            if conf.total >= cfg.SJ_MIN_CONFIDENCE:
                sl_dist = atr_val * 1.8
                sl_dist = max(close * cfg.SJ_SL_MIN_PCT, min(sl_dist, close * cfg.SJ_SL_MAX_PCT))
                sl = close + sl_dist
                t1 = close - sl_dist * 3.0
                t2 = close - sl_dist * 5.0

                return Signal(
                    strategy=StrategyName.SJ_ALGO, side=Side.SHORT, symbol=symbol,
                    entry_price=close,
                    stop_loss=round_price(sl),
                    target_1=round_price(t1),
                    target_2=round_price(t2),
                    confidence=conf.total,
                    candle_index=idx,
                    reason=f"SJ Breakout SHORT {conf.details}"
                )

        return None

    # ──────────────────────────────────────────────────────
    # MODE 3: EXTREME REVERSAL
    # Only at absolute extremes with divergence confirmation
    # ──────────────────────────────────────────────────────
    def _extreme_reversal(self, symbol, idx, close, atr_val, adx_val,
                          rsi_val, rvol, vol_imb,
                          opens, closes, highs, lows, volumes,
                          rsi_vals) -> Optional[Signal]:

        if len(closes) < 30:
            return None

        # Get Bollinger Bands and Stochastic
        bb = bollinger_bands(closes, 20, 2.0)
        stoch = stochastic(highs, lows, closes, 14, 3)

        if np.isnan(bb.percent_b[-1]):
            return None

        pb = bb.percent_b[-1]
        k_val = stoch.k[-1]

        # RSI divergence
        bull_div, bear_div = detect_rsi_divergence(closes, rsi_vals, 20)

        # Candle strength
        cs = candle_strength(opens, highs, lows, closes)

        # ── BULLISH REVERSAL (oversold extreme) ──
        if (rsi_val < cfg.SJ_REV_RSI_OVERSOLD
                and k_val < cfg.SJ_REV_STOCH_EXTREME + 15
                and pb < cfg.SJ_REV_BB_BREACH):

            factors = {}

            # RSI extreme
            rsi_score = min((cfg.SJ_REV_RSI_OVERSOLD - rsi_val) / 15 + 0.5, 1.0)
            factors["rsi_extreme"] = (rsi_score, 1.0)

            # Stochastic extreme
            stoch_score = min((20 - k_val) / 20, 1.0) if k_val < 20 else 0
            factors["stochastic"] = (stoch_score, 0.8)

            # Bollinger breach
            bb_score = min(abs(pb) + 0.5, 1.0) if pb < 0 else 0.3
            factors["bollinger"] = (bb_score, 0.7)

            # RSI divergence bonus
            div_score = 0.9 if bull_div else 0.0
            factors["divergence"] = (div_score, 0.8)

            # Bullish candle confirmation
            cs_score = max(0, cs) if cs >= cfg.SJ_REV_CANDLE_MIN else 0
            factors["candle"] = (cs_score, 0.6)

            # Volume spike on reversal
            vol_score = min(rvol / 1.5, 1.0) if rvol > 1.0 else 0.3
            factors["volume"] = (vol_score, 0.5)

            conf = ConfluenceScore.compute(factors, "reversal")

            if conf.total >= cfg.SJ_MIN_CONFIDENCE:
                # Tight stops for reversal
                sl_dist = atr_val * 1.2
                sl_dist = max(close * cfg.SJ_SL_MIN_PCT, min(sl_dist, close * cfg.SJ_SL_MAX_PCT))
                sl = close - sl_dist
                t1 = close + sl_dist * 2.0
                t2 = close + sl_dist * 4.0

                return Signal(
                    strategy=StrategyName.SJ_ALGO, side=Side.LONG, symbol=symbol,
                    entry_price=close,
                    stop_loss=round_price(sl),
                    target_1=round_price(t1),
                    target_2=round_price(t2),
                    confidence=conf.total,
                    candle_index=idx,
                    reason=f"SJ Reversal LONG {conf.details}"
                )

        # ── BEARISH REVERSAL (overbought extreme) ──
        if (rsi_val > cfg.SJ_REV_RSI_OVERBOUGHT
                and k_val > 100 - cfg.SJ_REV_STOCH_EXTREME - 15
                and pb > 1.0 - cfg.SJ_REV_BB_BREACH):

            factors = {}

            rsi_score = min((rsi_val - cfg.SJ_REV_RSI_OVERBOUGHT) / 15 + 0.5, 1.0)
            factors["rsi_extreme"] = (rsi_score, 1.0)

            stoch_score = min((k_val - 80) / 20, 1.0) if k_val > 80 else 0
            factors["stochastic"] = (stoch_score, 0.8)

            bb_score = min(pb - 0.5, 1.0) if pb > 1.0 else 0.3
            factors["bollinger"] = (bb_score, 0.7)

            div_score = 0.9 if bear_div else 0.0
            factors["divergence"] = (div_score, 0.8)

            cs_score = max(0, -cs) if -cs >= cfg.SJ_REV_CANDLE_MIN else 0
            factors["candle"] = (cs_score, 0.6)

            vol_score = min(rvol / 1.5, 1.0) if rvol > 1.0 else 0.3
            factors["volume"] = (vol_score, 0.5)

            conf = ConfluenceScore.compute(factors, "reversal")

            if conf.total >= cfg.SJ_MIN_CONFIDENCE:
                sl_dist = atr_val * 1.2
                sl_dist = max(close * cfg.SJ_SL_MIN_PCT, min(sl_dist, close * cfg.SJ_SL_MAX_PCT))
                sl = close + sl_dist
                t1 = close - sl_dist * 2.0
                t2 = close - sl_dist * 4.0

                return Signal(
                    strategy=StrategyName.SJ_ALGO, side=Side.SHORT, symbol=symbol,
                    entry_price=close,
                    stop_loss=round_price(sl),
                    target_1=round_price(t1),
                    target_2=round_price(t2),
                    confidence=conf.total,
                    candle_index=idx,
                    reason=f"SJ Reversal SHORT {conf.details}"
                )

        return None

    # ──────────────────────────────────────────────────────
    # STOP / TARGET COMPUTATION
    # ──────────────────────────────────────────────────────
    def _compute_levels(self, close: float, atr_val: float,
                        side: Side) -> tuple[float, float, float]:
        """
        Compute dynamic ATR-based stop loss and targets.
        Enforces minimum R:R ratio.
        """
        # Stop loss distance
        sl_dist = atr_val * cfg.SJ_SL_ATR_MULTIPLIER
        # Clamp to min/max
        sl_dist = max(close * cfg.SJ_SL_MIN_PCT,
                      min(sl_dist, close * cfg.SJ_SL_MAX_PCT))

        # Targets based on ATR multiples
        t1_dist = atr_val * cfg.SJ_T1_ATR_MULTIPLIER
        t2_dist = atr_val * cfg.SJ_T2_ATR_MULTIPLIER

        # Enforce minimum R:R
        min_t1 = sl_dist * cfg.SJ_MIN_RR_RATIO
        t1_dist = max(t1_dist, min_t1)
        t2_dist = max(t2_dist, min_t1 * 2)

        if side == Side.LONG:
            sl = close - sl_dist
            t1 = close + t1_dist
            t2 = close + t2_dist
        else:
            sl = close + sl_dist
            t1 = close - t1_dist
            t2 = close - t2_dist

        return sl, t1, t2

    # ──────────────────────────────────────────────────────
    # POSITION SIZING (Kelly-inspired)
    # ──────────────────────────────────────────────────────
    @staticmethod
    def calculate_quantity(capital: float, price: float, stop_loss: float,
                           confidence: float, compound_level: int = 0) -> int:
        """
        ATR-based position sizing with confidence scaling.
        Risk exactly SJ_RISK_PER_TRADE per trade.
        """
        if price <= 0 or capital <= 0:
            return 0

        # Risk amount
        risk_pct = cfg.SJ_RISK_PER_TRADE

        # Compound scaling (capped)
        level = min(compound_level, cfg.SJ_COMPOUND_MAX_LEVEL)
        scale = cfg.SJ_COMPOUND_MULTIPLIER ** level

        risk_amount = capital * risk_pct * scale

        # Confidence adjustment (0.7x to 1.3x)
        risk_amount *= (0.7 + confidence * 0.6)

        # Position size = risk_amount / (distance to stop as fraction of price)
        sl_distance = abs(price - stop_loss)
        if sl_distance <= 0:
            return 0

        position_value = risk_amount / (sl_distance / price)

        # Cap at max position
        max_val = capital * cfg.SJ_MAX_POSITION_PCT
        position_value = min(position_value, max_val)

        qty = int(position_value / price)
        return max(1, qty)
