"""
Professional Multi-Strategy Trading Engine
8 Strategies with confluence scoring:
  1. ORB (Opening Range Breakout) - Trend captures
  2. VWAP + SuperTrend - Institutional flow following
  3. RSI Divergence + Momentum - Reversal catches
  4. Bollinger Band Squeeze - Volatility breakout
  5. MACD Crossover - Trend momentum
  6. Mean Reversion - Oversold/overbought reversals
  7. Scalping - Quick EMA crossover trades
  8. Momentum Breakout - ADX + volume surge
"""

import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from indicators import (price_text, round_price, volume_ratio, ema, detect_rsi_divergence, atr, bollinger_bands, macd,
                        stochastic, adx)
import config as cfg


class Side(Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class StrategyName(Enum):
    ORB = "ORB"
    VWAP_SUPERTREND = "VWAP_ST"
    RSI_MOMENTUM = "RSI_MOM"
    BB_SQUEEZE = "BB_SQZ"
    MACD_CROSS = "MACD_X"
    MEAN_REVERSION = "MEAN_REV"
    SCALPING = "SCALP"
    MOMENTUM_BREAKOUT = "MOM_BRK"
    SJ_ALGO = "SJ_ALGO"


@dataclass
class Signal:
    strategy: StrategyName
    side: Side
    symbol: str
    entry_price: float
    stop_loss: float
    target_1: float
    target_2: float
    confidence: float       # 0-1 (higher = stronger signal)
    reason: str
    candle_index: int = 0


# ═══════════════════════════════════════════════════════════
# STRATEGY 1: OPENING RANGE BREAKOUT (ORB)
# ═══════════════════════════════════════════════════════════
class ORBStrategy:
    """
    The first 15 minutes define the range.
    Breakout above high = LONG, below low = SHORT.
    Requires volume confirmation (RVOL > 1.2).
    """

    def __init__(self, bar_minutes: int = 5):
        self.bar_minutes = bar_minutes   # the settings are in minutes; bars may be 5, 15, 30 or 60 long
        self.orb_high = {}      # {symbol: high}
        self.orb_low = {}       # {symbol: low}
        self.orb_set = {}       # {symbol: True/False}
        self.orb_traded = {}    # {symbol: True/False} - one ORB per day

    def reset_day(self, symbol: str):
        self.orb_high[symbol] = -np.inf
        self.orb_low[symbol] = np.inf
        self.orb_set[symbol] = False
        self.orb_traded[symbol] = False

    def update(self, symbol: str, candle_in_day: int, high: float, low: float,
               close: float, volume: float, avg_volume: float, idx: int) -> Optional[Signal]:

        # During ORB period: 3 candles of 5 min, 1 of 15 min. A longer bar cannot be split.
        orb_candles = max(1, cfg.ORB_PERIOD_MINUTES // self.bar_minutes)
        if candle_in_day < orb_candles:
            if symbol not in self.orb_high or self.orb_high[symbol] == -np.inf:
                self.orb_high[symbol] = high
                self.orb_low[symbol] = low
            else:
                self.orb_high[symbol] = max(self.orb_high[symbol], high)
                self.orb_low[symbol] = min(self.orb_low[symbol], low)
            return None

        # Mark ORB as set
        if not self.orb_set.get(symbol, False):
            self.orb_set[symbol] = True

        # Don't trade ORB after max time
        max_candles = cfg.ORB_MAX_ENTRY_TIME_MINUTES // self.bar_minutes
        if candle_in_day > max_candles:
            return None

        # Already traded ORB today?
        if self.orb_traded.get(symbol, False):
            return None

        orb_h = self.orb_high.get(symbol, 0)
        orb_l = self.orb_low.get(symbol, 0)
        if orb_h <= 0 or orb_l <= 0:
            return None

        orb_range = orb_h - orb_l
        buffer = close * cfg.ORB_BUFFER_PCT
        rvol = volume / avg_volume if avg_volume > 0 else 1.0

        # ── LONG BREAKOUT ──
        if close > orb_h + buffer and rvol >= cfg.ORB_VOLUME_MULTIPLIER:
            self.orb_traded[symbol] = True
            sl = close * (1 - cfg.ORB_STOP_LOSS_PCT)
            t1 = close * (1 + cfg.ORB_TARGET_1_PCT)
            t2 = close * (1 + cfg.ORB_TARGET_2_PCT)

            # Confidence based on: breakout strength + volume + range size
            breakout_strength = (close - orb_h) / orb_range if orb_range > 0 else 0
            confidence = min(1.0, 0.55 + breakout_strength * 0.2 + min(rvol / 3, 0.25))

            return Signal(
                strategy=StrategyName.ORB, side=Side.LONG, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"ORB Breakout UP (range={price_text(orb_l)}-{price_text(orb_h)}, RVOL={rvol:.1f})"
            )

        # ── SHORT BREAKDOWN ──
        if close < orb_l - buffer and rvol >= cfg.ORB_VOLUME_MULTIPLIER:
            self.orb_traded[symbol] = True
            sl = close * (1 + cfg.ORB_STOP_LOSS_PCT)
            t1 = close * (1 - cfg.ORB_TARGET_1_PCT)
            t2 = close * (1 - cfg.ORB_TARGET_2_PCT)

            breakout_strength = (orb_l - close) / orb_range if orb_range > 0 else 0
            confidence = min(1.0, 0.55 + breakout_strength * 0.2 + min(rvol / 3, 0.25))

            return Signal(
                strategy=StrategyName.ORB, side=Side.SHORT, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"ORB Breakdown DN (range={price_text(orb_l)}-{price_text(orb_h)}, RVOL={rvol:.1f})"
            )

        return None


# ═══════════════════════════════════════════════════════════
# STRATEGY 2: VWAP + SUPERTREND CONFLUENCE
# ═══════════════════════════════════════════════════════════
class VWAPSuperTrendStrategy:
    """
    LONG:  Close > VWAP + SuperTrend bullish + RSI 45-70
    SHORT: Close < VWAP + SuperTrend bearish + RSI 30-55
    Requires all 3 conditions (confluence).
    """

    def generate(self, symbol: str, idx: int,
                 close: float, vwap_val: float,
                 st_direction: float, rsi_val: float,
                 prev_st_direction: float) -> Optional[Signal]:

        if vwap_val <= 0:
            return None

        price_vs_vwap = (close - vwap_val) / vwap_val

        # ── LONG: Price above VWAP + SuperTrend flips bullish + RSI in range ──
        if (close > vwap_val
                and price_vs_vwap > cfg.VWAP_DEVIATION_PCT
                and st_direction == 1
                and prev_st_direction == -1  # SuperTrend just flipped bullish
                and cfg.RSI_BUY_MIN < rsi_val < cfg.RSI_BUY_MAX):

            sl = close * (1 - cfg.VST_STOP_LOSS_PCT)
            t1 = close * (1 + cfg.VST_TARGET_1_PCT)
            t2 = close * (1 + cfg.VST_TARGET_2_PCT)

            # Confidence: VWAP distance + RSI sweet spot + trend strength
            vwap_score = min(abs(price_vs_vwap) * 50, 0.2)
            rsi_score = 0.15 if 50 < rsi_val < 60 else 0.05
            confidence = min(1.0, 0.55 + vwap_score + rsi_score)

            return Signal(
                strategy=StrategyName.VWAP_SUPERTREND, side=Side.LONG, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"VWAP+ST Long (VWAP={price_text(vwap_val)}, RSI={rsi_val:.0f}, ST flipped UP)"
            )

        # ── SHORT: Price below VWAP + SuperTrend flips bearish + RSI in range ──
        if (close < vwap_val
                and price_vs_vwap < -cfg.VWAP_DEVIATION_PCT
                and st_direction == -1
                and prev_st_direction == 1  # SuperTrend just flipped bearish
                and cfg.RSI_SELL_MIN < rsi_val < cfg.RSI_SELL_MAX):

            sl = close * (1 + cfg.VST_STOP_LOSS_PCT)
            t1 = close * (1 - cfg.VST_TARGET_1_PCT)
            t2 = close * (1 - cfg.VST_TARGET_2_PCT)

            vwap_score = min(abs(price_vs_vwap) * 50, 0.2)
            rsi_score = 0.15 if 40 < rsi_val < 50 else 0.05
            confidence = min(1.0, 0.55 + vwap_score + rsi_score)

            return Signal(
                strategy=StrategyName.VWAP_SUPERTREND, side=Side.SHORT, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"VWAP+ST Short (VWAP={price_text(vwap_val)}, RSI={rsi_val:.0f}, ST flipped DN)"
            )

        return None


# ═══════════════════════════════════════════════════════════
# STRATEGY 3: RSI DIVERGENCE + EMA MOMENTUM
# ═══════════════════════════════════════════════════════════
class RSIMomentumStrategy:
    """
    Catches reversals using RSI divergence + EMA crossover confirmation.
    Bullish div + EMA fast > slow = LONG
    Bearish div + EMA fast < slow = SHORT
    """

    def generate(self, symbol: str, idx: int,
                 closes: np.ndarray, rsi_vals: np.ndarray,
                 close: float) -> Optional[Signal]:

        if len(closes) < cfg.RSI_DIV_LOOKBACK + 5:
            return None

        bull_div, bear_div = detect_rsi_divergence(
            closes, rsi_vals, cfg.RSI_DIV_LOOKBACK
        )

        ema_fast = ema(closes, cfg.MOMENTUM_EMA_FAST)
        ema_slow = ema(closes, cfg.MOMENTUM_EMA_SLOW)

        if np.isnan(ema_fast[-1]) or np.isnan(ema_slow[-1]):
            return None

        current_rsi = rsi_vals[-1]

        # ── Bullish Divergence + EMA Confirmation ──
        if bull_div and ema_fast[-1] > ema_slow[-1] and current_rsi < cfg.RSI_DIV_OVERSOLD + 15:
            sl = close * (1 - cfg.MOM_STOP_LOSS_PCT)
            t1 = close * (1 + cfg.MOM_TARGET_PCT * 0.5)
            t2 = close * (1 + cfg.MOM_TARGET_PCT)

            confidence = min(1.0, 0.6 + (cfg.RSI_DIV_OVERSOLD + 15 - current_rsi) / 100)

            return Signal(
                strategy=StrategyName.RSI_MOMENTUM, side=Side.LONG, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"RSI Bullish Divergence (RSI={current_rsi:.0f}, EMA up)"
            )

        # ── Bearish Divergence + EMA Confirmation ──
        if bear_div and ema_fast[-1] < ema_slow[-1] and current_rsi > cfg.RSI_DIV_OVERBOUGHT - 15:
            sl = close * (1 + cfg.MOM_STOP_LOSS_PCT)
            t1 = close * (1 - cfg.MOM_TARGET_PCT * 0.5)
            t2 = close * (1 - cfg.MOM_TARGET_PCT)

            confidence = min(1.0, 0.6 + (current_rsi - (cfg.RSI_DIV_OVERBOUGHT - 15)) / 100)

            return Signal(
                strategy=StrategyName.RSI_MOMENTUM, side=Side.SHORT, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"RSI Bearish Divergence (RSI={current_rsi:.0f}, EMA down)"
            )

        return None


# ═══════════════════════════════════════════════════════════
# STRATEGY 4: BOLLINGER BAND SQUEEZE BREAKOUT
# ═══════════════════════════════════════════════════════════
class BBSqueezeStrategy:
    """
    Detects Bollinger Band squeeze (low bandwidth = consolidation).
    When bands expand after squeeze + volume confirms → breakout trade.
    """

    def __init__(self):
        self._squeeze_count = {}  # {symbol: consecutive squeeze candles}

    def reset_day(self, symbol: str):
        self._squeeze_count[symbol] = 0

    def generate(self, symbol: str, idx: int, closes: np.ndarray,
                 highs: np.ndarray, lows: np.ndarray,
                 volumes: np.ndarray) -> Optional[Signal]:
        if len(closes) < cfg.BB_PERIOD + cfg.BB_SQUEEZE_LOOKBACK:
            return None

        bb = bollinger_bands(closes, cfg.BB_PERIOD, cfg.BB_STD_DEV)
        bw = bb.bandwidth[-1]
        prev_bw = bb.bandwidth[-2] if len(bb.bandwidth) > 1 else bw

        if np.isnan(bw) or np.isnan(prev_bw):
            return None

        # Track squeeze duration
        if bw < cfg.BB_SQUEEZE_THRESHOLD:
            self._squeeze_count[symbol] = self._squeeze_count.get(symbol, 0) + 1
        else:
            was_in_squeeze = self._squeeze_count.get(symbol, 0) >= cfg.BB_SQUEEZE_LOOKBACK

            if was_in_squeeze and bw > prev_bw:
                close = closes[-1]
                rvol = volume_ratio(volumes)

                if close > bb.upper[-1] and rvol > 1.1:
                    self._squeeze_count[symbol] = 0
                    sl = close * (1 - cfg.BB_STOP_LOSS_PCT)
                    t1 = close * (1 + cfg.BB_TARGET_1_PCT)
                    t2 = close * (1 + cfg.BB_TARGET_2_PCT)
                    confidence = min(1.0, 0.6 + min(rvol / 4, 0.2) + min(bw * 5, 0.15))
                    return Signal(
                        strategy=StrategyName.BB_SQUEEZE, side=Side.LONG, symbol=symbol,
                        entry_price=close, stop_loss=round_price(sl),
                        target_1=round_price(t1), target_2=round_price(t2),
                        confidence=confidence, candle_index=idx,
                        reason=f"BB Squeeze Breakout UP (BW={bw:.4f}, RVOL={rvol:.1f})"
                    )

                if close < bb.lower[-1] and rvol > 1.1:
                    self._squeeze_count[symbol] = 0
                    sl = close * (1 + cfg.BB_STOP_LOSS_PCT)
                    t1 = close * (1 - cfg.BB_TARGET_1_PCT)
                    t2 = close * (1 - cfg.BB_TARGET_2_PCT)
                    confidence = min(1.0, 0.6 + min(rvol / 4, 0.2) + min(bw * 5, 0.15))
                    return Signal(
                        strategy=StrategyName.BB_SQUEEZE, side=Side.SHORT, symbol=symbol,
                        entry_price=close, stop_loss=round_price(sl),
                        target_1=round_price(t1), target_2=round_price(t2),
                        confidence=confidence, candle_index=idx,
                        reason=f"BB Squeeze Breakdown DN (BW={bw:.4f}, RVOL={rvol:.1f})"
                    )

            self._squeeze_count[symbol] = 0

        return None


# ═══════════════════════════════════════════════════════════
# STRATEGY 5: MACD CROSSOVER + VOLUME
# ═══════════════════════════════════════════════════════════
class MACDCrossoverStrategy:
    """
    Classic MACD cross above signal line = LONG, below = SHORT.
    Requires volume confirmation (RVOL > 1.1).
    """

    def generate(self, symbol: str, idx: int, closes: np.ndarray,
                 volumes: np.ndarray) -> Optional[Signal]:
        if len(closes) < cfg.MACD_SLOW + cfg.MACD_SIGNAL + 5:
            return None

        m = macd(closes, cfg.MACD_FAST, cfg.MACD_SLOW, cfg.MACD_SIGNAL)
        if np.isnan(m.macd_line[-1]) or np.isnan(m.signal_line[-1]):
            return None
        if np.isnan(m.macd_line[-2]) or np.isnan(m.signal_line[-2]):
            return None

        close = closes[-1]
        rvol = volume_ratio(volumes)

        # Bullish crossover: MACD crosses above signal
        if (m.macd_line[-2] <= m.signal_line[-2] and
            m.macd_line[-1] > m.signal_line[-1] and
            rvol >= cfg.MACD_MIN_RVOL):

            sl = close * (1 - cfg.MACD_STOP_LOSS_PCT)
            t1 = close * (1 + cfg.MACD_TARGET_1_PCT)
            t2 = close * (1 + cfg.MACD_TARGET_2_PCT)
            hist_strength = abs(m.histogram[-1]) / close * 1000
            confidence = min(1.0, 0.55 + min(hist_strength, 0.2) + min(rvol / 5, 0.15))
            return Signal(
                strategy=StrategyName.MACD_CROSS, side=Side.LONG, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"MACD Bullish Cross (H={m.histogram[-1]:.2f}, RVOL={rvol:.1f})"
            )

        # Bearish crossover
        if (m.macd_line[-2] >= m.signal_line[-2] and
            m.macd_line[-1] < m.signal_line[-1] and
            rvol >= cfg.MACD_MIN_RVOL):

            sl = close * (1 + cfg.MACD_STOP_LOSS_PCT)
            t1 = close * (1 - cfg.MACD_TARGET_1_PCT)
            t2 = close * (1 - cfg.MACD_TARGET_2_PCT)
            hist_strength = abs(m.histogram[-1]) / close * 1000
            confidence = min(1.0, 0.55 + min(hist_strength, 0.2) + min(rvol / 5, 0.15))
            return Signal(
                strategy=StrategyName.MACD_CROSS, side=Side.SHORT, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"MACD Bearish Cross (H={m.histogram[-1]:.2f}, RVOL={rvol:.1f})"
            )

        return None


# ═══════════════════════════════════════════════════════════
# STRATEGY 6: MEAN REVERSION (Stochastic + Bollinger)
# ═══════════════════════════════════════════════════════════
class MeanReversionStrategy:
    """
    Buy when price is oversold (Stochastic < 20 + below lower BB).
    Sell when overbought (Stochastic > 80 + above upper BB).
    """

    def generate(self, symbol: str, idx: int, closes: np.ndarray,
                 highs: np.ndarray, lows: np.ndarray) -> Optional[Signal]:
        if len(closes) < max(cfg.BB_PERIOD, cfg.MR_STOCH_K) + 5:
            return None

        bb = bollinger_bands(closes, cfg.BB_PERIOD, cfg.BB_STD_DEV)
        stoch = stochastic(highs, lows, closes, cfg.MR_STOCH_K, cfg.MR_STOCH_D)

        if np.isnan(bb.percent_b[-1]):
            return None

        close = closes[-1]
        k_val = stoch.k[-1]
        pb = bb.percent_b[-1]

        # Bullish: Oversold reversal
        if k_val < cfg.MR_OVERSOLD and pb < cfg.MR_BB_PERCENT_B_LOW:
            sl = close * (1 - cfg.MR_STOP_LOSS_PCT)
            t1 = close * (1 + cfg.MR_TARGET_1_PCT)
            t2 = close * (1 + cfg.MR_TARGET_2_PCT)
            confidence = min(1.0, 0.55 + (cfg.MR_OVERSOLD - k_val) / 100 + (0.1 - pb) * 0.5)
            return Signal(
                strategy=StrategyName.MEAN_REVERSION, side=Side.LONG, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"Mean Rev LONG (Stoch={k_val:.0f}, %B={pb:.2f})"
            )

        # Bearish: Overbought reversal
        if k_val > cfg.MR_OVERBOUGHT and pb > cfg.MR_BB_PERCENT_B_HIGH:
            sl = close * (1 + cfg.MR_STOP_LOSS_PCT)
            t1 = close * (1 - cfg.MR_TARGET_1_PCT)
            t2 = close * (1 - cfg.MR_TARGET_2_PCT)
            confidence = min(1.0, 0.55 + (k_val - cfg.MR_OVERBOUGHT) / 100 + (pb - 0.9) * 0.5)
            return Signal(
                strategy=StrategyName.MEAN_REVERSION, side=Side.SHORT, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"Mean Rev SHORT (Stoch={k_val:.0f}, %B={pb:.2f})"
            )

        return None


# ═══════════════════════════════════════════════════════════
# STRATEGY 7: SCALPING (EMA Cross + ATR)
# ═══════════════════════════════════════════════════════════
class ScalpingStrategy:
    """
    Quick EMA(3)/EMA(8) crossover trades confirmed by ATR movement
    and minimum ADX trend strength.
    """

    def generate(self, symbol: str, idx: int, closes: np.ndarray,
                 highs: np.ndarray, lows: np.ndarray) -> Optional[Signal]:
        if len(closes) < 30:
            return None

        ema_f = ema(closes, cfg.SCALP_EMA_FAST)
        ema_s = ema(closes, cfg.SCALP_EMA_SLOW)
        adx_r = adx(highs, lows, closes)
        atr_vals = atr(highs, lows, closes, 14)

        if np.isnan(ema_f[-1]) or np.isnan(ema_s[-1]) or np.isnan(ema_f[-2]) or np.isnan(ema_s[-2]):
            return None

        close = closes[-1]
        adx_val = adx_r.adx[-1]
        atr_val = atr_vals[-1]

        if adx_val < cfg.SCALP_MIN_ADX:
            return None

        move = abs(close - closes[-2])
        if atr_val > 0 and move < cfg.SCALP_ATR_MULTIPLIER * atr_val:
            return None

        # Bullish crossover
        if ema_f[-2] <= ema_s[-2] and ema_f[-1] > ema_s[-1]:
            sl = close * (1 - cfg.SCALP_STOP_LOSS_PCT)
            t1 = close * (1 + cfg.SCALP_TARGET_1_PCT)
            t2 = close * (1 + cfg.SCALP_TARGET_2_PCT)
            confidence = min(1.0, 0.55 + min(adx_val / 100, 0.2) + min(move / (atr_val + 1e-10) * 0.1, 0.15))
            return Signal(
                strategy=StrategyName.SCALPING, side=Side.LONG, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"Scalp LONG (ADX={adx_val:.0f}, EMA cross up)"
            )

        # Bearish crossover
        if ema_f[-2] >= ema_s[-2] and ema_f[-1] < ema_s[-1]:
            sl = close * (1 + cfg.SCALP_STOP_LOSS_PCT)
            t1 = close * (1 - cfg.SCALP_TARGET_1_PCT)
            t2 = close * (1 - cfg.SCALP_TARGET_2_PCT)
            confidence = min(1.0, 0.55 + min(adx_val / 100, 0.2) + min(move / (atr_val + 1e-10) * 0.1, 0.15))
            return Signal(
                strategy=StrategyName.SCALPING, side=Side.SHORT, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"Scalp SHORT (ADX={adx_val:.0f}, EMA cross down)"
            )

        return None


# ═══════════════════════════════════════════════════════════
# STRATEGY 8: MOMENTUM BREAKOUT (ADX + Volume Surge)
# ═══════════════════════════════════════════════════════════
class MomentumBreakoutStrategy:
    """
    Strong trend (ADX > 25) + volume surge (RVOL > 1.5) +
    breakout of N-candle high/low → ride the momentum.
    """

    def generate(self, symbol: str, idx: int, closes: np.ndarray,
                 highs: np.ndarray, lows: np.ndarray,
                 volumes: np.ndarray) -> Optional[Signal]:
        lb = cfg.MBREAK_LOOKBACK
        if len(closes) < lb + 15:
            return None

        adx_r = adx(highs, lows, closes)
        adx_val = adx_r.adx[-1]
        plus_di = adx_r.plus_di[-1]
        minus_di = adx_r.minus_di[-1]

        if adx_val < cfg.MBREAK_ADX_MIN:
            return None

        rvol = volume_ratio(volumes)
        if rvol < cfg.MBREAK_RVOL_MIN:
            return None

        close = closes[-1]
        lookback_high = np.max(highs[-lb - 1:-1])
        lookback_low = np.min(lows[-lb - 1:-1])

        # Bullish breakout: new high + uptrend
        if close > lookback_high and plus_di > minus_di:
            sl = close * (1 - cfg.MBREAK_STOP_LOSS_PCT)
            t1 = close * (1 + cfg.MBREAK_TARGET_1_PCT)
            t2 = close * (1 + cfg.MBREAK_TARGET_2_PCT)
            confidence = min(1.0, 0.6 + min(adx_val / 80, 0.2) + min(rvol / 6, 0.15))
            return Signal(
                strategy=StrategyName.MOMENTUM_BREAKOUT, side=Side.LONG, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"Momentum BRK UP (ADX={adx_val:.0f}, RVOL={rvol:.1f}, {lb}-bar high)"
            )

        # Bearish breakout: new low + downtrend
        if close < lookback_low and minus_di > plus_di:
            sl = close * (1 + cfg.MBREAK_STOP_LOSS_PCT)
            t1 = close * (1 - cfg.MBREAK_TARGET_1_PCT)
            t2 = close * (1 - cfg.MBREAK_TARGET_2_PCT)
            confidence = min(1.0, 0.6 + min(adx_val / 80, 0.2) + min(rvol / 6, 0.15))
            return Signal(
                strategy=StrategyName.MOMENTUM_BREAKOUT, side=Side.SHORT, symbol=symbol,
                entry_price=close, stop_loss=round_price(sl),
                target_1=round_price(t1), target_2=round_price(t2),
                confidence=confidence, candle_index=idx,
                reason=f"Momentum BRK DN (ADX={adx_val:.0f}, RVOL={rvol:.1f}, {lb}-bar low)"
            )

        return None


# ═══════════════════════════════════════════════════════════
# MULTI-STRATEGY SIGNAL AGGREGATOR
# ═══════════════════════════════════════════════════════════
class SignalAggregator:
    """
    Runs all 8 strategies and picks the best signal.
    If multiple strategies agree -> boost confidence.
    """

    def __init__(self, bar_minutes: int = 5):
        self.orb = ORBStrategy(bar_minutes)
        self.vst = VWAPSuperTrendStrategy()
        self.rsimom = RSIMomentumStrategy()
        self.bbsqz = BBSqueezeStrategy()
        self.macdx = MACDCrossoverStrategy()
        self.meanrev = MeanReversionStrategy()
        self.scalp = ScalpingStrategy()
        self.mombrk = MomentumBreakoutStrategy()

    def reset_day(self, symbol: str):
        self.orb.reset_day(symbol)
        self.bbsqz.reset_day(symbol)

    def evaluate_all(self, symbol: str, idx: int, candle_in_day: int,
                     closes: np.ndarray, highs: np.ndarray, lows: np.ndarray,
                     volumes: np.ndarray, vwap_vals: np.ndarray,
                     st_directions: np.ndarray, rsi_vals: np.ndarray) -> list[Signal]:

        close = closes[-1]
        high = highs[-1]
        low = lows[-1]
        vol = volumes[-1]
        avg_vol = np.mean(volumes[max(0, len(volumes)-20):len(volumes)-1]) if len(volumes) > 1 else vol

        signals = []

        # Strategy 1: ORB
        orb_sig = self.orb.update(symbol, candle_in_day, high, low, close, vol, avg_vol, idx)
        if orb_sig:
            signals.append(orb_sig)

        # Strategy 2: VWAP + SuperTrend
        if len(vwap_vals) >= 2 and len(st_directions) >= 2:
            vst_sig = self.vst.generate(
                symbol, idx, close, vwap_vals[-1],
                st_directions[-1], rsi_vals[-1],
                st_directions[-2]
            )
            if vst_sig:
                signals.append(vst_sig)

        # Strategy 3: RSI Momentum
        rsimom_sig = self.rsimom.generate(symbol, idx, closes, rsi_vals, close)
        if rsimom_sig:
            signals.append(rsimom_sig)

        # Strategy 4: Bollinger Band Squeeze
        bbsqz_sig = self.bbsqz.generate(symbol, idx, closes, highs, lows, volumes)
        if bbsqz_sig:
            signals.append(bbsqz_sig)

        # Strategy 5: MACD Crossover
        macdx_sig = self.macdx.generate(symbol, idx, closes, volumes)
        if macdx_sig:
            signals.append(macdx_sig)

        # Strategy 6: Mean Reversion
        meanrev_sig = self.meanrev.generate(symbol, idx, closes, highs, lows)
        if meanrev_sig:
            signals.append(meanrev_sig)

        # Strategy 7: Scalping
        scalp_sig = self.scalp.generate(symbol, idx, closes, highs, lows)
        if scalp_sig:
            signals.append(scalp_sig)

        # Strategy 8: Momentum Breakout
        mombrk_sig = self.mombrk.generate(symbol, idx, closes, highs, lows, volumes)
        if mombrk_sig:
            signals.append(mombrk_sig)

        return signals

    @staticmethod
    def choose_best(signals: list[Signal]) -> Optional[Signal]:
        """Choose the strongest candidate and apply same-direction confluence."""
        if not signals:
            return None

        # Pick best signal
        best = max(signals, key=lambda s: s.confidence)

        # Confluence boost: if multiple strategies agree on direction
        agree_count = sum(1 for s in signals if s.side == best.side)
        if agree_count >= 2:
            best.confidence = min(1.0, best.confidence + 0.10 * (agree_count - 1))
            best.reason += f" [+{agree_count} strategy confluence]"

        return best

    def evaluate(self, symbol: str, idx: int, candle_in_day: int,
                 closes: np.ndarray, highs: np.ndarray, lows: np.ndarray,
                 volumes: np.ndarray, vwap_vals: np.ndarray,
                 st_directions: np.ndarray, rsi_vals: np.ndarray) -> Optional[Signal]:
        """Backward-compatible single-signal evaluation."""
        signals = self.evaluate_all(
            symbol, idx, candle_in_day, closes, highs, lows, volumes,
            vwap_vals, st_directions, rsi_vals,
        )
        return self.choose_best(signals)
