"""
Trade Tribunal — a multi-desk pre-trade review.

Strategies decide *whether* a setup exists. The tribunal decides whether the
trade is worth taking at the proposed size, the way a trading floor's desks
would argue about it before capital moves. Each desk casts a vote with a
written note:

    APPROVE  — no objection
    REDUCE   — take it smaller (multiplier < 1)
    VETO     — do not take it

Desks
-----
cost         Net-of-charges reward:risk to Target 1. Kills trades whose edge
             is eaten by brokerage, STT, slippage.
noise        Stop distance vs ATR. A stop inside normal bar noise gets hit by
             randomness, not by being wrong.
trend        Trade direction vs the 50-EMA slope. Counter-trend trades are
             allowed, but smaller.
correlation  Return correlation with each open position, signed by direction.
             A second trade that moves like the first is the same bet twice.
liquidity    Order size vs average bar volume. Big orders in thin names get
             filled worse than the model assumes.
exhaustion   How many ATRs price already travelled today in the signal's
             direction. Chasing an extended move buys the top.

The verdict is deterministic, explainable and pure (no I/O) so it can run in
paper, backtest and live paths identically and be unit-tested.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

import config as cfg
from costs import round_trip_charges
from indicators import ema

APPROVE, REDUCE, VETO = "APPROVE", "REDUCE", "VETO"
MIN_SIZE_MULTIPLIER = 0.25   # Below this the trade is not worth the charges


@dataclass
class DeskVote:
    desk: str
    vote: str
    multiplier: float
    note: str


def _side(signal) -> str:
    side = getattr(signal, "side", "LONG")
    return getattr(side, "value", side)


def _cost_desk(signal, qty: int) -> DeskVote:
    side = _side(signal)
    entry, stop, target = signal.entry_price, signal.stop_loss, signal.target_1
    reward = abs(target - entry) * qty - round_trip_charges(entry, target, qty, side)
    risk = abs(entry - stop) * qty + round_trip_charges(entry, stop, qty, side)
    if risk <= 0:
        return DeskVote("cost", VETO, 0.0, "Stop equals entry; risk undefined")
    net_rr = reward / risk
    if net_rr < cfg.TRIBUNAL_MIN_NET_RR:
        return DeskVote("cost", VETO, 0.0,
                        f"Net R:R to T1 is {net_rr:.2f} after charges "
                        f"(need {cfg.TRIBUNAL_MIN_NET_RR:.2f})")
    return DeskVote("cost", APPROVE, 1.0, f"Net R:R to T1 {net_rr:.2f}")


def _noise_desk(signal, atr_value: float) -> DeskVote:
    if not atr_value or not math.isfinite(atr_value) or atr_value <= 0:
        return DeskVote("noise", APPROVE, 1.0, "ATR unavailable; abstain")
    stop_atr = abs(signal.entry_price - signal.stop_loss) / atr_value
    if stop_atr < cfg.TRIBUNAL_MIN_STOP_ATR:
        return DeskVote("noise", REDUCE, 0.5,
                        f"Stop is {stop_atr:.2f} ATR — inside normal bar noise")
    return DeskVote("noise", APPROVE, 1.0, f"Stop {stop_atr:.2f} ATR from entry")


def _trend_desk(signal, closes: np.ndarray) -> DeskVote:
    if len(closes) < 60:
        return DeskVote("trend", APPROVE, 1.0, "Not enough history; abstain")
    line = ema(np.asarray(closes, dtype=float), 50)
    slope = (line[-1] - line[-10]) / line[-10] if line[-10] else 0.0
    direction = 1 if _side(signal) == "LONG" else -1
    if slope * direction < -0.002:
        return DeskVote("trend", REDUCE, 0.7,
                        f"Counter-trend: 50-EMA slope {slope * 100:+.2f}% over 10 bars")
    return DeskVote("trend", APPROVE, 1.0, f"50-EMA slope {slope * 100:+.2f}%")


def _returns(series) -> np.ndarray:
    arr = np.asarray(series, dtype=float)
    if len(arr) < 3:
        return np.array([])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.diff(arr) / arr[:-1]
    return r[np.isfinite(r)]


def _correlation_desk(signal, closes, open_positions: dict, price_history: dict) -> DeskVote:
    mine = _returns(closes[-51:])
    direction = 1 if _side(signal) == "LONG" else -1
    worst_symbol, worst = None, -1.0
    for symbol, pos in (open_positions or {}).items():
        if symbol == signal.symbol or symbol not in price_history:
            continue
        theirs = _returns(price_history[symbol][-51:])
        n = min(len(mine), len(theirs))
        if n < 20:
            continue
        a, b = mine[-n:], theirs[-n:]
        if np.std(a) == 0 or np.std(b) == 0:
            continue
        corr = float(np.corrcoef(a, b)[0, 1])
        their_direction = 1 if pos.get("side") == "LONG" else -1
        # Same-direction exposure: positive when both legs win and lose together.
        exposure = corr * direction * their_direction
        if exposure > worst:
            worst_symbol, worst = symbol, exposure
    if worst_symbol and worst > cfg.TRIBUNAL_MAX_CORRELATION:
        return DeskVote("correlation", REDUCE, 0.5,
                        f"Moves with open {worst_symbol} (ρ={worst:.2f}); same bet twice")
    if worst_symbol:
        return DeskVote("correlation", APPROVE, 1.0,
                        f"Highest overlap {worst_symbol} ρ={worst:.2f}")
    return DeskVote("correlation", APPROVE, 1.0, "No overlapping open exposure")


def _liquidity_desk(qty: int, volumes) -> DeskVote:
    vols = np.asarray(volumes[-20:], dtype=float) if len(volumes) else np.array([])
    vols = vols[np.isfinite(vols) & (vols > 0)]
    if len(vols) == 0:
        return DeskVote("liquidity", APPROVE, 1.0, "Volume unavailable; abstain")
    capacity = float(np.mean(vols)) * cfg.TRIBUNAL_MAX_VOLUME_SHARE
    if qty <= capacity or qty <= 0:
        return DeskVote("liquidity", APPROVE, 1.0,
                        f"Order is {qty / np.mean(vols) * 100:.3f}% of avg bar volume")
    ratio = capacity / qty
    return DeskVote("liquidity", REDUCE, ratio,
                    f"Order exceeds {cfg.TRIBUNAL_MAX_VOLUME_SHARE * 100:.1f}% of avg bar volume")


def _exhaustion_desk(signal, closes, atr_value: float, session_open: float | None) -> DeskVote:
    if not session_open or not atr_value or atr_value <= 0:
        return DeskVote("exhaustion", APPROVE, 1.0, "Session open unknown; abstain")
    direction = 1 if _side(signal) == "LONG" else -1
    travelled = (float(closes[-1]) - session_open) * direction / atr_value
    if travelled > 3.0:
        return DeskVote("exhaustion", REDUCE, 0.7,
                        f"Already {travelled:.1f} ATR extended today; chasing")
    return DeskVote("exhaustion", APPROVE, 1.0, f"{travelled:+.1f} ATR from session open")


def convene(signal, qty: int, closes, volumes, atr_value: float,
            open_positions: dict | None = None, price_history: dict | None = None,
            session_open: float | None = None) -> dict:
    """Run every desk and return the tribunal's verdict.

    Returns {"verdict", "size_multiplier", "votes": [...], "summary"}.
    """
    closes = np.asarray(closes, dtype=float)
    votes = [
        _cost_desk(signal, max(qty, 1)),
        _noise_desk(signal, atr_value),
        _trend_desk(signal, closes),
        _correlation_desk(signal, closes, open_positions or {}, price_history or {}),
        _liquidity_desk(qty, volumes),
        _exhaustion_desk(signal, closes, atr_value, session_open),
    ]
    multiplier = 1.0
    for v in votes:
        multiplier *= v.multiplier
    vetoes = [v for v in votes if v.vote == VETO]
    if not vetoes and multiplier < MIN_SIZE_MULTIPLIER:
        vetoes = [DeskVote("floor", VETO, 0.0,
                           f"Combined size cut to {multiplier:.2f}x; not worth the charges")]
        votes.append(vetoes[0])
    if vetoes:
        verdict, multiplier = VETO, 0.0
    elif multiplier < 1.0:
        verdict = REDUCE
    else:
        verdict = APPROVE
    dissent = [f"{v.desk}: {v.note}" for v in votes if v.vote != APPROVE]
    return {
        "symbol": signal.symbol,
        "side": _side(signal),
        "strategy": getattr(getattr(signal, "strategy", None), "value", ""),
        "verdict": verdict,
        "size_multiplier": round(multiplier, 3),
        "votes": [asdict(v) for v in votes],
        "summary": "; ".join(dissent) if dissent else "Unanimous approval",
    }
