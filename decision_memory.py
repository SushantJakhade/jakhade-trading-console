"""Paper-only decision memory and evidence-based loss autopsies."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone

from database import get_connection


DECISIONS = {
    "taken", "not_selected", "policy_blocked", "strategy_disabled",
    "risk_blocked", "position_blocked", "confidence_blocked", "size_blocked",
    "news_panic_blocked", "tribunal_vetoed", "price_moved", "broker_failed",
}


def _number(value, default=None):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _enum_value(value):
    return str(getattr(value, "value", value))


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _fingerprint(parts):
    material = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(material.encode()).hexdigest()


def record_candidate(signal, signal_time, decision, decision_reason="",
                     policy=None, size_multiplier=1.0, horizon_bars=8):
    """Record one strategy candidate idempotently for a market candle."""
    if decision not in DECISIONS:
        raise ValueError(f"Unknown decision classification: {decision}")
    symbol = str(signal.symbol).upper().strip()
    strategy = _enum_value(signal.strategy).upper().strip()
    side = _enum_value(signal.side).upper().strip()
    entry = _number(signal.entry_price)
    confidence = _number(signal.confidence)
    if not symbol or not strategy or side not in ("LONG", "SHORT"):
        raise ValueError("Signal identity is incomplete")
    if entry is None or entry <= 0 or confidence is None or not 0 <= confidence <= 1:
        raise ValueError("Signal price or confidence is invalid")
    signal_time = str(signal_time or _utc_now())
    fingerprint = _fingerprint({
        "signal_time": signal_time,
        "symbol": symbol,
        "strategy": strategy,
        "side": side,
        "entry": round(entry, 8),
    })
    policy = policy or {}
    now = _utc_now()
    values = (
        fingerprint, signal_time, symbol, strategy, side, entry,
        _number(signal.stop_loss), _number(signal.target_1), _number(signal.target_2),
        confidence, str(signal.reason or "")[:2000], decision,
        str(decision_reason or "")[:1000], int(policy.get("model_version", 0) or 0),
        max(0.0, min(1.25, _number(size_multiplier, 1.0))),
        max(1, min(100, int(horizon_bars))), signal_time, now,
    )
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO signal_decisions
               (fingerprint, signal_time, symbol, strategy, side, entry_price,
                stop_loss, target_1, target_2, confidence, signal_reason,
                decision, decision_reason, policy_version, size_multiplier,
                horizon_bars, last_observed_at, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(fingerprint) DO UPDATE SET
                   decision=excluded.decision,
                   decision_reason=excluded.decision_reason,
                   policy_version=excluded.policy_version,
                   size_multiplier=excluded.size_multiplier""",
            values,
        )
        row = conn.execute(
            "SELECT id FROM signal_decisions WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
    return row["id"]


def _path_metrics(row, snapshot):
    entry = row["entry_price"]
    close = _number(snapshot.get("close"), _number(snapshot.get("price")))
    high = _number(snapshot.get("high"), close)
    low = _number(snapshot.get("low"), close)
    if close is None or high is None or low is None or min(close, high, low) <= 0:
        return None
    if row["side"] == "LONG":
        favorable = (high - entry) / entry
        adverse = (low - entry) / entry
        final_return = (close - entry) / entry
        stop_hit = row["stop_loss"] is not None and low <= row["stop_loss"]
        target_hit = row["target_2"] is not None and high >= row["target_2"]
        stop_return = ((row["stop_loss"] - entry) / entry) if stop_hit else None
        target_return = ((row["target_2"] - entry) / entry) if target_hit else None
    else:
        favorable = (entry - low) / entry
        adverse = (entry - high) / entry
        final_return = (entry - close) / entry
        stop_hit = row["stop_loss"] is not None and high >= row["stop_loss"]
        target_hit = row["target_2"] is not None and low <= row["target_2"]
        stop_return = ((entry - row["stop_loss"]) / entry) if stop_hit else None
        target_return = ((entry - row["target_2"]) / entry) if target_hit else None
    return {
        "close": close,
        "favorable": favorable,
        "adverse": adverse,
        "final_return": final_return,
        "stop_hit": stop_hit,
        "target_hit": target_hit,
        "stop_return": stop_return,
        "target_return": target_return,
    }


def observe_prices(snapshots, observed_at=None):
    """Advance pending counterfactual paths once per new market candle."""
    observed_at = str(observed_at or _utc_now())
    normalized = {}
    for symbol, value in (snapshots or {}).items():
        normalized[str(symbol).upper()] = value if isinstance(value, dict) else {"price": value}
    if not normalized:
        return {"observed": 0, "completed": 0}

    placeholders = ",".join("?" for _ in normalized)
    with get_connection() as conn:
        rows = conn.execute(
            f"""SELECT * FROM signal_decisions
                 WHERE outcome = 'pending' AND symbol IN ({placeholders})""",
            tuple(normalized),
        ).fetchall()
        observed = completed = 0
        for row in rows:
            if row["last_observed_at"] == observed_at:
                continue
            metrics = _path_metrics(row, normalized[row["symbol"]])
            if metrics is None:
                continue
            bars = row["bars_observed"] + 1
            mfe = max(row["mfe_pct"], metrics["favorable"] * 100)
            mae = min(row["mae_pct"], metrics["adverse"] * 100)
            outcome = "pending"
            result = None
            if metrics["stop_hit"] and metrics["target_hit"]:
                outcome, result = "ambiguous_bar", metrics["stop_return"]
            elif metrics["stop_hit"]:
                outcome, result = "stop_hit", metrics["stop_return"]
            elif metrics["target_hit"]:
                outcome, result = "target_hit", metrics["target_return"]
            elif bars >= row["horizon_bars"]:
                result = metrics["final_return"]
                outcome = "profit" if result > 0.001 else "loss" if result < -0.001 else "flat"
            finished = outcome != "pending"
            conn.execute(
                """UPDATE signal_decisions
                   SET bars_observed=?, last_observed_at=?, last_price=?, mfe_pct=?,
                       mae_pct=?, counterfactual_pnl_pct=?, outcome=?, completed_at=?
                   WHERE id=?""",
                (bars, observed_at, metrics["close"], round(mfe, 4), round(mae, 4),
                 round(result * 100, 4) if result is not None else None, outcome,
                 _utc_now() if finished else None, row["id"]),
            )
            observed += 1
            completed += int(finished)
    return {"observed": observed, "completed": completed}


def _trade_autopsy(trade):
    pnl = _number(trade.get("pnl"), 0.0)
    entry = _number(trade.get("entry", trade.get("entry_price")))
    stop = _number(trade.get("stop_loss", trade.get("sl_price")))
    high = _number(trade.get("highest_since_entry"))
    low = _number(trade.get("lowest_since_entry"))
    qty = max(0.0, _number(trade.get("quantity"), 0.0))
    side = str(trade.get("side") or "UNKNOWN").upper()
    reason = str(trade.get("reason") or "UNKNOWN").upper()
    risk_amount = abs(entry - stop) * qty if entry and stop and qty else None
    mfe_amount = mae_amount = None
    if entry and high and low and qty and side in ("LONG", "SHORT"):
        if side == "LONG":
            mfe_amount = max(0.0, (high - entry) * qty)
            mae_amount = max(0.0, (entry - low) * qty)
        else:
            mfe_amount = max(0.0, (entry - low) * qty)
            mae_amount = max(0.0, (high - entry) * qty)

    mfe_r = mfe_amount / risk_amount if mfe_amount is not None and risk_amount else None
    if "EOD" in reason:
        cause = "late_session_exposure"
        diagnosis = "The position remained exposed into the session exit and closed at a loss."
    elif "STOP" in reason and mfe_r is not None and mfe_r >= 0.5:
        cause = "profit_protection_failure"
        diagnosis = "The trade moved at least half of its initial risk in favor before reversing to a loss."
    elif "STOP" in reason and (mfe_r is None or mfe_r < 0.25):
        cause = "entry_timing_or_direction"
        diagnosis = "The trade reached its stop without meaningful favorable excursion."
    elif "STOP" in reason:
        cause = "stop_management"
        diagnosis = "The stop contained the loss, but the path needs more evidence before changing its distance."
    else:
        cause = "negative_expectancy"
        diagnosis = "The observed outcome was negative and does not support a more specific causal claim."

    alternatives = [
        {"name": "skip_trade", "estimated_pnl": 0.0,
         "loss_reduction": round(abs(pnl), 2), "hypothetical": True},
        {"name": "half_size", "estimated_pnl": round(pnl * 0.5, 2),
         "loss_reduction": round(abs(pnl) * 0.5, 2), "hypothetical": True},
    ]
    if mfe_r is not None and mfe_r >= 0.5:
        alternatives.append({
            "name": "protect_after_half_r", "estimated_pnl": 0.0,
            "loss_reduction": round(abs(pnl), 2), "hypothetical": True,
        })
    evidence = {
        "initial_risk_amount": round(risk_amount, 2) if risk_amount is not None else None,
        "max_favorable_amount": round(mfe_amount, 2) if mfe_amount is not None else None,
        "max_adverse_amount": round(mae_amount, 2) if mae_amount is not None else None,
        "max_favorable_r": round(mfe_r, 3) if mfe_r is not None else None,
        "confidence": _number(trade.get("confidence")),
    }
    return cause, diagnosis, evidence, alternatives


def autopsy_new_losses(trades):
    """Persist one explainable autopsy for each previously unseen losing trade."""
    inserted = 0
    with get_connection() as conn:
        for index, trade in enumerate(trades or []):
            pnl = _number(trade.get("pnl"))
            if pnl is None or pnl >= 0:
                continue
            identity = {key: trade.get(key) for key in (
                "symbol", "strategy", "side", "entry", "exit", "pnl",
                "entry_time", "exit_time", "reason",
            )}
            identity["history_index"] = index
            fingerprint = _fingerprint(identity)
            cause, diagnosis, evidence, alternatives = _trade_autopsy(trade)
            cur = conn.execute(
                """INSERT OR IGNORE INTO loss_autopsies
                   (trade_fingerprint, symbol, strategy, side, actual_pnl,
                    exit_reason, primary_cause, diagnosis, evidence_json,
                    alternatives_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (fingerprint, str(trade.get("symbol") or "UNKNOWN").upper(),
                 str(trade.get("strategy") or "UNKNOWN").upper(),
                 str(trade.get("side") or "UNKNOWN").upper(), pnl,
                 str(trade.get("reason") or ""), cause, diagnosis,
                 json.dumps(evidence), json.dumps(alternatives)),
            )
            inserted += cur.rowcount
    return inserted


def counterfactual_strategy_evidence():
    """Aggregate completed, non-taken signal paths for guarded policy learning."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT strategy, COUNT(*) samples,
                      AVG(counterfactual_pnl_pct) avg_pnl_pct,
                      SUM(counterfactual_pnl_pct > 0.1) winners,
                      SUM(counterfactual_pnl_pct < -0.1) losers,
                      AVG(mfe_pct) avg_mfe_pct,
                      AVG(mae_pct) avg_mae_pct
               FROM signal_decisions
               WHERE decision != 'taken' AND outcome != 'pending'
                     AND counterfactual_pnl_pct IS NOT NULL
               GROUP BY strategy"""
        ).fetchall()
    evidence = {}
    for row in rows:
        samples = int(row["samples"] or 0)
        winners = int(row["winners"] or 0)
        evidence[row["strategy"]] = {
            "samples": samples,
            "avg_pnl_pct": round(_number(row["avg_pnl_pct"], 0.0), 4),
            "winners": winners,
            "losers": int(row["losers"] or 0),
            "win_rate_pct": round(winners / samples * 100, 2) if samples else 0.0,
            "avg_mfe_pct": round(_number(row["avg_mfe_pct"], 0.0), 4),
            "avg_mae_pct": round(_number(row["avg_mae_pct"], 0.0), 4),
        }
    return evidence


def memory_snapshot(limit=50):
    """Return aggregate counterfactual evidence and recent loss autopsies."""
    limit = max(1, min(200, int(limit)))
    with get_connection() as conn:
        counts = conn.execute(
            """SELECT COUNT(*) total,
                      SUM(outcome != 'pending') completed,
                      SUM(decision = 'taken') taken,
                      SUM(decision != 'taken') rejected,
                      SUM(decision != 'taken' AND counterfactual_pnl_pct > 0.1) missed_winners,
                      SUM(decision != 'taken' AND counterfactual_pnl_pct < -0.1) avoided_losses
               FROM signal_decisions"""
        ).fetchone()
        decisions = conn.execute(
            """SELECT id, signal_time, symbol, strategy, side, confidence,
                      decision, decision_reason, size_multiplier, bars_observed,
                      horizon_bars, mfe_pct, mae_pct, counterfactual_pnl_pct, outcome
               FROM signal_decisions ORDER BY id DESC LIMIT ?""", (limit,)
        ).fetchall()
        rows = conn.execute(
            """SELECT id, symbol, strategy, side, actual_pnl, exit_reason,
                      primary_cause, diagnosis, evidence_json,
                      alternatives_json, created_at
               FROM loss_autopsies ORDER BY id DESC LIMIT ?""", (limit,)
        ).fetchall()
    autopsies = []
    for row in rows:
        item = dict(row)
        item["evidence"] = json.loads(item.pop("evidence_json"))
        item["alternatives"] = json.loads(item.pop("alternatives_json"))
        autopsies.append(item)
    causes = Counter(item["primary_cause"] for item in autopsies)
    return {
        "summary": {key: int(counts[key] or 0) for key in counts.keys()},
        "cause_counts": dict(sorted(causes.items())),
        "decisions": [dict(row) for row in decisions],
        "autopsies": autopsies,
        "paper_only": True,
    }
