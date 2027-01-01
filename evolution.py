"""Self-evolution engine for paper-trading strategy improvement.

The module learns only from completed paper/backtest trades and produces guarded
recommendations. It does not place orders and does not claim profit guarantees.
"""

from __future__ import annotations

import math
import hashlib
import os
from collections import defaultdict
from datetime import datetime, timezone
from logger import get_logger
from risk_analytics import pf_number, profit_factor

log = get_logger("evolution")

MIN_TRADES_FOR_POLICY = 5
MIN_TRADES_FOR_STRATEGY = 3
SETTING_LATEST = "evolution.latest"
SETTING_POLICY = "evolution.policy"
SETTING_STATE = "evolution.continuous_state"
SETTING_HISTORY = "evolution.policy_history"
SETTING_AUTOMATION = "evolution.automation_enabled"
AUTO_POLICY_VERSION = 1


def _env_int(name, default, minimum=1, maximum=10_000):
    try:
        return max(minimum, min(maximum, int(os.environ.get(name, default))))
    except (TypeError, ValueError):
        return default


def _env_float(name, default, minimum=0.0, maximum=1.0):
    try:
        return max(minimum, min(maximum, float(os.environ.get(name, default))))
    except (TypeError, ValueError):
        return default


def _fnum(value, default=0.0):
    try:
        if value is None:
            return default
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return default
        return value
    except (TypeError, ValueError):
        return default


def _strategy_name(trade):
    return str(trade.get("strategy") or "UNKNOWN").upper()


def _mistake_bucket(trade):
    pnl = _fnum(trade.get("pnl"))
    reason = str(trade.get("reason") or "").upper()
    if pnl >= 0:
        return "worked"
    if "STOP" in reason:
        return "stop_loss_hit"
    if "EOD" in reason:
        return "late_session_exit"
    if "TARGET" in reason:
        return "target_slippage"
    if "REJECT" in reason:
        return "execution_rejected"
    return "negative_expectancy"


def _max_loss_streak(trades):
    streak = 0
    worst = 0
    for trade in trades:
        if _fnum(trade.get("pnl")) < 0:
            streak += 1
            worst = max(worst, streak)
        else:
            streak = 0
    return worst


def _score_strategy(trades):
    total = len(trades)
    wins = [t for t in trades if _fnum(t.get("pnl")) >= 0]
    losses = [t for t in trades if _fnum(t.get("pnl")) < 0]
    pnls = [_fnum(t.get("pnl")) for t in trades]
    avg_pnl = sum(pnls) / total if total else 0.0
    avg_abs = sum(abs(p) for p in pnls) / total if total else 1.0
    win_rate = len(wins) / total if total else 0.0
    pf = profit_factor(sum(p for p in pnls if p > 0), -sum(p for p in pnls if p < 0), 3)
    max_streak = _max_loss_streak(trades)

    expectancy_term = math.tanh(avg_pnl / max(avg_abs, 1.0)) * 28
    win_term = (win_rate - 0.5) * 36
    pf_term = max(-18, min(18, (pf_number(pf) - 1.0) * 12))
    streak_penalty = min(18, max(0, max_streak - 2) * 4)
    score = max(0, min(100, 50 + expectancy_term + win_term + pf_term - streak_penalty))

    if total < MIN_TRADES_FOR_STRATEGY:
        confidence_floor = 0.58
        size_multiplier = 0.75
        action = "observe_more"
    elif score >= 72:
        confidence_floor = 0.50
        size_multiplier = 1.12
        action = "promote"
    elif score >= 55:
        confidence_floor = 0.53
        size_multiplier = 1.00
        action = "keep"
    elif score >= 40:
        confidence_floor = 0.60
        size_multiplier = 0.72
        action = "tighten"
    else:
        confidence_floor = 0.68
        size_multiplier = 0.45
        action = "quarantine"

    mistakes = defaultdict(int)
    for trade in trades:
        mistakes[_mistake_bucket(trade)] += 1

    return {
        "trades": total,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(win_rate * 100, 2),
        "total_pnl": round(sum(pnls), 2),
        "avg_pnl": round(avg_pnl, 2),
        "profit_factor": pf,
        "max_loss_streak": max_streak,
        "score": round(score, 2),
        "action": action,
        "confidence_floor": round(confidence_floor, 2),
        "size_multiplier": round(size_multiplier, 2),
        "mistakes": dict(sorted(mistakes.items())),
    }


def analyze_trades(trades):
    """Return a full evolution report and policy candidate from trade history."""
    closed = [dict(t) for t in trades if t and _fnum(t.get("pnl"), None) is not None]
    by_strategy = defaultdict(list)
    by_symbol = defaultdict(float)
    mistake_counts = defaultdict(int)
    for trade in closed:
        by_strategy[_strategy_name(trade)].append(trade)
        by_symbol[str(trade.get("symbol") or "UNKNOWN").upper()] += _fnum(trade.get("pnl"))
        mistake_counts[_mistake_bucket(trade)] += 1

    strategies = {
        name: _score_strategy(items)
        for name, items in sorted(by_strategy.items())
    }
    total_pnl = round(sum(_fnum(t.get("pnl")) for t in closed), 2)
    wins = sum(1 for t in closed if _fnum(t.get("pnl")) >= 0)
    losses = len(closed) - wins
    candidates = {
        name: {
            "confidence_floor": item["confidence_floor"],
            "size_multiplier": item["size_multiplier"],
            "action": item["action"],
            "enabled": item["action"] != "quarantine",
        }
        for name, item in strategies.items()
    }
    enough_data = len(closed) >= MIN_TRADES_FOR_POLICY
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sample": {
            "total_trades": len(closed),
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round((wins / len(closed) * 100), 2) if closed else 0,
            "total_pnl": total_pnl,
            "enough_data": enough_data,
            "minimum_trades": MIN_TRADES_FOR_POLICY,
        },
        "strategies": strategies,
        "mistakes": dict(sorted(mistake_counts.items())),
        "symbol_pnl": dict(sorted(by_symbol.items(), key=lambda kv: kv[1])),
        "policy": {
            "enabled": False,
            "paper_only": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "min_sample_trades": MIN_TRADES_FOR_POLICY,
            "strategies": candidates,
        },
        "warnings": [
            "This adapts paper-mode filters only; it does not guarantee profit.",
            "Promote to live trading only after out-of-sample and walk-forward validation.",
        ],
    }
    return report


def load_latest(default=None):
    from database import get_setting
    return get_setting(SETTING_LATEST, default or {})


def save_latest(report):
    from database import set_setting
    set_setting(SETTING_LATEST, report)


def load_policy(default=None):
    from database import get_setting
    return get_setting(SETTING_POLICY, default or {"enabled": False, "paper_only": True, "strategies": {}})


def save_policy(policy):
    from database import set_setting
    policy = dict(policy or {})
    policy["paper_only"] = True
    policy["updated_at"] = datetime.now(timezone.utc).isoformat()
    set_setting(SETTING_POLICY, policy)
    return policy


def automation_enabled():
    from database import get_setting
    configured = get_setting(SETTING_AUTOMATION, None)
    if configured is not None:
        return bool(configured)
    return os.environ.get("EVOLUTION_AUTO_ENABLED", "true").lower() in ("1", "true", "yes", "on")


def set_automation_enabled(enabled):
    from database import set_setting
    set_setting(SETTING_AUTOMATION, bool(enabled))
    return bool(enabled)


def load_continuous_state():
    from database import get_setting
    return get_setting(SETTING_STATE, {}) or {}


def _policy_signature(policy):
    strategies = policy.get("strategies") or {}
    return {
        name: {
            key: rule.get(key)
            for key in ("enabled", "action", "confidence_floor", "size_multiplier",
                        "exploration_rate", "symbol_rules")
        }
        for name, rule in sorted(strategies.items())
    }


def _continuous_policy(trades, report):
    """Build a conservative candidate using recent trades as a holdout set."""
    by_strategy = defaultdict(list)
    for trade in trades:
        by_strategy[_strategy_name(trade)].append(trade)

    exploration_rate = _env_float("EVOLUTION_EXPLORATION_RATE", 0.10, 0.02, 0.25)
    rules = {}
    validation = {}
    for name, full_stats in report["strategies"].items():
        items = by_strategy[name]
        validation_size = min(10, max(3, len(items) // 5)) if len(items) >= 8 else 0
        recent = items[-validation_size:] if validation_size else []
        recent_stats = _score_strategy(recent) if recent else None
        shadow = (report.get("counterfactual_evidence") or {}).get(name, {})
        validation[name] = {
            "trades": validation_size,
            "total_pnl": recent_stats["total_pnl"] if recent_stats else None,
            "profit_factor": recent_stats["profit_factor"] if recent_stats else None,
            "passed": bool(
                recent_stats
                and len(items) >= 20
                and recent_stats["total_pnl"] > 0
                and pf_number(recent_stats["profit_factor"]) >= 1.15
                and recent_stats["max_loss_streak"] < 3
            ),
        }

        action = full_stats["action"]
        enabled = action != "quarantine"
        floor = full_stats["confidence_floor"]
        size = min(1.0, full_stats["size_multiplier"])

        recent_losing = bool(recent_stats and (
            recent_stats["total_pnl"] < 0
            or pf_number(recent_stats["profit_factor"]) < 0.85
            or recent_stats["max_loss_streak"] >= 3
        ))
        if recent_losing:
            action, enabled = "quarantine", False
            floor, size = max(0.68, floor), min(0.35, size)
        elif action == "promote" and not validation[name]["passed"]:
            action = "keep" if pf_number(full_stats["profit_factor"]) >= 1.0 else "tighten"
            floor = max(0.55, floor)
            size = min(0.85, size)

        shadow_recovery = bool(
            not enabled
            and int(shadow.get("samples", 0)) >= 5
            and _fnum(shadow.get("avg_pnl_pct")) > 0.25
            and _fnum(shadow.get("win_rate_pct")) >= 60
        )
        if shadow_recovery:
            action, enabled = "probation", True
            floor, size = max(0.65, floor), 0.25

        symbol_groups = defaultdict(list)
        for trade in items:
            symbol_groups[str(trade.get("symbol") or "UNKNOWN").upper()].append(trade)
        symbol_rules = {}
        for symbol, symbol_trades in sorted(symbol_groups.items()):
            if len(symbol_trades) < 3:
                continue
            stats = _score_strategy(symbol_trades)
            if stats["total_pnl"] < 0 and pf_number(stats["profit_factor"]) < 0.8:
                symbol_rules[symbol] = {
                    "confidence_floor": max(0.70, floor),
                    "size_multiplier": 0.50,
                    "reason": "negative strategy-symbol expectancy",
                }

        rules[name] = {
            "confidence_floor": round(floor, 2),
            "size_multiplier": round(size, 2),
            "action": action,
            "enabled": enabled,
            "exploration_rate": exploration_rate if not enabled else 0.0,
            "symbol_rules": symbol_rules,
            "shadow_evidence": shadow,
        }

    policy = {
        "enabled": True,
        "paper_only": True,
        "auto_managed": True,
        "model_version": AUTO_POLICY_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "min_sample_trades": MIN_TRADES_FOR_POLICY,
        "strategies": rules,
    }
    return policy, validation


def build_learning_plan(report, policy=None, state=None):
    """Translate evidence and policy state into an ordered, executable curriculum."""
    policy = policy or report.get("active_policy") or report.get("policy") or {}
    state = state or report.get("continuous") or {}
    validation = report.get("validation") or {}
    rules = policy.get("strategies") or {}
    queue = []

    for strategy, stats in (report.get("strategies") or {}).items():
        rule = rules.get(strategy, {})
        recent = validation.get(strategy, {})
        action = rule.get("action") or stats.get("action", "observe_more")
        if action == "quarantine":
            objective = "Test a small recovery sample without restoring normal exposure"
            evidence = "3 new exploration trades and recent profit factor above 1.15"
            risk = f"{int(_fnum(rule.get('exploration_rate'), 0.10) * 100)}% signal sample, max 25% size"
            priority = 1
        elif action == "observe_more":
            remaining = max(1, 8 - int(stats.get("trades", 0)))
            objective = "Collect enough outcomes to diagnose this strategy"
            evidence = f"{remaining} additional completed paper trade{'s' if remaining != 1 else ''}"
            risk = f"{int(_fnum(rule.get('size_multiplier'), 0.75) * 100)}% position size"
            priority = 2
        elif action == "tighten":
            objective = "Prove positive expectancy under the stricter entry floor"
            evidence = "5 recent trades with positive P&L and profit factor above 1.15"
            risk = f"{int(_fnum(rule.get('size_multiplier'), 0.72) * 100)}% position size"
            priority = 3
        elif action == "probation":
            objective = "Confirm promising shadow outcomes with minimal real paper exposure"
            evidence = "3 completed probation trades with positive expectancy"
            risk = "25% paper position size; automatic rollback remains armed"
            priority = 3
        elif action == "promote" and recent.get("passed"):
            objective = "Defend validated performance without increasing baseline risk"
            evidence = "Next 5 trades remain profitable with no 3-loss streak"
            risk = "100% paper position size; rollback armed"
            priority = 5
        else:
            objective = "Maintain performance through the next evaluation window"
            evidence = "5 recent trades remain profitable with profit factor above 1.15"
            risk = f"{int(_fnum(rule.get('size_multiplier'), 1.0) * 100)}% position size"
            priority = 4

        queue.append({
            "strategy": strategy,
            "priority": priority,
            "action": action,
            "objective": objective,
            "evidence_required": evidence,
            "risk_allowance": risk,
            "current_trades": int(stats.get("trades", 0)),
            "current_pnl": _fnum(stats.get("total_pnl")),
            "automatic": True,
        })

    queue.sort(key=lambda item: (item["priority"], item["current_pnl"], item["strategy"]))
    quarantined = sum(1 for item in queue if item["action"] == "quarantine")
    if state.get("status") == "rolled_back":
        phase = "rollback_recovery"
        focus = "Hold the previous policy through cooldown and collect unbiased paper evidence"
    elif quarantined:
        phase = "loss_containment"
        focus = f"Contain losses while testing recovery evidence for {quarantined} quarantined strategies"
    elif any(item["action"] in ("observe_more", "tighten") for item in queue):
        phase = "evidence_collection"
        focus = "Complete the weakest evidence gaps before considering promotion"
    else:
        phase = "validation"
        focus = "Defend positive expectancy through the rollback evaluation window"

    material = f"{phase}|{report.get('sample', {}).get('total_trades', 0)}|{_policy_signature(policy)}"
    return {
        "plan_id": hashlib.sha256(material.encode()).hexdigest()[:12],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "focus": focus,
        "queue": queue,
        "completion_rule": "The scheduler reassesses this queue after every newly closed paper trade",
        "live_execution_allowed": False,
    }


def continuous_evolve(trades, trading_mode="paper", force=False):
    """Evaluate new paper outcomes, update policy, or roll back a losing policy."""
    from database import get_setting, set_setting

    closed = [dict(t) for t in trades if t and _fnum(t.get("pnl"), None) is not None]
    report = analyze_trades(closed)
    state = load_continuous_state()
    total = len(closed)
    total_pnl = report["sample"]["total_pnl"]
    automatic = automation_enabled()
    try:
        from decision_memory import counterfactual_strategy_evidence
        shadow_evidence = counterfactual_strategy_evidence()
    except Exception:
        shadow_evidence = {}
    report["counterfactual_evidence"] = shadow_evidence
    shadow_count = sum(int(item.get("samples", 0)) for item in shadow_evidence.values())
    status = "waiting"
    reason = "Waiting for completed paper trades"

    # A fresh paper portfolio has a lower trade count than the last persisted
    # checkpoint. Treat that as a new research epoch rather than leaving the
    # learner trapped behind an old rollback cooldown.
    last_checkpoint = int(state.get("last_processed_trade_count", 0) or 0)
    if trading_mode == "paper" and total < last_checkpoint:
        state.update(
            last_processed_trade_count=0,
            last_processed_shadow_count=shadow_count,
            cooldown_until_trade_count=0,
            active_since_trade_count=0,
            baseline_total_pnl=0.0,
            previous_policy=None,
            epoch_started_at=datetime.now(timezone.utc).isoformat(),
            epoch_reset_from_trade_count=last_checkpoint,
            last_action="portfolio_reset",
            last_reason="Fresh paper portfolio detected; learning epoch restarted",
        )
        log.info("Fresh paper portfolio detected; restarted evolution epoch from checkpoint %s", last_checkpoint)

    if trading_mode != "paper":
        status, reason = "blocked", "Continuous learning is disabled outside paper mode"
    elif not automatic:
        status, reason = "paused", "Automatic learning is paused by an administrator"
    elif total < MIN_TRADES_FOR_POLICY:
        reason = f"Need {MIN_TRADES_FOR_POLICY - total} more completed paper trades"
    else:
        last_processed = int(state.get("last_processed_trade_count", 0) or 0)
        last_shadow = int(state.get("last_processed_shadow_count", 0) or 0)
        min_new = _env_int("EVOLUTION_MIN_NEW_TRADES", 1, 1, 100)
        cooldown_until = int(state.get("cooldown_until_trade_count", 0) or 0)
        if total < cooldown_until:
            status, reason = "cooldown", f"Rollback cooldown until paper trade {cooldown_until}"
        elif (not force and total - last_processed < min_new
              and shadow_count <= last_shadow):
            status, reason = "watching", "No new trade or completed shadow outcome since the last cycle"
        else:
            active = load_policy()
            rollback_after = _env_int("EVOLUTION_ROLLBACK_TRADES", 5, 3, 100)
            active_at = int(state.get("active_since_trade_count", total) or total)
            baseline = _fnum(state.get("baseline_total_pnl"), total_pnl)
            evaluation_trades = total - active_at
            previous = state.get("previous_policy")

            if (active.get("enabled") and active.get("auto_managed")
                    and evaluation_trades >= rollback_after and total_pnl - baseline < 0):
                rolled_back = dict(previous or {"enabled": False, "paper_only": True, "strategies": {}})
                rolled_back["rollback_at"] = datetime.now(timezone.utc).isoformat()
                rolled_back["rollback_reason"] = f"Policy lost {abs(total_pnl - baseline):.2f} over {evaluation_trades} trades"
                save_policy(rolled_back)
                status, reason = "rolled_back", rolled_back["rollback_reason"]
                state.update(
                    last_processed_trade_count=total,
                    last_processed_shadow_count=shadow_count,
                    cooldown_until_trade_count=total + rollback_after,
                    last_run_at=datetime.now(timezone.utc).isoformat(),
                    last_action=status,
                    last_reason=reason,
                )
            else:
                candidate, validation = _continuous_policy(closed, report)
                report["validation"] = validation
                changed = _policy_signature(candidate) != _policy_signature(active) or not active.get("enabled")
                if changed:
                    history = get_setting(SETTING_HISTORY, []) or []
                    history.append({
                        "replaced_at": datetime.now(timezone.utc).isoformat(),
                        "trade_count": total,
                        "policy": active,
                    })
                    set_setting(SETTING_HISTORY, history[-20:])
                    save_policy(candidate)
                    status, reason = "updated", "New paper policy activated from completed-trade evidence"
                    state.update(
                        previous_policy=active,
                        active_since_trade_count=total,
                        baseline_total_pnl=total_pnl,
                        cooldown_until_trade_count=0,
                    )
                else:
                    status, reason = "watching", "Evidence did not justify changing the active policy"
                state.update(
                    last_processed_trade_count=total,
                    last_processed_shadow_count=shadow_count,
                    last_run_at=datetime.now(timezone.utc).isoformat(),
                    last_action=status,
                    last_reason=reason,
                )

    state.update(
        enabled=automatic,
        status=status,
        reason=reason,
        observed_trade_count=total,
        observed_total_pnl=total_pnl,
        observed_shadow_outcomes=shadow_count,
    )
    set_setting(SETTING_STATE, state)
    report["continuous"] = state
    report["active_policy"] = load_policy()
    report["automation_enabled"] = automatic
    report["learning_plan"] = build_learning_plan(report, report["active_policy"], state)
    save_latest(report)
    return report


def decision_for_signal(signal, trading_mode="paper", policy=None):
    """Return whether a signal should pass the saved paper-only evolution policy."""
    policy = policy if policy is not None else load_policy()
    if not policy.get("enabled"):
        return {"allowed": True, "confidence": signal.confidence, "size_multiplier": 1.0, "reason": "policy disabled"}
    if policy.get("paper_only", True) and trading_mode != "paper":
        return {"allowed": True, "confidence": signal.confidence, "size_multiplier": 1.0, "reason": "paper-only policy ignored outside paper mode"}

    strategy = str(signal.strategy.value).upper()
    rule = (policy.get("strategies") or {}).get(strategy, {})
    if not rule:
        return {"allowed": True, "confidence": signal.confidence, "size_multiplier": 1.0, "reason": "no strategy rule"}
    if not rule.get("enabled", True):
        rate = _fnum(rule.get("exploration_rate"), 0.0)
        fingerprint = f"{strategy}|{signal.symbol}|{signal.entry_price:.6f}|{signal.reason}"
        bucket = int(hashlib.sha256(fingerprint.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        if trading_mode != "paper" or bucket >= rate:
            return {"allowed": False, "confidence": signal.confidence, "size_multiplier": 0.0, "reason": "strategy quarantined by evolution policy"}
        exploration = True
    else:
        exploration = False

    floor = _fnum(rule.get("confidence_floor"), 0.5)
    symbol_rule = (rule.get("symbol_rules") or {}).get(str(signal.symbol).upper(), {})
    floor = max(floor, _fnum(symbol_rule.get("confidence_floor"), 0.0))
    if signal.confidence < floor:
        return {"allowed": False, "confidence": signal.confidence, "size_multiplier": 0.0, "reason": f"confidence below evolved floor {floor:.2f}"}
    multiplier = max(0.2, min(1.25, _fnum(rule.get("size_multiplier"), 1.0)))
    multiplier *= max(0.2, min(1.0, _fnum(symbol_rule.get("size_multiplier"), 1.0)))
    if exploration:
        multiplier = min(multiplier, 0.25)
    label = "quarantine exploration" if exploration else "evolution sizing"
    return {"allowed": True, "confidence": signal.confidence,
            "size_multiplier": round(multiplier, 3),
            "reason": f"{label} {multiplier:.2f}"}
