"""Deterministic, hypothetical linear-price stress testing. No order execution."""

import hashlib
import json
import math
import re

MODEL_VERSION = "linear-gap-v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return float(value)


def normalize(payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")
    currency = payload.get("currency", "INR")
    if currency not in ("INR", "USD", "EUR", "GBP"):
        raise ValueError("Unsupported portfolio currency")
    rows = payload.get("positions")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
        raise ValueError("Enter between 1 and 100 positions")
    positions, symbols = [], set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each position must be an object")
        symbol = row.get("symbol", "")
        if not isinstance(symbol, str) or not re.fullmatch(r"[A-Za-z0-9.^=_-]{1,24}", symbol):
            raise ValueError("Invalid position symbol")
        symbol = symbol.upper()
        if symbol in symbols:
            raise ValueError("Combine duplicate symbols into one position")
        symbols.add(symbol)
        side = row.get("side")
        if side not in ("LONG", "SHORT"):
            raise ValueError("Position side must be LONG or SHORT")
        positions.append({
            "symbol": symbol, "side": side,
            "quantity": number(row.get("quantity"), "Quantity", 0.000001, 1e9),
            "price": number(row.get("price"), "Reference price", 0.000001, 1e9),
            "beta": number(row.get("beta", 1), "Shock multiplier", 0, 5),
        })
    return {
        "currency": currency,
        "equity": number(payload.get("equity"), "Current equity", 1, 1e15),
        "shock_pct": number(payload.get("shock_pct", -5), "Market shock", -50, 50),
        "exit_cost_bps": number(payload.get("exit_cost_bps", 10), "Exit cost", 0, 1000),
        "loss_budget_pct": number(payload.get("loss_budget_pct", 5), "Loss budget", 0.1, 100),
        "positions": positions,
    }


def scenario(inputs, shock):
    rows = []
    for p in inputs["positions"]:
        stressed = max(0, p["price"] * (1 + shock * p["beta"] / 100))
        gross = (stressed - p["price"]) * p["quantity"] * (1 if p["side"] == "LONG" else -1)
        cost = stressed * p["quantity"] * inputs["exit_cost_bps"] / 10000
        rows.append({"symbol": p["symbol"], "stressed_price": stressed,
                     "gross_pnl": gross, "exit_cost": cost, "net_pnl": gross - cost})
    total = sum(r["net_pnl"] for r in rows)
    budget = inputs["equity"] * inputs["loss_budget_pct"] / 100
    for row in rows:
        row["pnl_without_position"] = total - row["net_pnl"]
    return {"shock_pct": shock, "net_pnl": total,
            "equity_after": inputs["equity"] + total,
            "loss_pct": max(0, -total / inputs["equity"] * 100),
            "budget_breached": -total >= budget,
            "positions": sorted(rows, key=lambda r: r["net_pnl"])}


def evaluate(payload):
    inputs = normalize(payload)
    grid = [scenario(inputs, shock) for shock in range(-50, 51)]
    breaches = [r for r in grid if r["budget_breached"]]
    nearest = min(breaches, key=lambda r: abs(r["shock_pct"])) if breaches else None
    return {"model_version": MODEL_VERSION, "inputs": inputs,
            "input_hash": fingerprint(inputs), "selected": scenario(inputs, inputs["shock_pct"]),
            "nearest_breach_pct": nearest["shock_pct"] if nearest else None,
            "curve": [{k: r[k] for k in ("shock_pct", "net_pnl", "loss_pct", "budget_breached")}
                      for r in grid],
            "assumptions": ["Hypothetical prices in one currency; no FX conversion.",
                            "Linear shock multipliers are user assumptions, not fitted estimates.",
                            "Immediate gap followed by full liquidation; stops do not cap gap losses.",
                            "Exit costs use stressed notional; financing, taxes and entry fees excluded.",
                            "Nearest breach is sampled in 1 percentage-point steps from -50% to +50%.",
                            "Removing a position holds starting equity fixed and excludes closing costs for that removal."]}
