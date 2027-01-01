"""Research passport: a fingerprint for every research result, so it can be reproduced.

A backtest number is only as good as the inputs behind it. Each passport
records, for one SJ v2 result:

    data     SHA-256 of every OHLCV value used, plus the window and symbols
    config   the rules, capital and run options
    costs    every charge constant in force (STT, stamp, slippage, DP ...)
    code     SHA-256 of the source files that produce the result, plus the
             git commit when one is available
    engine   Python, NumPy and pandas versions

and a hash of the headline result. Identical inputs give the same passport
id, so a rerun that produces a different result is flagged as
non-deterministic. `verify` reruns a passport on the same window of the
data available now and names what drifted: Yahoo re-adjusts history for
dividends and splits, so "the same backtest" can quietly change.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess  # nosec B404 - fixed git arguments, no shell
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config as cfg

ROOT = os.path.dirname(os.path.abspath(__file__))
OHLCV = ("Open", "High", "Low", "Close", "Volume")
COST_KEYS = (
    "APPLY_TRANSACTION_COSTS", "BROKERAGE_PER_ORDER", "BROKERAGE_PCT", "STT_SELL_PCT",
    "EXCHANGE_TXN_PCT", "SEBI_FEE_PCT", "STAMP_DUTY_BUY_PCT", "GST_PCT", "SLIPPAGE_PCT",
    "DELIVERY_BROKERAGE_PER_ORDER", "DELIVERY_STT_PCT", "DELIVERY_STAMP_BUY_PCT", "DP_CHARGE_PER_SELL",
)
_SJ_CODE = ("sj_swing.py", "sj_engine.py", "costs.py")
CODE_FILES = {
    "sj_backtest": _SJ_CODE,
    "sj_ghost_ledger": _SJ_CODE + ("ghost_ledger.py",),
    "sj_honesty": _SJ_CODE + ("honesty.py",),
}
SUMMARY_KEYS = ("cagr_pct", "sharpe", "max_drawdown_pct", "total_trades", "win_rate_pct",
                "avg_trade_pct", "t_stat", "total_pnl", "total_charges")


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=True)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ─────────────────────────────────────────────────────────
# Fingerprints
# ─────────────────────────────────────────────────────────

_data_lock = threading.Lock()
_data_memo = [(None, None, None)]  # (key, frames kept alive, fingerprint)


def data_fingerprint(history: dict) -> dict:
    """Hash every bar of every symbol; the same frames are hashed once."""
    frames = tuple(sorted(history.items()))
    key = tuple((sym, id(df)) for sym, df in frames)
    cached_key, _, cached = _data_memo[0]
    if cached_key == key:
        return dict(cached)
    digest = hashlib.sha256()
    rows, start, end = 0, None, None
    for sym, df in frames:
        cols = [c for c in OHLCV if c in df.columns]
        digest.update(sym.encode() + b"\0")
        digest.update(np.asarray(df.index.asi8, dtype=np.int64).tobytes())
        digest.update(np.ascontiguousarray(df[cols].to_numpy(dtype=float)).tobytes())
        rows += len(df)
        if len(df):
            start = df.index[0] if start is None else min(start, df.index[0])
            end = df.index[-1] if end is None else max(end, df.index[-1])
    result = {"sha256": digest.hexdigest(), "symbols": [s for s, _ in frames], "rows": rows,
              "start": start.strftime("%Y-%m-%d") if start is not None else None,
              "end": end.strftime("%Y-%m-%d") if end is not None else None,
              "source": "Yahoo Finance daily bars, split and dividend adjusted"}
    with _data_lock:
        _data_memo[0] = (key, frames, result)
    return dict(result)


_code_memo = {}


def code_fingerprint(kind: str) -> dict:
    files = CODE_FILES[kind]
    stamp = tuple(os.path.getmtime(os.path.join(ROOT, f)) for f in files)
    cached = _code_memo.get(kind)
    if cached and cached[0] == stamp:
        return dict(cached[1])
    per_file = {}
    for name in files:
        with open(os.path.join(ROOT, name), "rb") as fh:
            per_file[name] = hashlib.sha256(fh.read()).hexdigest()
    result = {"sha256": _sha(_canonical(per_file)), "files": per_file, **_git_state(files)}
    _code_memo[kind] = (stamp, result)
    return dict(result)


def _git_state(files) -> dict:
    """Commit and whether the result's files differ from it; None outside a git checkout."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,  # nosec B603 B607
                                text=True, timeout=5, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *files], cwd=ROOT,  # nosec B603 B607
                               capture_output=True, text=True, timeout=5, check=True).stdout.strip()
        return {"git_commit": commit[:12], "uncommitted_changes": bool(dirty)}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "uncommitted_changes": None}


def cost_fingerprint() -> dict:
    return {key: getattr(cfg, key) for key in COST_KEYS}


def engine_fingerprint() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}


# ─────────────────────────────────────────────────────────
# Runners: one per kind, so a passport can be replayed
# ─────────────────────────────────────────────────────────

# Rules added since the first passports, at the value that reproduces what the
# engine did before each existed. Today's defaults must not leak into an old run.
_BEFORE = {"min_breadth": 1, "panic_breadth": 0, "rank_by": "atr"}


def _params(config):
    import sj_swing
    return sj_swing.SwingParams(**{**_BEFORE, **config["params"]}).validate()


def _run_backtest(history, config):
    import sj_swing
    return sj_swing.backtest(history, _params(config), capital=config["capital"], start=config.get("start"),
                             cash_yield=config.get("cash_yield", 0.0),
                             cost_multiplier=config.get("cost_multiplier", 1.0))


def _run_ghosts(history, config):
    import ghost_ledger
    return ghost_ledger.sj_backtest_scorecard(history, _params(config), config["capital"])


def _run_honesty(history, config):
    import honesty
    return honesty.score_sj_swing(history, _params(config), config["capital"])


def summarize(kind: str, result: dict) -> dict:
    """The headline numbers a passport vouches for."""
    if kind == "sj_backtest":
        return {k: result.get(k) for k in SUMMARY_KEYS}
    if kind == "sj_ghost_ledger":
        return {g["gate"]: {"blocked": g["blocked"], "avg_return_pct": g["avg_return_pct"],
                            "net_effect": g["net_effect"], "verdict": g["verdict"]} for g in result["gates"]}
    if kind == "sj_honesty":
        return {"grade": result["grade"], "score": result["score"],
                **{c["key"]: [c["status"], c["value"]] for c in result["checks"]}}
    raise ValueError(f"Unknown passport kind: {kind}")


RUNNERS = {"sj_backtest": _run_backtest, "sj_ghost_ledger": _run_ghosts, "sj_honesty": _run_honesty}


# ─────────────────────────────────────────────────────────
# Issue, look up, verify, compare
# ─────────────────────────────────────────────────────────

def build(kind: str, history: dict, config: dict, result: dict, context: dict = None) -> dict:
    """The passport for `result`, produced by `kind` from `history` and `config`."""
    if kind not in RUNNERS:
        raise ValueError(f"Unknown passport kind: {kind}")
    config = json.loads(_canonical(config))
    data, code, costs = data_fingerprint(history), code_fingerprint(kind), cost_fingerprint()
    identity = {"kind": kind, "data": data["sha256"], "config": config, "code": code["sha256"], "costs": costs,
                "context": context or {}}
    summary = summarize(kind, result)
    return {
        "id": _sha(_canonical(identity))[:16],
        "kind": kind,
        "data": data, "config": config, "costs": costs, "code": code, "engine": engine_fingerprint(),
        "context": context or {},
        "summary": summary,
        "result_sha256": _sha(_canonical(summary)),
        "issued_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def issue(kind: str, history: dict, config: dict, result: dict, actor: str = None, context: dict = None) -> dict:
    """Build and store a passport; returns a short reference for the API response."""
    from database import get_connection
    p = build(kind, history, config, result, context)
    with get_connection() as conn:
        row = conn.execute("SELECT result_sha256 FROM research_passports WHERE id = ?", (p["id"],)).fetchone()
        if row is None:
            conn.execute(
                """INSERT INTO research_passports (id, kind, actor, passport_json, result_sha256)
                   VALUES (?, ?, ?, ?, ?)""",
                (p["id"], kind, actor, _canonical(p), p["result_sha256"]))
            mismatch = False
        else:
            mismatch = row["result_sha256"] != p["result_sha256"]
            conn.execute(
                """UPDATE research_passports SET runs = runs + 1, last_seen_at = datetime('now'),
                       mismatch = MAX(mismatch, ?) WHERE id = ?""", (int(mismatch), p["id"]))
    return reference(p, mismatch)


def reference(p: dict, mismatch: bool = False) -> dict:
    return {"id": p["id"], "kind": p["kind"], "data_sha256": p["data"]["sha256"][:12],
            "data_window": [p["data"]["start"], p["data"]["end"]], "code_sha256": p["code"]["sha256"][:12],
            "git_commit": p["code"].get("git_commit"), "uncommitted_changes": p["code"].get("uncommitted_changes"),
            "nondeterministic": mismatch}


def get(passport_id: str) -> dict | None:
    from database import get_connection
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM research_passports WHERE id = ?", (passport_id,)).fetchone()
    if row is None:
        return None
    p = json.loads(row["passport_json"])
    p.update(runs=row["runs"], first_seen_at=row["created_at"], last_seen_at=row["last_seen_at"],
             actor=row["actor"], nondeterministic=bool(row["mismatch"]))
    return p


def recent(kind: str = None, limit: int = 30) -> list:
    from database import get_connection
    limit = max(1, min(200, int(limit)))
    query, args = "SELECT * FROM research_passports", ()
    if kind:
        query, args = query + " WHERE kind = ?", (kind,)
    with get_connection() as conn:
        rows = conn.execute(query + " ORDER BY last_seen_at DESC, created_at DESC LIMIT ?", (*args, limit)).fetchall()
    out = []
    for row in rows:
        p = json.loads(row["passport_json"])
        out.append({**reference(p, bool(row["mismatch"])), "runs": row["runs"], "actor": row["actor"],
                    "created_at": row["created_at"], "last_seen_at": row["last_seen_at"],
                    "config": p["config"], "summary": p["summary"]})
    return out


def _window(history: dict, data: dict):
    """The passport's symbols cut to its window, plus a note when days have rolled out; None if symbols are gone."""
    if not set(data["symbols"]) <= set(history):
        return None, None
    start, end = pd.Timestamp(data["start"]), pd.Timestamp(data["end"])
    window = {s: history[s][(history[s].index >= start) & (history[s].index <= end)] for s in data["symbols"]}
    first = min((df.index[0] for df in window.values() if len(df)), default=None)
    note = None
    if first is None or first > start:
        note = (f"History before {first.strftime('%Y-%m-%d') if first is not None else 'today'} has rolled out "
                f"of the download, so the window now starts later than the passport's {data['start']}.")
    return window, note


def _flat(value, prefix="") -> dict:
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            out.update(_flat(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: value}


def _changes(old: dict, new: dict) -> list:
    a, b = _flat(old), _flat(new)
    return [{"field": k, "before": a.get(k), "after": b.get(k)}
            for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def verify(passport_id: str, history: dict) -> dict:
    """Rerun a passport on the same window of `history` and explain any difference."""
    p = get(passport_id)
    if p is None:
        raise KeyError(passport_id)
    window, rolled = _window(history, p["data"])
    if window is None:
        return {"id": passport_id, "status": "UNVERIFIABLE",
                "explanation": "Some of the passport's symbols are no longer in the data."}
    data_now = data_fingerprint(window)
    code_now = code_fingerprint(p["kind"])
    costs_now = cost_fingerprint()
    result = RUNNERS[p["kind"]](window, p["config"])
    summary_now = summarize(p["kind"], result)
    causes = []
    if rolled:
        causes.append({"cause": "window", "detail": rolled})
    elif data_now["sha256"] != p["data"]["sha256"]:
        causes.append({"cause": "data", "detail": "Prices in the same window differ: Yahoo re-adjusted history "
                       "(dividends or splits) or revised bars since the passport was issued."})
    if code_now["sha256"] != p["code"]["sha256"]:
        changed = [f for f, h in code_now["files"].items() if p["code"]["files"].get(f) != h]
        causes.append({"cause": "code", "detail": "Changed since issue: " + ", ".join(changed)})
    cost_diff = _changes(p["costs"], costs_now)
    if cost_diff:
        causes.append({"cause": "costs", "detail": "Charge settings changed: " + ", ".join(c["field"] for c in cost_diff)})
    if p["kind"] == "sj_honesty":
        import honesty
        trials = honesty.trial_stats("SJ_SWING")["configs"]
        if trials != p["context"].get("trials"):
            causes.append({"cause": "trials", "detail": f"Recorded research trials changed from "
                           f"{p['context'].get('trials')} to {trials}, which moves the deflated Sharpe."})
    diff = _changes(p["summary"], summary_now)
    if not diff:
        status = "REPRODUCED"
        explanation = ("Identical result." if not causes else
                       "Identical result, although inputs changed in ways that did not move it.")
    else:
        status = "DRIFTED"
        explanation = ("The result changed: " + "; ".join(c["detail"] for c in causes)) if causes else \
            "The result changed with identical data, code and costs: the computation is not deterministic."
    return {"id": passport_id, "status": status, "explanation": explanation, "causes": causes,
            "result_changes": diff, "data_now": {k: data_now[k] for k in ("sha256", "start", "end", "rows")},
            "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def diff(a_id: str, b_id: str) -> dict:
    """What differs between two passports: inputs first, then results."""
    a, b = get(a_id), get(b_id)
    if a is None or b is None:
        raise KeyError(a_id if a is None else b_id)
    return {
        "a": a_id, "b": b_id, "same_kind": a["kind"] == b["kind"],
        "data": {"same": a["data"]["sha256"] == b["data"]["sha256"],
                 "a_window": [a["data"]["start"], a["data"]["end"]], "b_window": [b["data"]["start"], b["data"]["end"]],
                 "symbols_added": sorted(set(b["data"]["symbols"]) - set(a["data"]["symbols"])),
                 "symbols_removed": sorted(set(a["data"]["symbols"]) - set(b["data"]["symbols"]))},
        "config": _changes(a["config"], b["config"]),
        "costs": _changes(a["costs"], b["costs"]),
        "code": {"same": a["code"]["sha256"] == b["code"]["sha256"],
                 "files_changed": sorted(f for f in set(a["code"]["files"]) | set(b["code"]["files"])
                                         if a["code"]["files"].get(f) != b["code"]["files"].get(f))},
        "results": _changes(a["summary"], b["summary"]),
    }
