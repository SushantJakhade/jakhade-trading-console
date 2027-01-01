"""Event-day stress test: how the SJ book and its stocks behaved on past days like the next one.

Before an RBI policy decision, a Union Budget or an election result, the
question is not "what might happen" but "what did happen, the last N times,
to these stocks and to this strategy". For each event type this measures:

    market     NIFTY 50 on the first session that could react to each event
               (a Saturday budget is felt on Monday) against normal days
    strategy   the SJ v2 backtest's daily return on those sessions, and
               whether trades held across an event did worse than others
    positions  each open paper position's own history on those sessions,
               turned into rupee scenarios for the book as it stands

Event dates are a curated list with a source on every row: RBI decision
days come from the RBI's own policy-statement archive, Budgets and election
results from the public calendar. Any row marked unverified can be excluded.
Scenarios are historical replays, not forecasts.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

RBI_ARCHIVE = "RBI Monetary Policy Statements archive, rbi.org.in (checked 2026-11-02)"
RBI_SCHEDULE = "RBI MPC meeting schedule for 2026-27, published 23 Mar 2026"
PUBLIC = "public calendar"
UNVERIFIED = "compiled from memory; unverified"

EVENT_TYPES = {
    "rbi_policy": "RBI monetary policy decision",
    "union_budget": "Union Budget",
    "election_result": "General election result",
}

# (date, type, label, source). Dates are announcement days; a non-trading day
# maps to the next session in the data.
EVENTS = [
    *[(d, "union_budget", label, PUBLIC) for d, label in (
        ("2017-02-01", "Budget 2017-18"), ("2018-02-01", "Budget 2018-19"),
        ("2019-02-01", "Interim Budget 2019-20"), ("2019-07-05", "Budget 2019-20"),
        ("2020-02-01", "Budget 2020-21 (Saturday)"), ("2021-02-01", "Budget 2021-22"),
        ("2022-02-01", "Budget 2022-23"), ("2023-02-01", "Budget 2023-24"),
        ("2024-02-01", "Interim Budget 2024-25"), ("2024-07-23", "Budget 2024-25"),
        ("2025-02-01", "Budget 2025-26 (Saturday)"), ("2026-02-01", "Budget 2026-27 (Sunday)"))],
    ("2019-05-23", "election_result", "Lok Sabha 2019 results", PUBLIC),
    ("2024-06-04", "election_result", "Lok Sabha 2024 results", PUBLIC),
    # Decision days: the first dated Bi-monthly Monetary Policy Statement of each
    # meeting in the RBI archive. Unscheduled Governor's statements (17 Apr 2020,
    # 5 May 2021) were not MPC rate decisions and are left out.
    *[(d, "rbi_policy", "RBI policy", RBI_ARCHIVE) for d in (
        "2016-10-04", "2016-12-07", "2017-02-08", "2017-04-06", "2017-06-07", "2017-08-02", "2017-10-04",
        "2017-12-06", "2018-02-07", "2018-04-05", "2018-06-06", "2018-08-01", "2018-10-05", "2018-12-05",
        "2019-02-07", "2019-04-04", "2019-06-06", "2019-08-07", "2019-10-04", "2019-12-05", "2020-02-06",
        "2020-03-27", "2020-05-22", "2020-08-06", "2020-10-09", "2020-12-04", "2021-02-05", "2021-04-07",
        "2021-06-04", "2021-08-06", "2021-10-08", "2021-12-08", "2022-02-10", "2022-04-08", "2022-05-04",
        "2022-06-08", "2022-08-05", "2022-09-30", "2022-12-07", "2023-02-08", "2023-04-06", "2023-06-08",
        "2023-08-10", "2023-10-06", "2023-12-08", "2024-02-08", "2024-04-05", "2024-06-07", "2024-08-08",
        "2024-10-09", "2024-12-06", "2025-02-07", "2025-04-09", "2025-06-06", "2025-08-06", "2025-10-01",
        "2025-12-05", "2026-02-06", "2026-04-08", "2026-06-05", "2026-08-05", "2026-10-07")],
    *[(d, "rbi_policy", "RBI policy (scheduled)", RBI_SCHEDULE) for d in ("2026-12-04", "2027-02-05")],
]

_TITLE_TYPES = (("rbi", "rbi_policy"), ("budget", "union_budget"), ("election", "election_result"))
MIN_EVENTS = 5


def event_dates(kind: str, verified_only: bool = False) -> list:
    if kind not in EVENT_TYPES:
        raise ValueError(f"event type must be one of {sorted(EVENT_TYPES)}")
    return sorted((d, label, source) for d, t, label, source in EVENTS
                  if t == kind and (not verified_only or source != UNVERIFIED))


def _session(index: pd.DatetimeIndex, day: str):
    """Position of the first session on or after `day`, or None past the data."""
    k = int(index.searchsorted(pd.Timestamp(day)))
    return k if k < len(index) else None


def _stats(values) -> dict:
    v = np.array([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean_pct": round(float(v.mean()), 3), "median_pct": round(float(np.median(v)), 3),
            "worst_pct": round(float(v.min()), 3), "best_pct": round(float(v.max()), 3),
            "bad_pct": round(float(np.percentile(v, 10)), 3), "down_share_pct": round(float((v < 0).mean() * 100), 1),
            "abs_mean_pct": round(float(np.abs(v).mean()), 3)}


def upcoming(today: date = None, days: int = 30) -> list:
    """Known and calendar-scheduled events in the next `days` days."""
    today = today or date.today()
    horizon = today + timedelta(days=days)
    out = []
    for d, kind, label, source in EVENTS:
        day = date.fromisoformat(d)
        if today <= day <= horizon:
            out.append({"date": d, "type": kind, "title": label, "source": source})
    budget = date(today.year if today <= date(today.year, 2, 1) else today.year + 1, 2, 1)
    if budget <= horizon and not any(o["type"] == "union_budget" for o in out):
        out.append({"date": budget.isoformat(), "type": "union_budget", "title": f"Union Budget {budget.year}-{(budget.year + 1) % 100:02d}",
                    "source": "1 February by convention since 2017; the date can move"})
    try:
        import economic_calendar
        months, cursor = [], date(today.year, today.month, 1)
        while cursor <= horizon:
            months.append((cursor.year, cursor.month))
            cursor = date(cursor.year + cursor.month // 12, cursor.month % 12 + 1, 1)
        for year, month in months:
            for ev in economic_calendar.get_calendar(year, month):
                title = str(ev.get("title", ""))
                kind = next((t for key, t in _TITLE_TYPES if key in title.lower() and "fomc" not in title.lower()), None)
                day = datetime.strptime(ev["date"], "%Y-%m-%d").date()
                if kind and today <= day <= horizon and not any(o["type"] == kind and o["date"] == ev["date"] for o in out):
                    source = "your calendar" if ev.get("category") == "custom" else "calendar rule (approximate date)"
                    out.append({"date": ev["date"], "type": kind, "title": title, "source": source})
    except Exception:  # noqa: BLE001 - the calendar is optional context
        pass
    return sorted(out, key=lambda e: e["date"])


def study(history: dict, kind: str, positions: dict = None, equity: float = None, backtest: dict = None,
          verified_only: bool = False, earnings: dict = None) -> dict:
    """Event study for `kind` on `history`, applied to the open `positions` ({symbol: {qty, entry_price}})."""
    import sj_swing
    index = history[sj_swing.INDEX]["Close"].dropna()
    dates = index.index
    events, sessions = [], []
    for d, label, source in event_dates(kind, verified_only):
        k = _session(dates, d)
        if k is None or k == 0:
            continue
        sessions.append(k)
        events.append({"date": d, "session": dates[k].strftime("%Y-%m-%d"), "label": label, "source": source,
                       "nifty_pct": round(float((index.iloc[k] / index.iloc[k - 1] - 1) * 100), 3),
                       "nifty_3d_pct": round(float((index.iloc[min(k + 2, len(index) - 1)] / index.iloc[k - 1] - 1) * 100), 3)})
    session_days = {dates[k] for k in sessions}
    normal = index.pct_change().dropna() * 100
    normal = normal[~normal.index.isin(session_days)]
    out = {
        "type": kind, "title": EVENT_TYPES[kind], "verified_only": verified_only,
        "events": events,
        "unverified_events": sum(1 for e in events if e["source"] == UNVERIFIED),
        "market": {"event_day": _stats(e["nifty_pct"] for e in events),
                   "event_3d": _stats(e["nifty_3d_pct"] for e in events),
                   "normal_day": _stats(normal.tolist())},
    }

    if backtest:
        eq = pd.Series(backtest["equity_curve"], index=pd.to_datetime(backtest["equity_dates"]), dtype=float)
        rets = eq.pct_change().dropna() * 100
        on = rets[rets.index.isin(session_days)]
        for e in events:
            ts = pd.Timestamp(e["session"])
            e["sj_book_pct"] = round(float(rets[ts]), 3) if ts in rets.index else None
        spanning, other = [], []
        for t in backtest.get("trade_history", []):
            entry, exit_ = pd.Timestamp(t["entry_time"]), pd.Timestamp(t["exit_time"])
            # Bought at the open on or before the session, still held at its close.
            held = any(entry <= s < exit_ for s in session_days)
            (spanning if held else other).append(t["return_pct"])
        out["strategy"] = {"event_day": _stats(on.tolist()), "normal_day": _stats(rets[~rets.index.isin(session_days)].tolist()),
                           "trades_across_event": _stats(spanning), "other_trades": _stats(other)}

    rows, totals = [], {"median": 0.0, "bad": 0.0, "worst": 0.0}
    for sym, pos in sorted((positions or {}).items()):
        df = history.get(sym)
        if df is None or not len(df):
            rows.append({"symbol": sym, "qty": pos["qty"], "n": 0, "note": "No price history for this symbol"})
            continue
        close = df["Close"].dropna()
        moves = []
        for k in sessions:
            day, prev = dates[k], dates[k - 1]
            if day in close.index and prev in close.index:
                moves.append(float((close[day] / close[prev] - 1) * 100))
        s = _stats(moves)
        last = float(close.iloc[-1])
        value = last * float(pos["qty"])
        row = {"symbol": sym, "qty": pos["qty"], "last_price": round(last, 2), "value": round(value, 2), **s}
        if s["n"]:
            for name, key in (("median", "median_pct"), ("bad", "bad_pct"), ("worst", "worst_pct")):
                row[f"{name}_pnl"] = round(value * s[key] / 100, 2)
                totals[name] += row[f"{name}_pnl"]
        if earnings and sym in earnings:
            row["earnings_date"] = earnings[sym]
        rows.append(row)
    out["positions"] = rows
    out["book"] = {"positions": len(rows), "equity": round(float(equity), 2) if equity else None,
                   **{f"{k}_pnl": round(v, 2) for k, v in totals.items()},
                   **({f"{k}_pct_of_equity": round(v / equity * 100, 3) for k, v in totals.items()} if equity else {})}
    out["enough_history"] = len(events) >= MIN_EVENTS
    out["notes"] = [
        "Each event is measured on the first session that could react to it, close to close.",
        "Position scenarios replay each stock's own moves on past event sessions at today's price and quantity; "
        "bad is the 10th percentile, so about one event in ten was worse.",
        f"{out['unverified_events']} of {len(events)} event dates are unverified." if out["unverified_events"] else
        "Every event date used is confirmed or on the public calendar.",
        "History, not a forecast: past reactions do not bound the next one.",
    ]
    return out
