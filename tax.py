"""After-tax returns for Indian equity delivery trades.

A backtest's CAGR is what the strategy earns before the government's share.
This applies Indian income tax to every closed trade and rebuilds the equity
curve after tax, so the headline number is the one you would keep.

Two treatments, chosen by TAX_TREATMENT:

    capital_gains (default)  listed shares with STT paid
        held 12 months or less  short-term, s.111A: 15%, 20% on sales from
                                23 Jul 2024
        held longer             long-term, s.112A: 10% above Rs 1 lakh a year,
                                12.5% above Rs 1.25 lakh from 23 Jul 2024
        Short-term losses offset either kind of gain, long-term losses only
        long-term gains; what is left carries forward 8 years. STT is not a
        deductible expense, so it is added back to each trade's gain.
    business                 frequent trading taxed as business income at
                             TAX_BUSINESS_RATE; every charge including STT is
                             deductible and losses carry forward 8 years.

Both add 4% health and education cess and TAX_SURCHARGE_PCT. Tax for a
financial year (April to March) leaves the account at the year's end;
because SJ v2 sizes positions on equity, later gains shrink in proportion.
Not modelled: unused basic exemption, rebates, other income, advance-tax
interest, and the open year's tax is shown as accrued. Not tax advice.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

import config as cfg

RATE_CHANGE = date(2024, 7, 23)
STCG_RATE = (0.15, 0.20)          # before, on/after RATE_CHANGE
LTCG_RATE = (0.10, 0.125)
LTCG_EXEMPTION = (100000.0, 125000.0)
CESS = 0.04
CARRY_YEARS = 8


def fy_of(day: date) -> int:
    """Financial year by its starting calendar year: 2024 means April 2024 - March 2025."""
    return day.year if day.month >= 4 else day.year - 1


def fy_label(fy: int) -> str:
    return f"FY{fy}-{(fy + 1) % 100:02d}"


def _day(value) -> date:
    return pd.Timestamp(value).date()


def taxable_gain(trade: dict, treatment: str, cost_multiplier: float = 1.0) -> float:
    """Gain the tax is charged on: net P&L, plus STT back for capital gains."""
    pnl = float(trade["pnl"])
    if treatment == "business":
        return pnl
    qty = float(trade["quantity"])
    stt = cfg.DELIVERY_STT_PCT * qty * (float(trade["entry"]) + float(trade["exit"])) * cost_multiplier
    return pnl + stt if cfg.APPLY_TRANSACTION_COSTS else pnl


def _classify(trade: dict) -> str:
    held = (_day(trade["exit_time"]) - _day(trade["entry_time"])).days
    return "long" if held > 365 else "short"


class _Ledger:
    """Carried-forward losses by kind, oldest first: [(fy, amount)]."""

    def __init__(self):
        self.short, self.long = [], []

    def expire(self, fy):
        self.short = [(y, a) for y, a in self.short if fy - y <= CARRY_YEARS]
        self.long = [(y, a) for y, a in self.long if fy - y <= CARRY_YEARS]

    @staticmethod
    def use(pool, gain):
        """Spend losses from `pool` against `gain`; returns (gain left, amount used)."""
        used = 0.0
        while pool and gain > 0:
            y, amount = pool[0]
            take = min(amount, gain)
            gain, used = gain - take, used + take
            pool[0] = (y, amount - take)
            if pool[0][1] <= 1e-9:
                pool.pop(0)
        return gain, used

    def carried(self):
        return round(sum(a for _, a in self.short) + sum(a for _, a in self.long), 2)


def _year_tax(fy, stg, stl, ltg, ltl, ledger, treatment, surcharge, business_rate, rate_mix):
    """Tax for one financial year, after this year's and brought-forward set-off."""
    ledger.expire(fy)
    if treatment == "business":
        net = stg + ltg - stl - ltl
        if net < 0:
            ledger.short.append((fy, -net))
            return {"taxable": 0.0, "tax": 0.0, "set_off": 0.0}
        net, used = _Ledger.use(ledger.short, net)
        tax = net * business_rate
        return {"taxable": round(net, 2), "tax": tax * (1 + surcharge) * (1 + CESS), "set_off": round(used, 2)}
    # Same-year set-off: short-term loss against short-term then long-term gain.
    short = stg - stl
    long_ = ltg - ltl
    if short < 0:
        absorb = min(-short, max(long_, 0.0))
        long_ -= absorb
        short += absorb
    if short < 0:
        ledger.short.append((fy, -short))
        short = 0.0
    if long_ < 0:
        ledger.long.append((fy, -long_))
        long_ = 0.0
    short, used_s = _Ledger.use(ledger.short, short)
    long_, used_l1 = _Ledger.use(ledger.long, long_)
    long_, used_l2 = _Ledger.use(ledger.short, long_)
    stcg_rate, ltcg_rate, exemption = rate_mix
    long_taxable = max(0.0, long_ - exemption)
    tax = short * stcg_rate + long_taxable * ltcg_rate
    return {"taxable": round(short + long_taxable, 2), "tax": tax * (1 + surcharge) * (1 + CESS),
            "set_off": round(used_s + used_l1 + used_l2, 2)}


def _rates_for(fy: int, trades_in_year) -> tuple:
    """Gain-weighted 111A/112A rates for a year that may straddle 23 Jul 2024."""
    gains_new = sum(max(g, 0) for d, g, _ in trades_in_year if d >= RATE_CHANGE)
    gains_all = sum(max(g, 0) for _, g, _ in trades_in_year)
    if gains_all > 0:
        w = gains_new / gains_all
    else:  # nothing taxable: quote the rate in force at the year's end
        w = 1.0 if date(fy + 1, 3, 31) >= RATE_CHANGE else 0.0
    exemption = LTCG_EXEMPTION[1] if fy >= 2024 else LTCG_EXEMPTION[0]
    return (STCG_RATE[0] * (1 - w) + STCG_RATE[1] * w, LTCG_RATE[0] * (1 - w) + LTCG_RATE[1] * w, exemption)


def after_tax(result: dict, treatment: str = None, surcharge: float = None, business_rate: float = None) -> dict:
    """Tax by financial year and the after-tax equity curve for an SJ v2 backtest result."""
    treatment = treatment or cfg.TAX_TREATMENT
    if treatment not in ("capital_gains", "business"):
        raise ValueError("treatment must be capital_gains or business")
    surcharge = cfg.TAX_SURCHARGE_PCT if surcharge is None else surcharge
    business_rate = cfg.TAX_BUSINESS_RATE if business_rate is None else business_rate
    cost_multiplier = float(result.get("cost_multiplier", 1.0))
    dates = pd.to_datetime(result["equity_dates"])
    pre = pd.Series(result["equity_curve"], index=dates, dtype=float)
    trades = sorted(result.get("trade_history", []), key=lambda t: t["exit_time"])
    by_year = {}
    for t in trades:
        d = _day(t["exit_time"])
        by_year.setdefault(fy_of(d), []).append((d, taxable_gain(t, treatment, cost_multiplier), _classify(t)))
    first_fy, last_fy = fy_of(dates[0].date()), fy_of(dates[-1].date())
    ledger, factor = _Ledger(), 1.0
    payments, years = [], []
    for fy in range(first_fy, last_fy + 1):
        items = by_year.get(fy, [])
        scaled = [(d, g * factor, kind) for d, g, kind in items]
        stg = sum(g for _, g, k in scaled if k == "short" and g > 0)
        stl = -sum(g for _, g, k in scaled if k == "short" and g < 0)
        ltg = sum(g for _, g, k in scaled if k == "long" and g > 0)
        ltl = -sum(g for _, g, k in scaled if k == "long" and g < 0)
        rates = _rates_for(fy, scaled)
        year = _year_tax(fy, stg, stl, ltg, ltl, ledger, treatment, surcharge, business_rate, rates)
        end = min(pd.Timestamp(date(fy + 1, 3, 31)), dates[-1])
        at = pre[pre.index <= end]
        equity_before = float(at.iloc[-1]) * factor if len(at) else float(pre.iloc[0]) * factor
        tax = min(year["tax"], equity_before)
        if tax > 0:
            payments.append((end, factor * (1 - tax / equity_before) if equity_before > 0 else factor))
            factor = payments[-1][1]
        years.append({
            "fy": fy_label(fy), "trades": len(items), "short_term_gains": round(stg, 2),
            "short_term_losses": round(stl, 2), "long_term_gains": round(ltg, 2),
            "long_term_losses": round(ltl, 2), "losses_set_off_from_earlier": year["set_off"],
            "taxable": year["taxable"], "tax": round(tax, 2),
            "stcg_rate_pct": round(float(rates[0]) * 100, 2) if treatment == "capital_gains" else None,
            "losses_carried_forward": ledger.carried(),
            "accrued": fy == last_fy and dates[-1].date() < date(fy + 1, 3, 31),
        })
    factors = pd.Series(1.0, index=dates)
    for when, f in payments:
        factors[factors.index > when] = f
    if payments and payments[-1][0] == dates[-1]:
        factors.iloc[-1] = payments[-1][1]   # the open year's accrued tax counts at the last mark
    post = pre * factors
    span_years = max((dates[-1] - dates[0]).days / 365.25, 1e-9)

    def cagr(series):
        if series.iloc[-1] <= 0:
            return -100.0
        return round(float((series.iloc[-1] / series.iloc[0]) ** (1 / span_years) - 1) * 100, 2)

    total_tax = round(sum(y["tax"] for y in years), 2)
    gains = sum(max(y["taxable"], 0) for y in years)
    pre_cagr, post_cagr = cagr(pre), cagr(post)
    return {
        "treatment": treatment,
        "surcharge_pct": round(surcharge * 100, 2), "cess_pct": CESS * 100,
        "business_rate_pct": round(business_rate * 100, 2) if treatment == "business" else None,
        "pre_tax_cagr_pct": pre_cagr, "after_tax_cagr_pct": post_cagr,
        "tax_drag_pct_per_year": round(pre_cagr - post_cagr, 2),
        "pre_tax_final": round(float(pre.iloc[-1]), 2), "after_tax_final": round(float(post.iloc[-1]), 2),
        "after_tax_total_return_pct": round(float(post.iloc[-1] / post.iloc[0] - 1) * 100, 2),
        "total_tax": total_tax,
        "effective_rate_on_taxable_pct": round(total_tax / gains * 100, 2) if gains > 0 else 0.0,
        "years": years,
        "after_tax_curve": [round(float(v), 2) for v in post],
        "notes": [
            "Tax for each financial year leaves the account on 31 March; the open year is shown as accrued.",
            "Later gains shrink in proportion, because positions are sized on equity.",
            "Not modelled: unused basic exemption, rebates, other income and advance-tax interest. Not tax advice.",
        ],
    }


def book_estimate(trades: list, today: date = None, treatment: str = None) -> dict:
    """Tax so far on the paper book's closed trades, by financial year (no compounding)."""
    today = today or date.today()
    treatment = treatment or cfg.TAX_TREATMENT
    if not trades:
        return {"treatment": treatment, "years": [], "current_fy": fy_label(fy_of(today)), "tax_accrued": 0.0}
    days = sorted({_day(t["exit_time"]) for t in trades})
    # Reuse after_tax on a flat curve: no compounding, just the year-by-year bill.
    pseudo = {"equity_dates": [days[0].isoformat(), max(today, days[-1]).isoformat()],
              "equity_curve": [1e12, 1e12], "trade_history": trades}
    out = after_tax(pseudo, treatment)
    current = fy_label(fy_of(today))
    return {"treatment": treatment, "years": out["years"], "current_fy": current,
            "tax_accrued": round(sum(y["tax"] for y in out["years"] if y["fy"] == current), 2),
            "total_tax": out["total_tax"]}
