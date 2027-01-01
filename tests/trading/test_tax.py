"""After-tax returns: Indian capital-gains rules by sale date, set-off, carry-forward and compounding."""

from datetime import date

import pandas as pd
import pytest

import config as cfg
import tax

pytestmark = [pytest.mark.trading, pytest.mark.unit]


def _trade(exit_day, pnl, entry_day=None, qty=10, entry=100.0):
    entry_day = entry_day or (pd.Timestamp(exit_day) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    exit_px = entry + pnl / qty
    return {"symbol": "X", "quantity": qty, "entry": entry, "exit": exit_px, "entry_time": entry_day,
            "exit_time": exit_day, "pnl": pnl}


def _result(trades, start="2022-04-01", end="2026-03-31", capital=100000.0):
    days = pd.bdate_range(start, end)
    eq, running = [], capital
    by_day = {}
    for t in trades:
        by_day[pd.Timestamp(t["exit_time"])] = by_day.get(pd.Timestamp(t["exit_time"]), 0) + t["pnl"]
    for d in days:
        running += by_day.get(d, 0)
        eq.append(running)
    return {"equity_dates": [d.strftime("%Y-%m-%d") for d in days], "equity_curve": eq, "trade_history": trades}


def _stt(t):
    return cfg.DELIVERY_STT_PCT * t["quantity"] * (t["entry"] + t["exit"])


def test_financial_years_run_april_to_march():
    assert tax.fy_of(date(2025, 3, 31)) == 2024 and tax.fy_of(date(2025, 4, 1)) == 2025
    assert tax.fy_label(2024) == "FY2024-25"


def test_short_term_rate_follows_the_sale_date():
    before = tax.after_tax(_result([_trade("2023-06-01", 1000)]), "capital_gains", surcharge=0)
    after = tax.after_tax(_result([_trade("2025-06-02", 1000)]), "capital_gains", surcharge=0)
    t1 = next(y for y in before["years"] if y["fy"] == "FY2023-24")
    t2 = next(y for y in after["years"] if y["fy"] == "FY2025-26")
    gain1 = 1000 + _stt(_trade("2023-06-01", 1000))
    assert t1["tax"] == pytest.approx(gain1 * 0.15 * 1.04, abs=0.01)
    assert t2["tax"] == pytest.approx(gain1 * 0.20 * 1.04, abs=0.01)
    assert t2["stcg_rate_pct"] == 20.0


def test_stt_is_added_back_for_capital_gains_but_not_business():
    t = _trade("2025-06-02", 1000)
    assert tax.taxable_gain(t, "capital_gains") == pytest.approx(1000 + _stt(t))
    assert tax.taxable_gain(t, "business") == 1000


def test_losses_set_off_within_the_year_and_carry_forward():
    trades = [_trade("2022-06-01", -3000), _trade("2022-09-01", 1000),      # FY22-23: net -2000 carried
              _trade("2023-06-01", 2500)]                                    # FY23-24: 2500 - 2000 used
    out = tax.after_tax(_result(trades), "capital_gains", surcharge=0)
    y1 = next(y for y in out["years"] if y["fy"] == "FY2022-23")
    y2 = next(y for y in out["years"] if y["fy"] == "FY2023-24")
    assert y1["tax"] == 0 and y1["losses_carried_forward"] > 1900
    assert y2["losses_set_off_from_earlier"] == pytest.approx(y1["losses_carried_forward"], abs=0.01)
    assert y2["losses_carried_forward"] == 0
    assert y2["taxable"] == pytest.approx(2500 + _stt(trades[2]) - y1["losses_carried_forward"], abs=0.01)


def test_carried_losses_expire_after_eight_years():
    ledger = tax._Ledger()
    ledger.short.append((2010, 500.0))
    ledger.expire(2018)
    assert ledger.short == [(2010, 500.0)]
    ledger.expire(2019)
    assert ledger.short == []


def test_long_term_gains_get_the_exemption():
    t = _trade("2025-08-01", 200000, entry_day="2024-06-01", qty=1000, entry=100.0)
    out = tax.after_tax(_result([t], start="2024-04-01", end="2026-03-31", capital=1e6), "capital_gains", surcharge=0)
    y = next(y for y in out["years"] if y["fy"] == "FY2025-26")
    assert y["long_term_gains"] > 0 and y["short_term_gains"] == 0
    gain = 200000 + _stt(t)
    assert y["tax"] == pytest.approx((gain - 125000) * 0.125 * 1.04, abs=0.01)


def test_business_treatment_uses_the_slab_rate():
    out = tax.after_tax(_result([_trade("2025-06-02", 1000)]), "business", surcharge=0, business_rate=0.30)
    y = next(y for y in out["years"] if y["fy"] == "FY2025-26")
    assert y["tax"] == pytest.approx(1000 * 0.30 * 1.04, abs=0.01)


def test_after_tax_curve_is_lower_and_steps_at_year_end():
    trades = [_trade(f"{y}-0{m}-0{d}", 2000) for y in (2022, 2023, 2024, 2025) for m, d in ((6, 1), (9, 1))]
    r = _result(trades)
    out = tax.after_tax(r, "capital_gains")
    pre, post = r["equity_curve"], out["after_tax_curve"]
    assert all(b <= a + 1e-6 for a, b in zip(pre, post))
    assert out["after_tax_final"] < out["pre_tax_final"]
    assert out["after_tax_cagr_pct"] < out["pre_tax_cagr_pct"]
    gaps = pd.Series([a - b for a, b in zip(pre, post)], index=pd.to_datetime(r["equity_dates"]))
    assert gaps[:"2023-03-31"].max() < 1e-6 and gaps["2023-04-03":].min() > 0


def test_no_gains_no_tax():
    out = tax.after_tax(_result([_trade("2023-06-01", -500)]), "capital_gains")
    assert out["total_tax"] == 0 and out["after_tax_final"] == out["pre_tax_final"]


def test_book_estimate_reports_the_current_year():
    est = tax.book_estimate([_trade("2026-05-04", 1000)], today=date(2026, 11, 2))
    assert est["current_fy"] == "FY2026-27" and est["tax_accrued"] > 0
    assert tax.book_estimate([], today=date(2026, 11, 2))["tax_accrued"] == 0.0


def test_unknown_treatment_is_rejected():
    with pytest.raises(ValueError):
        tax.after_tax(_result([]), "barter")
