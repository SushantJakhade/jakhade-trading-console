"""Companies that trade in one currency and file their accounts in another.

Infosys files in dollars. Its accounts were printed with a rupee sign and divided by a rupee market
value: a 7% free cash flow yield read as 0.08% and pulled its Value score down.
"""

import pandas as pd
import pytest

import market_data
import research

pytestmark = [pytest.mark.trading, pytest.mark.unit]

INFO = {"currency": "INR", "financialCurrency": "USD", "marketCap": 4000e9, "totalDebt": 1e9, "totalCash": 3e9, "ebitda": 5e9,
        "totalRevenue": 20e9, "freeCashflow": 3e9, "operatingCashflow": 4e9, "enterpriseToEbitda": 895.0, "currentPrice": 1000.0}


@pytest.fixture
def rate(monkeypatch):
    """Stands in for Yahoo's exchange rate; set `rate["value"]` to None for an outage."""
    quote = {"value": 90.0, "asked": []}

    class Ticker:
        def __init__(self, name):
            quote["asked"].append(name)

        def history(self, **kwargs):
            if quote["value"] is None:
                raise ConnectionError("offline")
            return pd.DataFrame({"Close": [quote["value"]]}, index=pd.to_datetime(["2026-12-24"]))

    monkeypatch.setattr(market_data, "_cache", {})
    monkeypatch.setattr(research.yf, "Ticker", Ticker)
    return quote


def test_accounts_are_converted_to_the_currency_of_the_share(rate):
    info = research.in_listed_currency(INFO, research.accounts_rate(INFO))
    metrics = research.build_metrics(info, [], {})
    assert metrics["free_cf"] == 270e9 and metrics["fcf_yield"] == 6.75
    assert metrics["enterprise_value"] == 4000e9 - 180e9
    assert metrics["ev_ebitda"] == round(3820 / 450, 2) and metrics["ps"] == round(4000 / 1800, 2)
    assert research._converted([{"period": "2026-03-31", "revenue": 2.0, "eps": None}], 90.0) == [{"period": "2026-03-31", "revenue": 180.0, "eps": None}]
    research.accounts_rate(INFO)
    assert rate["asked"] == ["USDINR=X"]                     # the second time comes from the cache


def test_same_currency_is_left_alone(rate):
    for info in ({**INFO, "financialCurrency": "INR"}, {"currency": "GBp", "financialCurrency": "GBP"}, {"currency": "INR"}):
        assert research.accounts_rate(info) == 1.0 and research.in_listed_currency(info, 1.0) is info
    assert rate["asked"] == []


def test_without_a_rate_the_accounts_are_blank_not_wrong(rate):
    rate["value"] = None
    info = research.in_listed_currency(INFO, research.accounts_rate(INFO))
    metrics = research.build_metrics(info, research._converted([{"period": "2026-03-31", "revenue": 2.0}], None), {})
    assert [metrics[k] for k in ("free_cf", "fcf_yield", "enterprise_value", "ev_ebitda", "ps", "net_debt")] == [None] * 6
    assert metrics["market_cap"] == 4000e9


def test_bars_of_a_coin_below_a_cent_keep_their_digits():
    row = {"Open": 3.9312e-06, "High": 4.1277e-06, "Low": 3.8e-06, "Close": 3.93e-06, "Volume": 1.0}
    bar = market_data._bars_from_history(pd.DataFrame([row], index=pd.to_datetime(["2026-12-24"]).tz_localize("UTC")))[0]
    assert (bar["open"], bar["high"], bar["close"]) == (3.9312e-06, 4.1277e-06, 3.93e-06)
    assert market_data._fine_price(92.931234) == 92.931234
