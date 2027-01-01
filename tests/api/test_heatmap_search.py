"""The heatmap and the symbol search."""

import numpy as np
import pandas as pd
import pytest

import dashboard
import market_internals
import symbol_search

pytestmark = pytest.mark.api


def history():
    days = pd.bdate_range("2025-01-01", periods=300)
    def bars(closes):
        c = np.asarray(closes, dtype=float)
        return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c}, index=days)
    up, down = np.full(300, 100.0), np.full(300, 50.0)
    up[-1], down[-1] = 103.0, 49.0
    return {"^NSEI": bars(np.full(300, 24000.0)), "HDFCBANK": bars(up), "INFY": bars(down)}


def test_nse_heatmap_comes_from_the_prices_on_disk(admin_client, monkeypatch):
    monkeypatch.setattr(dashboard, "_sj_history", lambda **kwargs: history())
    cells = admin_client.get("/api/heatmap?group=nse_stocks&period=1d").get_json()
    assert [(c["symbol"], c["sector"], c["change_pct"]) for c in cells] == [("HDFCBANK", "Banks", 3.0), ("INFY", "IT", -2.0)]
    assert all(c["d1"] == c["w1"] == c["m1"] == c["change_pct"] for c in cells)


def test_a_stock_without_a_price_today_has_no_day_change():
    prices = history()
    prices["INFY"] = prices["INFY"].iloc[:-1]
    row = next(r for r in market_internals.moves(prices) if r["symbol"] == "INFY")
    assert row["d1"] is None and row["price"] == 50.0


def test_unknown_heatmap_choices_are_refused(admin_client):
    assert admin_client.get("/api/heatmap?group=nope").status_code == 400
    assert admin_client.get("/api/heatmap?period=2y").status_code == 400


def test_every_ticker_is_the_first_result_for_itself(monkeypatch):
    # 80 names that contain "LT" and "V" used to fill the list before the real LT and V were reached.
    crowd = [{"symbol": f"AVLT{i}", "name": f"Alt Venture {i}", "market": "NSE", "sector": ""} for i in range(80)]
    rows = crowd + [{"symbol": "LT", "name": "Larsen & Toubro", "market": "NSE", "sector": ""}] + symbol_search._OTHER_SYMBOLS
    monkeypatch.setattr(symbol_search, "_SEARCH_INDEX", [(e["symbol"], " " + e["name"].upper(), e["sector"].upper(), e["market"], False, e) for e in rows])
    for entry in rows:
        assert symbol_search.search_symbols(entry["symbol"], 5)[0]["symbol"] == entry["symbol"]
    assert symbol_search.search_symbols("btc")[0]["symbol"] == "BTC-USD" and symbol_search.search_symbols("  ") == []
