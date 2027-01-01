"""Edge audit routes: SJ ghost ledger, SJ honesty score, live ghost ledger, trial recording."""

from unittest.mock import patch

import pytest

pytestmark = [pytest.mark.api, pytest.mark.integration]


@pytest.fixture
def sj_history(monkeypatch):
    """Serve a synthetic universe instead of downloading ten years from Yahoo."""
    import sj_swing
    from marketdata import swing_history
    hist = swing_history(symbols=20, n=1100)
    monkeypatch.setattr(sj_swing, "load_history", lambda *a, **k: dict(hist))
    import dashboard
    dashboard._sj_research_cache.clear()
    dashboard._sj_validation_cache.clear()
    return hist


def test_edge_audit_routes_require_sign_in(client):
    for path in ("/api/sj/ghost-ledger", "/api/sj/honesty", "/api/ghost-ledger/live"):
        assert client.get(path).status_code in (302, 401, 403)


def test_ghost_ledger_grades_the_default_rules_and_caches_them(admin_client, sj_history):
    import ghost_ledger
    first = admin_client.get("/api/sj/ghost-ledger")
    assert first.status_code == 200
    body = first.get_json()
    assert body["source"] == "sj_v2_backtest" and body["as_of"]
    assert {"gate", "verdict", "net_effect", "recent"} <= set(body["gates"][0])
    with patch.object(ghost_ledger, "sj_backtest_scorecard", side_effect=AssertionError("cache missed")):
        assert admin_client.get("/api/sj/ghost-ledger").get_json() == body


def test_ghost_ledger_runs_custom_rules_fresh(admin_client, sj_history):
    default = admin_client.get("/api/sj/ghost-ledger").get_json()
    custom = admin_client.post("/api/sj/ghost-ledger", json={"slots": 1})
    assert custom.status_code == 200
    slots = {g["gate"]: g for g in custom.get_json()["gates"]}.get("slots_full")
    assert slots and slots["blocked"] > {g["gate"]: g for g in default["gates"]}.get("slots_full", {"blocked": 0})["blocked"]
    assert admin_client.post("/api/sj/ghost-ledger", json={"slots": 0}).status_code == 400


def test_honesty_score_reports_a_grade_with_evidence(admin_client, sj_history):
    response = admin_client.get("/api/sj/honesty")
    assert response.status_code == 200
    body = response.get_json()
    assert body["grade"] in "ABCDF"
    assert {c["key"] for c in body["checks"]} >= {"multiple_testing", "cost_fragility", "survivorship"}


def test_custom_sj_backtests_are_recorded_as_trials(admin_client, sj_history):
    import honesty
    before = honesty.trial_stats("SJ_SWING")["configs"]
    assert admin_client.post("/api/sj/backtest", json={}).status_code == 200
    assert honesty.trial_stats("SJ_SWING")["configs"] == before          # defaults are already counted
    assert admin_client.post("/api/sj/backtest", json={"dip_threshold": -0.07}).status_code == 200
    assert admin_client.post("/api/sj/backtest", json={"dip_threshold": -0.07}).status_code == 200
    assert honesty.trial_stats("SJ_SWING")["configs"] == before + 1      # reruns count once


def test_a_new_trial_refreshes_the_cached_honesty_score(admin_client, sj_history):
    import honesty
    first = admin_client.get("/api/sj/honesty").get_json()
    honesty.record_trial("SJ_SWING", {"qa": "extra-config"}, 0.5, 1000, 50)
    second = admin_client.get("/api/sj/honesty").get_json()
    assert second["trials"]["yours"] == first["trials"]["yours"] + 1


def test_live_ghost_ledger_answers_json(admin_client):
    response = admin_client.get("/api/ghost-ledger/live")
    assert response.status_code == 200
    body = response.get_json()
    assert body["source"] == "paper_engine" and isinstance(body["gates"], list)


def test_intraday_backtest_carries_an_honesty_grade(admin_client):
    response = admin_client.post("/api/backtest/run", json={"capital": 100000, "days": 10,
                                                            "symbols": ["RELIANCE", "SBIN"]})
    assert response.status_code == 200
    honesty_block = response.get_json()["honesty"]
    assert honesty_block["grade"] == "F"            # generated prices
    assert next(c for c in honesty_block["checks"] if c["key"] == "real_data")["status"] == "fail"


def test_disabled_sj_offers_no_ideas_without_downloading(admin_client, monkeypatch):
    import sj_swing
    monkeypatch.setattr(sj_swing, "load_history", lambda *a, **k: (_ for _ in ()).throw(AssertionError("downloaded")))
    with patch("dashboard._disabled_strategies", {"SJ_ALGO"}):
        response = admin_client.get("/api/sj/ideas")
    assert response.status_code == 200
    assert response.get_json()["ideas"] == [] and response.get_json()["enabled"] is False


def test_sj_setups_scan_and_ideas_share_one_scan(admin_client, sj_history):
    import sj_swing
    real_scan = sj_swing.scan
    calls = []

    def counting_scan(*args, **kwargs):
        calls.append(1)
        return real_scan(*args, **kwargs)

    hist = dict(sj_history)
    with patch.object(sj_swing, "scan", counting_scan), \
            patch.object(sj_swing, "load_history", lambda *a, **k: hist):
        for path in ("/api/sj/setups", "/api/sj/scan", "/api/sj/ideas", "/api/sj/setups"):
            assert admin_client.get(path).status_code == 200
    assert len(calls) == 1


# ── Research passports, event stress, desk calibration, after-tax ──

def test_research_results_carry_passports_that_verify(admin_client, sj_history):
    bt = admin_client.post("/api/sj/backtest", json={"dip_threshold": -0.09}).get_json()
    ref = bt["passport"]
    assert ref and len(ref["id"]) == 16
    listed = admin_client.get("/api/passports?kind=sj_backtest").get_json()["passports"]
    assert ref["id"] in {p["id"] for p in listed}
    full = admin_client.get(f"/api/passports/{ref['id']}").get_json()
    assert full["config"]["params"]["dip_threshold"] == -0.09 and full["data"]["sha256"].startswith(ref["data_sha256"])
    verified = admin_client.post(f"/api/passports/{ref['id']}/verify").get_json()
    assert verified["status"] == "REPRODUCED"
    assert admin_client.get("/api/sj/ghost-ledger").get_json()["passport"]["kind"] == "sj_ghost_ledger"


def test_passport_diff_and_bad_ids(admin_client, sj_history):
    a = admin_client.post("/api/sj/backtest", json={"slots": 12}).get_json()["passport"]["id"]
    b = admin_client.post("/api/sj/backtest", json={"slots": 8}).get_json()["passport"]["id"]
    d = admin_client.get(f"/api/passports/diff?a={a}&b={b}").get_json()
    assert d["config"] == [{"field": "params.slots", "before": 12, "after": 8}]
    assert admin_client.get("/api/passports/not-a-passport").status_code == 404
    assert admin_client.get("/api/passports/0123456789abcdef").status_code == 404
    assert admin_client.post("/api/passports/0123456789abcdef/verify").status_code == 404
    assert admin_client.get("/api/passports/diff?a=x&b=y").status_code == 400
    assert admin_client.get("/api/passports?kind=bogus").status_code == 400


def test_event_stress_answers_for_each_event_type(admin_client, sj_history):
    for kind in ("rbi_policy", "union_budget", "election_result"):
        body = admin_client.get(f"/api/sj/event-stress?type={kind}").get_json()
        assert body["type"] == kind and "market" in body and isinstance(body["upcoming"], list)
    only = admin_client.get("/api/sj/event-stress?type=rbi_policy&verified_only=1").get_json()
    assert only["unverified_events"] == 0
    assert admin_client.get("/api/sj/event-stress?type=fomc").status_code == 400
    assert admin_client.get("/api/sj/event-stress?verified_only=maybe").status_code == 400


def test_desk_calibration_route(admin_client):
    body = admin_client.get("/api/agents/calibration").get_json()
    assert {"settled_runs", "agents", "headline"} <= set(body)


def test_sj_backtest_and_book_report_tax(admin_client, sj_history):
    bt = admin_client.post("/api/sj/backtest", json={}).get_json()
    t = bt["after_tax"]
    assert t["after_tax_cagr_pct"] <= t["pre_tax_cagr_pct"]
    assert len(t["after_tax_curve"]) == len(bt["equity_curve"])
    book = admin_client.get("/api/sj/book").get_json()
    assert "tax" in book
