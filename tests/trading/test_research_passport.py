"""Research passport: identical inputs give one passport, and verify names whatever drifted."""

from dataclasses import asdict

import pytest

import passport
import sj_swing

pytestmark = [pytest.mark.trading, pytest.mark.unit]


@pytest.fixture(scope="module")
def history():
    from marketdata import swing_history
    return sj_swing.completed_only(swing_history(symbols=12, n=900))


def _config(**params):
    return {"params": asdict(sj_swing.SwingParams(**params)), "capital": 100000.0, "start": None,
            "cash_yield": 0.0, "cost_multiplier": 1.0}


def _issue(history, **params):
    cfg = _config(**params)
    return passport.issue("sj_backtest", history, cfg, passport.RUNNERS["sj_backtest"](history, cfg))


def test_identical_inputs_share_one_passport(history):
    first = _issue(history)
    second = _issue(history)
    assert first["id"] == second["id"] and not second["nondeterministic"]
    assert passport.get(first["id"])["runs"] >= 2


def test_any_input_change_gives_a_new_passport(history):
    base = _issue(history)
    assert _issue(history, slots=10)["id"] != base["id"]
    shifted = {k: v.copy() for k, v in history.items()}
    sym = next(s for s in shifted if s != sj_swing.INDEX)
    shifted[sym].loc[shifted[sym].index[-1], "Close"] *= 1.01
    assert passport.data_fingerprint(shifted)["sha256"] != passport.data_fingerprint(history)["sha256"]


def test_data_fingerprint_covers_every_value_and_symbol(history):
    fp = passport.data_fingerprint(history)
    assert fp["symbols"] == sorted(history) and fp["rows"] == sum(len(df) for df in history.values())
    fewer = {k: v for k, v in history.items() if k != sorted(history)[0]}
    assert passport.data_fingerprint(fewer)["sha256"] != fp["sha256"]


def test_a_changed_result_for_the_same_inputs_is_flagged(history, monkeypatch):
    cfg = _config()
    result = passport.RUNNERS["sj_backtest"](history, cfg)
    ref = passport.issue("sj_backtest", history, cfg, result)
    tampered = dict(result, sharpe=result["sharpe"] + 1)
    again = passport.issue("sj_backtest", history, cfg, tampered)
    assert again["id"] == ref["id"] and again["nondeterministic"]
    assert passport.get(ref["id"])["nondeterministic"]


def test_verify_reproduces_an_unchanged_result(history):
    ref = _issue(history, dip_threshold=-0.07)
    v = passport.verify(ref["id"], history)
    assert v["status"] == "REPRODUCED" and not v["result_changes"]


def test_verify_names_revised_prices(history):
    ref = _issue(history, dip_threshold=-0.09)
    revised = {k: v.copy() for k, v in history.items()}
    for sym in revised:
        if sym != sj_swing.INDEX:
            revised[sym][["Open", "High", "Low", "Close"]] *= 0.97   # a re-adjustment, not a new day
    v = passport.verify(ref["id"], revised)
    assert any(c["cause"] == "data" for c in v["causes"])


def test_verify_uses_the_passport_window_not_newer_bars(history):
    ref = _issue(history, max_hold_days=8)
    end = history[sj_swing.INDEX].index[-60]
    older = {k: v[v.index <= end] for k, v in history.items()}
    ref_old = _issue(older, max_hold_days=8)
    assert ref_old["id"] != ref["id"]
    assert passport.verify(ref_old["id"], history)["status"] == "REPRODUCED"


def test_verify_reports_symbols_that_disappeared(history):
    ref = _issue(history, max_hold_days=9)
    gone = {k: v for k, v in history.items() if k != sorted(k for k in history if k != sj_swing.INDEX)[0]}
    assert passport.verify(ref["id"], gone)["status"] == "UNVERIFIABLE"


def test_diff_isolates_the_rule_change(history):
    a = _issue(history, slots=15)
    b = _issue(history, slots=5)
    d = passport.diff(a["id"], b["id"])
    assert d["config"] == [{"field": "params.slots", "before": 15, "after": 5}]
    assert d["data"]["same"] and d["code"]["same"] and not d["costs"]


def test_code_fingerprint_tracks_source_files():
    fp = passport.code_fingerprint("sj_honesty")
    assert set(fp["files"]) == {"sj_swing.py", "sj_engine.py", "costs.py", "honesty.py"}


def test_unknown_kind_is_rejected(history):
    with pytest.raises(ValueError):
        passport.build("nope", history, {}, {})
