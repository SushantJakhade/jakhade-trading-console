"""Files holding what people typed in: a damaged one is reported, never taken for empty and saved over."""

import json
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

import json_store

pytestmark = [pytest.mark.api, pytest.mark.integration]

DAMAGED = ['[{"trade_idx": 1, "notes": "half a fi', "", '{"trade_idx": 1}', "\x00\x00"]


def test_nothing_saved_yet_is_empty(tmp_path):
    path = str(tmp_path / "notes.json")
    empty = []
    assert json_store.read(path, empty) == [] and json_store.read(path, {}) == {}
    json_store.read(path, empty).append("x")
    assert empty == []                                   # the caller's default is never handed out
    with json_store.edit(path, []):
        pass
    assert not os.path.exists(path)                      # an edit that changes nothing writes nothing


@pytest.mark.parametrize("content", DAMAGED)
def test_a_damaged_file_is_never_saved_over(tmp_path, content):
    path = tmp_path / "notes.json"
    path.write_text(content)
    with pytest.raises(json_store.Unreadable, match="notes.json is damaged"):
        json_store.read(str(path), [])
    with pytest.raises(json_store.Unreadable):
        with json_store.edit(str(path), []) as notes:
            notes.append("new")
    assert path.read_text() == content


def test_a_failed_edit_leaves_the_file_and_no_leftovers(tmp_path, monkeypatch):
    path = tmp_path / "notes.json"
    with json_store.edit(str(path), []) as notes:
        notes.append("first")
    with pytest.raises(ZeroDivisionError):
        with json_store.edit(str(path), []) as notes:
            notes.append("second")
            1 / 0

    def full_disk(*args):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(json_store.os, "replace", full_disk)
    with pytest.raises(OSError):
        with json_store.edit(str(path), []) as notes:
            notes.append("third")
    monkeypatch.undo()
    assert json.loads(path.read_text()) == ["first"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.json", "notes.json.lock"]


def _add(args):
    path, value = args
    with json_store.edit(path, []) as notes:
        notes.append(value)


def test_simultaneous_edits_keep_every_change(tmp_path):
    path = str(tmp_path / "notes.json")
    with multiprocessing.get_context("spawn").Pool(3) as pool:
        pool.map(_add, [(path, i) for i in range(45)], chunksize=1)
    with ThreadPoolExecutor(8) as threads:
        list(threads.map(_add, [(path, i) for i in range(45, 90)]))
    assert sorted(json_store.read(path, [])) == list(range(90))


# ── the journal and the calendar ──

@pytest.fixture
def journal(tmp_path, monkeypatch):
    import dashboard
    path = tmp_path / "trade_journal.json"
    monkeypatch.setattr(dashboard, "_journal_file", str(path))
    monkeypatch.setattr(dashboard, "_account_trades", lambda: (journal_trades, 100_000))
    journal_trades = [{"symbol": s, "exit_time": f"2026-12-2{i}T15:20:00", "pnl": 10.0 * i} for i, s in enumerate(("SBIN", "ITC", "TCS", "INFY"))]
    return path


def test_a_damaged_journal_is_reported_and_kept(admin_client, journal):
    journal.write_text(DAMAGED[0])
    for res in (admin_client.get("/api/journal"),
                admin_client.post("/api/journal/note", json={"trade_idx": 2, "notes": "new"})):
        assert res.status_code == 503
        error = res.get_json()["error"]
        assert "trade_journal.json is damaged" in error and str(journal.parent) not in error
    assert journal.read_text() == DAMAGED[0]


def test_notes_change_only_the_fields_sent(admin_client, journal):
    def note(**body):
        assert admin_client.post("/api/journal/note", json={"trade_idx": 3, **body}).status_code == 200
        return json.loads(journal.read_text())
    [first] = note(notes="bought the dip", lessons="wait", tags=["fomo"], rating=4)
    assert (first["notes"], first["lessons"], first["tags"], first["rating"]) == ("bought the dip", "wait", ["FOMO"], 4)
    [second] = note(rating=2)
    assert (second["notes"], second["lessons"], second["tags"], second["rating"]) == ("bought the dip", "wait", ["FOMO"], 2)
    [third] = note(notes="", tags=[])
    assert (third["notes"], third["lessons"], third["tags"]) == ("", "wait", [])
    assert third["created_at"] == first["created_at"]


def test_a_note_stays_with_its_trade(admin_client, journal, monkeypatch):
    import dashboard
    trades = dashboard._account_trades()[0]

    def noted():
        return {t["symbol"]: t["notes"] for t in admin_client.get("/api/journal").get_json() if t.get("notes")}
    # A note from before notes named their trade is found by its place, and names the trade once it is saved again.
    journal.write_text(json.dumps([{"trade_idx": 1, "notes": "old style"}]))
    assert noted() == {"ITC": "old style"}
    assert admin_client.post("/api/journal/note", json={"trade_idx": 1, "rating": 3}).get_json()["note"] == {
        "notes": "old style", "tags": [], "rating": 3, "lessons": ""}
    assert admin_client.post("/api/journal/note", json={"trade_idx": 2, "notes": "it's <b>new</b>"}).status_code == 200
    assert noted() == {"ITC": "old style", "TCS": "it&#x27;s &lt;b&gt;new&lt;/b&gt;"}

    # The account starts again: its first trades must not inherit the notes of the old ones.
    fresh = [{**t, "exit_time": t["exit_time"].replace("2026", "2027")} for t in trades]
    monkeypatch.setattr(dashboard, "_account_trades", lambda: (fresh, 100_000))
    assert noted() == {}
    assert admin_client.post("/api/journal/note", json={"trade_idx": 1, "notes": "fresh"}).status_code == 200
    assert noted() == {"ITC": "fresh"} and len(json.loads(journal.read_text())) == 3
    assert admin_client.post("/api/journal/note", json={"trade_idx": 4, "notes": "x"}).status_code == 404


def test_the_account_trades_come_from_the_engine_or_the_old_state_file(tmp_path, monkeypatch):
    import types

    import dashboard
    path = tmp_path / "portfolio_state.json"
    monkeypatch.setattr(dashboard, "_LEGACY_STATE_FILE", str(path))
    monkeypatch.setattr(dashboard, "engine", None)
    assert dashboard._account_trades() == ([], 1000)
    path.write_text(json.dumps({"trade_history": [{"symbol": "OLD"}], "initial_capital": 5000}))
    assert dashboard._account_trades() == ([{"symbol": "OLD"}], 5000)
    path.write_text("[1, 2")
    assert dashboard._account_trades() == ([], 1000)
    state = types.SimpleNamespace(initial_capital=100_000)
    monkeypatch.setattr(dashboard, "engine", types.SimpleNamespace(get_trades=lambda: [], rm=types.SimpleNamespace(state=state)))
    assert dashboard._account_trades() == ([], 100_000)


def test_a_damaged_events_file_hides_only_the_users_own_events(admin_client, tmp_path, monkeypatch):
    import economic_calendar
    path = tmp_path / "custom_events.json"
    path.write_text(DAMAGED[0])
    monkeypatch.setattr(economic_calendar, "_CUSTOM_EVENTS_FILE", str(path))
    events = admin_client.get("/api/calendar?year=2026&month=12").get_json()
    assert any("Christmas" in e["title"] for e in events)
    res = admin_client.post("/api/calendar/event", json={"title": "AGM", "date": "2026-12-30"})
    assert res.status_code == 503 and "custom_events.json is damaged" in res.get_json()["error"]
    assert path.read_text() == DAMAGED[0]
