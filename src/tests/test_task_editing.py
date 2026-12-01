"""Task editing, piece A of docs/work/tasks-editing-reading-contract.md:
migration 052, the New York task day, scored matching, the new voice actions,
the change log and undo, calendar blocks on move, the REST routes and the
daily cleanup. Offline, with fake names and a fake calendar only."""

import asyncio
import json
import os
import socket
import sqlite3
import time
from contextlib import closing
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import brain
import calendar_tools
import database
import lists_tasks
import pending_action as pa
import server
import sessions
import task_changes
import task_intent
import task_matching
import tasks_view
from task_intent import Intent
from test_task_intent import block, turn  # noqa: F401  (turn is a fixture)

# Wednesday Nov 25 2026, noon in New York (17:00 UTC). The task day is the 25th.
NOON_UTC = datetime(2026, 11, 25, 17, 0, tzinfo=timezone.utc)
WEDNESDAY = date(2026, 11, 25)


@pytest.fixture(autouse=True)
def no_outstanding_block_writes(monkeypatch):
    """A timed-out write stays recorded per event; each test starts with none,
    and no queued write outlives its test."""
    monkeypatch.setattr(tasks_view, "_INFLIGHT", {})
    yield
    for future in list(tasks_view._INFLIGHT.values()):
        try:
            future.result(timeout=5)
        except Exception:
            pass


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """The one real clock read (database._utc_now) is fixed, so every task day,
    change time and undo window in these tests is the same whatever day they run."""
    state = {"now": NOON_UTC}
    monkeypatch.setattr(database, "_utc_now", lambda: state["now"])
    return state


@pytest.fixture
def client(db):
    server.app.dependency_overrides[server.get_current_user] = lambda: "fake-actor"
    yield TestClient(server.app)
    server.app.dependency_overrides.clear()


def _changes(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute("SELECT * FROM task_changes ORDER BY id")]


def _task(db, task_id):
    return db.get_task(task_id)


def _say(turn, words, blocks=(), intent=None):
    return asyncio.run(turn.run(words, list(blocks), intent=intent))


# ── Migration 052 ──

def _at(tmp_path, monkeypatch, version):
    path = str(tmp_path / f"at_{version}.db")
    monkeypatch.setattr(database, "DB_PATH", path)
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= version])
        database.init_db()
    return path


def test_053_is_registered_after_51_with_a_gap_for_sec5():
    versions = [version for version, _ in database.MIGRATIONS]
    # 054 (pause and schedules), 055 (placement) and 056 (the Hevy coach) follow;
    # SEC5 takes 057 when it rebases.
    assert versions[-5:] == [52, 53, 54, 55, 56] and versions[-6] == 51
    assert versions == sorted(versions)


def test_053_from_51_keeps_every_row_and_adds_only_its_column_and_tables(tmp_path, monkeypatch):
    path = _at(tmp_path, monkeypatch, 51)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO tasks (id, text, recurrence, created_at) VALUES (1, 'Reading', 'daily', '2026-11-20')")
        conn.execute("INSERT INTO task_completions VALUES (1, '2026-11-24')")
        before = conn.execute("SELECT * FROM tasks").fetchall()
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= 52])
        database.init_db()
        database.init_db()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (52,)
        after = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert after - tables == {"task_changes", "request_keys"}
        rows = conn.execute("SELECT * FROM tasks").fetchall()
        assert [row[:-1] for row in rows] == before and rows[0][-1] is None
        assert conn.execute("SELECT * FROM task_completions").fetchall() == [(1, "2026-11-24")]
        # Old code names its own columns, so its insert still works.
        conn.execute("INSERT INTO tasks (text, recurrence, created_at) VALUES ('Old', NULL, 't')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO task_changes (at, origin, kind, summary, undoable, records) "
                         "VALUES ('t', 'phone', 'k', 's', 1, '[]')")


def test_053_refuses_an_incompatible_weekdays_column():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE tasks (id INTEGER PRIMARY KEY, weekdays INTEGER NOT NULL)")
    with pytest.raises(sqlite3.OperationalError):
        database._migration_052_task_weekdays_and_changes(conn)


# ── The task day is New York's ──

@pytest.fixture
def utc_process(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_task_day_in_a_utc_process_is_new_yorks(db, clock, utc_process, client):
    # 08:30 UTC on Dec 1 is 03:30 in New York: still Nov 30's task day, while the
    # process's own clock reads Dec 1.
    clock["now"] = datetime(2026, 12, 1, 8, 30, tzinfo=timezone.utc)
    assert database.task_day() == "2026-11-30"
    assert database.task_day(datetime(2026, 12, 1, 8, 30, tzinfo=timezone.utc)) == "2026-11-30"
    daily = db.add_task("Reading", "daily")
    one = db.add_task("Call the bank", scheduled_for="2026-11-30")
    # Complete and reopen through the app, with no day sent.
    body = client.post(f"/tasks/{daily}/complete").json()
    assert body["day"] == "2026-11-30" and db.task_completed_on(daily, "2026-11-30")
    client.post(f"/tasks/{daily}/reopen")
    assert not db.task_completed_on(daily, "2026-11-30")
    assert client.post(f"/tasks/{one}/complete").json()["day"] == "2026-11-30"
    # Skip through the voice tool, with no validated day.
    assert lists_tasks.task_skip_today_tool("Reading") == "Skipped Reading for today."
    assert db.task_skipped_on(daily, "2026-11-30")
    assert client.get("/tasks/overview").json()["today"] == "2026-11-30"


# ── Matching ──

ROWS = [(1, "Call the bank"), (2, "Pay the bank"), (3, "Water plants"), (4, "Reading")]


def test_bank_thing_finds_call_the_bank():
    match = task_matching.choose("bank thing", ROWS[:1] + ROWS[2:])
    assert match.kind == "one" and match.row[1] == "Call the bank"


def test_two_candidates_ask_with_their_full_titles():
    match = task_matching.choose("bank thing", ROWS)
    assert match.kind == "ask" and match.text == "Which one: Call the bank or Pay the bank?"


def test_a_lead_of_point_two_acts_and_less_asks():
    rows = [(1, "Call bank manager"), (2, "Call the band")]
    first, second = [value for value, _ in task_matching.ranked("call bank", rows)]
    assert first - second >= 0.20
    assert task_matching.choose("call bank", rows).row[0] == 1
    close = [(1, "Call the bank today please"), (2, "Call the bank")]
    first, second = [value for value, _ in task_matching.ranked("call the bank today", close)]
    assert 0 < first - second < 0.20
    assert task_matching.choose("call the bank today", close).kind == "ask"


def test_two_exact_titles_ask():
    match = task_matching.choose("reading", [(1, "Reading"), (2, "reading")])
    assert match.kind == "ask"


def test_more_than_three_close_candidates_say_more_of_the_name():
    rows = [(n, f"Bank {word}") for n, word in enumerate(["call", "visit", "email", "letter"], 1)]
    match = task_matching.choose("bank", rows)
    assert match.kind == "many" and match.text == "4 tasks match 'bank'. Say more of the name."


def test_normalizing_drops_filler_and_folds_plurals():
    assert task_matching.normalize("Water the Plants!") == task_matching.normalize("water my plant")
    assert task_matching.score("the bills thing", "Pay bills") == 0.9


def test_voice_complete_with_a_fuzzy_name(turn, db):
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    result = _say(turn, "I finished the bank thing", [block("task_complete", {"task": "bank thing"})],
                  Intent("task_complete", "bank thing"))
    assert result.text == "Marked done: Call the bank."
    assert _task(db, task_id)["status"] == "done"


def test_two_candidates_ask_then_the_second_one_acts(turn, db):
    first = db.add_task("Call the bank", scheduled_for="2026-11-25")
    second = db.add_task("Pay the bank", scheduled_for="2026-11-25")
    asked = _say(turn, "remove the bank thing")
    assert asked.text == "Nothing was changed. Which one: Call the bank or Pay the bank?"
    assert _task(db, first)["archived_at"] is None and _task(db, second)["archived_at"] is None
    done = _say(turn, "the second one", [block("archive_task", {"task": "Pay the bank"})])
    assert "Pay the bank" in done.text
    assert _task(db, second)["archived_at"] is not None and _task(db, first)["archived_at"] is None


def test_a_model_that_writes_the_full_title_still_matches_his_words(turn, db):
    # Nov 29 2026 run: the intent call sees his task list, so for "Delete the
    # bank thing" it wrote "Call the bank", which he never said, and the turn
    # refused. His own words are matched instead.
    db.add_task("Reading", "daily")
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    result = _say(turn, "Delete the bank thing", [block("archive_task", {"task": "Call the bank"})],
                  Intent("task_archive", "Call the bank"))
    assert "Call the bank" in result.text and _task(db, task_id)["archived_at"] is not None


def test_a_title_none_of_his_words_name_is_still_refused(turn, db):
    task_id = db.add_task("Pay rent", scheduled_for="2026-11-25")
    db.add_task("Call the bank", scheduled_for="2026-11-25")
    result = _say(turn, "Delete the bank thing", [block("archive_task", {"task": "Pay rent"})],
                  Intent("task_archive", "Pay rent"))
    assert result.text == "Nothing was changed. I'm not sure which one you mean. Please say it again."
    assert _task(db, task_id)["archived_at"] is None


def test_neither_writes_nothing(turn, db):
    db.add_task("Call the bank", scheduled_for="2026-11-25")
    db.add_task("Pay the bank", scheduled_for="2026-11-25")
    _say(turn, "remove the bank thing")
    before = _changes(db)
    _say(turn, "neither", [])
    assert _changes(db) == before
    assert len(db.active_tasks_matching("bank")) == 2


def test_a_done_task_says_already_done(turn, db):
    task_id = db.add_task("Reading", "daily")
    db.complete_task(task_id, day="2026-11-25")
    before = _changes(db)
    result = _say(turn, "I finished reading", [block("task_complete", {"task": "reading"})])
    assert result.text == "Nothing was changed. Reading is already done today."
    assert _changes(db) == before


def test_no_match_lists_todays_titles(turn, db):
    db.add_task("Reading", "daily")
    result = _say(turn, "I finished the laundry", [], Intent("task_complete", "laundry"))
    assert result.text == "Nothing was changed. No task matches 'laundry'. Today's list: Reading."


# ── Weekday repeats ──

def test_every_sunday_stores_weekday_seven(turn, db):
    result = _say(turn, "add stretch every Sunday")
    task = db.task_candidates("2026-11-25")[0]
    assert (task["text"], task["recurrence"], task["weekdays"]) == ("Stretch", "daily", "7")
    assert result.text == "Added the repeating task: Stretch, every Sunday."


def test_on_thursdays_and_two_days(turn, db):
    _say(turn, "add stretch on Thursdays")
    _say(turn, "add water plants Mondays and Thursdays", intent=Intent("task_add", "water plants",
                                                                       "Mondays and Thursdays"))
    rows = {t["text"]: t["weekdays"] for t in db.task_candidates("2026-11-25")}
    assert rows == {"Stretch": "4", "Water plants": "1,4"}


@pytest.mark.parametrize("said, timing", [("add stretch every week", "every week"),
                                          ("add stretch every other Sunday", "every other Sunday"),
                                          ("add stretch monthly", "monthly")])
def test_unsupported_repeats_ask_and_write_nothing(turn, db, said, timing):
    result = _say(turn, said, intent=Intent("task_add", "stretch", timing))
    assert result.text.startswith("Nothing was changed.") and result.text.endswith("?")
    assert db.task_candidates("2026-11-25") == []


def test_a_sunday_task_is_only_on_sundays(db):
    task_id = db.add_task("Stretch", "daily", weekdays=[7])
    assert db.tasks_today() == []                       # Wednesday
    sunday = datetime(2026, 11, 29, 12, 0)
    assert [row[0] for row in db.tasks_today(sunday)] == [task_id]
    assert [t["id"] for t in db.tasks_for_day("2026-11-29", "2026-11-29")] == [task_id]
    assert db.skip_task_if_due(task_id, "2026-11-25") == "not_today"


def test_f13_every_sunday_at_nine_writes_nothing_and_asks(turn, db):
    for timing in ("every Sunday", "every Sunday at 9"):
        result = _say(turn, "add stretch every Sunday at 9", intent=Intent("task_add", "stretch", timing))
        assert result.text.startswith("Nothing was changed.") and "?" in result.text
    assert db.task_candidates("2026-11-25") == [] and _changes(db) == []


def test_edit_weekdays_by_voice_and_stop_then_undo(turn, db):
    task_id = db.add_task("Reading", "daily")
    edited = _say(turn, "make reading every Sunday instead",
                  [block("task_repeat_edit", {"task": "reading", "weekdays": [7]})])
    assert edited.text == "Reading now repeats every Sunday." and _task(db, task_id)["weekdays"] == "7"
    stopped = _say(turn, "stop repeating reading", [block("task_repeat_edit", {"task": "reading", "stop": True})])
    assert stopped.text == "Stopped repeating Reading. Its history is kept."
    assert _task(db, task_id)["archived_at"] is not None
    undone = _say(turn, "undo that")
    assert undone.text == "Undid stopping Reading repeating."
    assert _task(db, task_id)["archived_at"] is None and _task(db, task_id)["weekdays"] == "7"


def test_repeat_edit_on_a_one_time_task_refuses(turn, db):
    db.add_task("Call the bank", scheduled_for="2026-11-25")
    result = _say(turn, "make call the bank every Sunday instead")
    assert result.text == "Nothing was changed. Call the bank doesn't repeat."


def test_recurring_move_to_tomorrow_skips_today_and_names_the_next_day(turn, db):
    task_id = db.add_task("Stretch", "daily", weekdays=[3, 5])       # Wednesday and Friday
    result = _say(turn, "move stretch to tomorrow", [block("task_move", {"task": "stretch", "to": "tomorrow"})])
    assert result.text == "Skipped Stretch today. It's next on Friday."
    assert db.task_skipped_on(task_id, "2026-11-25")


def test_recurring_move_to_another_day_asks(turn, db):
    db.add_task("Stretch", "daily")
    result = _say(turn, "move stretch to friday")
    assert result.text.startswith("Nothing was changed. Stretch repeats")
    assert _changes(db)[-1]["kind"] == "task_add"


# ── Rename and what's on my list ──

def test_rename_by_voice(turn, db):
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    result = _say(turn, "rename call the bank to call the credit union",
                  [block("task_rename", {"task": "call the bank", "new_title": "call the credit union"})])
    assert result.text == "Renamed Call the bank to Call the credit union."
    assert _task(db, task_id)["text"] == "Call the credit union"


def _set_short_title(db, task_id, short):
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE tasks SET short_title = ? WHERE id = ?", (short, task_id))


def test_a_rename_clears_the_short_title_and_undo_restores_it(turn, db, client):
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    _set_short_title(db, task_id, "Bank call")
    result = _say(turn, "rename call the bank to call the credit union",
                  [block("task_rename", {"task": "call the bank", "new_title": "call the credit union"})])
    assert result.text == "Renamed Call the bank to Call the credit union."
    assert _task(db, task_id)["short_title"] is None
    change_id = _changes(db)[-1]["id"]
    assert client.post(f"/tasks/changes/{change_id}/undo").status_code == 200
    restored = _task(db, task_id)
    assert restored["text"] == "Call the bank" and restored["short_title"] == "Bank call"
    other = db.add_task("Email Jordan", scheduled_for="2026-11-25")
    _set_short_title(db, other, "Jordan email")
    assert client.patch(f"/tasks/{other}", json={"title": "Email Alex"}).status_code == 200
    assert _task(db, other)["short_title"] is None
    assert client.patch(f"/tasks/{other}", json={"due_date": "2026-11-30"}).status_code == 200
    _set_short_title(db, other, "Alex email")
    assert client.patch(f"/tasks/{other}", json={"due_date": "2026-12-01"}).status_code == 200
    assert _task(db, other)["short_title"] == "Alex email"


def test_a_rename_the_model_words_differently_is_refused(turn, db):
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    result = _say(turn, "rename call the bank to call the credit union",
                  [block("task_rename", {"task": "call the bank", "new_title": "email the bank"})])
    assert "Nothing was changed" in result.text and _task(db, task_id)["text"] == "Call the bank"


def test_relaxed_add_drops_to_my_list(turn, db):
    _say(turn, "put call the bank on my list", intent=Intent("task_add", "call the bank to my list"))
    assert [t["text"] for t in db.task_candidates("2026-11-25")] == ["Call the bank"]


@pytest.mark.parametrize("model_call", [block("task_add", {"task": "Call the bank"}),
                                        block("list_add", {"item": "call the bank"})])
def test_add_to_my_list_read_as_a_list_add_is_still_the_task_add(turn, db, model_call):
    # Nov 29 2026 run: the model filed it under list_add, then called task_add,
    # and the gate refused "That is not the change you asked for".
    result = _say(turn, "Add call the bank to my list", [model_call], Intent("list_add", "call the bank"))
    assert result.text == "Added the task: Call the bank."
    assert [t["text"] for t in db.task_candidates("2026-11-25")] == ["Call the bank"]


def test_a_named_list_stays_a_list_add(turn, db):
    _say(turn, "add eggs to my grocery list", [block("list_add", {"item": "eggs", "list_name": "grocery"})])
    assert db.task_candidates("2026-11-25") == []


def test_a_reading_list_add_never_becomes_a_task(turn, db):
    # Piece B: the words name the book queue, so the book is queued (here it
    # starts reading, the queue being empty) and no task is made.
    result = _say(turn, "add Book A to my reading list", intent=Intent("task_add", "Book A"))
    assert result.text.startswith("Added Book A.") and db.task_candidates("2026-11-25") == []


def test_whats_on_my_list_marks_repeats(db):
    db.add_task("Call the bank", scheduled_for="2026-11-25")
    db.add_task("Reading", "daily")
    db.add_task("Stretch", "daily", weekdays=[3])
    assert lists_tasks.tasks_today_tool() == "Still to do today: Call the bank, Reading (daily), Stretch (Wednesdays)."


@pytest.mark.parametrize("said", ["What's on my list", "what's on my list today?", "What is on my to do list"])
def test_whats_on_my_list_is_read_and_spoken_by_code(turn, db, said):
    # Nov 29 2026 run: by voice the model asked "which list". The contract
    # reads today's tasks, so code answers without a model round.
    db.add_task("Reading", "daily")
    result = _say(turn, said, [], intent=Intent("no_change"))
    # By voice the list is the short one (piece A3 of the pause contract).
    assert result.text == "One left today: Reading."
    assert turn.offered == [] and turn.intent_calls == []
    assert "One left today: Reading." in turn.audio
    # The code read is logged like a model tool call (Nov 29 2026 run: the
    # acceptance check "tool tasks_today was called" failed on a right answer).
    import sqlite3
    with sqlite3.connect(database.DB_PATH) as conn:
        names = [r[0] for r in conn.execute("SELECT tool_name FROM tool_call_log")]
    assert names == ["tasks_today"]


def test_a_named_list_is_not_todays_tasks():
    assert not task_intent.todays_list_read("what's on my grocery list")
    assert not task_intent.todays_list_read("what's on my list and add milk")


@pytest.mark.parametrize("said", ["Did I add eggs?", "did I add eggs to my list", "is eggs on my list",
                                  "Did I put eggs on the grocery list?", "what's on my list of groceries"])
def test_a_question_about_a_list_item_is_not_todays_tasks(turn, db, said):
    # "Did I add eggs?" asks about a list item. A scenario once answered it with
    # "which list do you mean"; the run that followed passed, and the code read
    # for "what's on my list" must never be what takes these: they stay with
    # the list tools.
    assert not task_intent.todays_list_read(said)


# ── Change log and undo ──

def test_every_task_write_logs_one_change_in_its_transaction(db):
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    db.complete_task(task_id, day="2026-11-25")
    kinds = [(c["kind"], c["undoable"], c["origin"]) for c in _changes(db)]
    assert kinds == [("task_add", 1, "chat"), ("task_complete", 1, "chat")]
    records = json.loads(_changes(db)[1]["records"])
    assert {r["table"] for r in records} == {"tasks", "task_completions"}


def test_undo_after_delete_restores(client, db):
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    change_id = client.delete(f"/tasks/{task_id}").json()["change_id"]
    assert _task(db, task_id)["archived_at"] is not None
    body = client.post(f"/tasks/changes/{change_id}/undo").json()
    assert body["said"] == "Undid removing Call the bank." and body["task"]["id"] == task_id
    assert _task(db, task_id)["archived_at"] is None
    again = client.post(f"/tasks/changes/{change_id}/undo")
    assert again.status_code == 409 and again.json()["code"] == "already_undone"


def test_undo_after_complete_removes_the_completion(turn, db):
    task_id = db.add_task("Reading", "daily")
    _say(turn, "I finished reading", [block("task_complete", {"task": "reading"})])
    assert db.task_completed_on(task_id, "2026-11-25")
    assert _say(turn, "undo that").text == "Undid marking Reading done."
    assert not db.task_completed_on(task_id, "2026-11-25")
    assert _changes(db)[-1]["origin"] == "voice"


def test_a_second_undo_reaches_the_next_change(turn, db):
    _say(turn, "add call the bank")
    _say(turn, "add water plants")
    assert _say(turn, "undo").text == "Undid adding Water plants."
    assert _say(turn, "undo").text == "Undid adding Call the bank."
    assert db.task_candidates("2026-11-25") == []
    assert _say(turn, "undo").text == "Nothing was changed. There's nothing to undo from the last 30 minutes."


@pytest.mark.parametrize("target", ["", "that"])
def test_cancel_that_read_as_undo_keeps_the_vague_cancel(turn, db, target):
    # Nov 29 2026 run: the model called "cancel that" task_undo and the reply
    # was "I didn't catch what to undo". Undo takes only its own phrases.
    db.add_task("Reading", "daily")
    db.add_task("Call the bank", scheduled_for="2026-11-25")
    before = _changes(db)
    result = _say(turn, "Can you cancel that actually", intent=Intent("task_undo", target))
    # Still a question and still no undo. Since looser wording 3.3 the question
    # names today's titles, so "the second one" has something to point at.
    assert result.text.startswith("Which task? Today you have ") and "Reading" in result.text
    assert _changes(db) == before


def test_undo_after_a_later_change_refuses(db, client):
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    added = _changes(db)[0]["id"]
    client.patch(f"/tasks/{task_id}", json={"title": "Call the credit union"})
    refused = client.post(f"/tasks/changes/{added}/undo")
    assert refused.status_code == 409 and refused.json()["code"] == "not_newest"
    # A write outside the log (the nightly review's status change) makes the row
    # differ from the change's after image, so undo writes nothing.
    db.set_task_status(task_id, "skipped")
    newest = _changes(db)[-1]["id"]
    conflict = client.post(f"/tasks/changes/{newest}/undo")
    assert conflict.status_code == 409 and conflict.json()["code"] == "changed_since"
    assert conflict.json()["detail"] == ("Nothing was changed. That can't be undone because "
                                         "Call the credit union changed since.")
    assert _task(db, task_id)["text"] == "Call the credit union"


def test_undo_after_a_list_add_takes_the_item_back_without_reaching_past_it(turn, db):
    # Was "... refuses ...": a list add is undoable since looser wording 3.4
    # (his decision, Nov 30 2026). It still never reaches the change before it.
    _say(turn, "add call the bank")
    _say(turn, "add eggs to my grocery list", [block("list_add", {"item": "eggs", "list_name": "grocery"})])
    result = _say(turn, "undo that")
    assert result.text == "Undid adding eggs to the grocery list."
    assert db.unchecked_items_matching(None, "eggs") == []
    assert [t["text"] for t in db.task_candidates("2026-11-25")] == ["Call the bank"]


def test_a_timer_is_logged_and_a_proposal_is_not(turn, db, monkeypatch):
    monkeypatch.setattr(brain.registry, "call",
                        lambda name, args: "Timer set." if name == "set_timer"
                        else pa.propose("Add a study block", lambda: "Added."))
    _say(turn, "set a timer for ten minutes", [block("set_timer", {"amount": 10, "unit": "minutes"})])
    assert [(c["kind"], c["undoable"], c["summary"]) for c in _changes(db)] == [("set_timer", 0, "setting a timer")]
    _say(turn, "put a study block on my calendar",
         [block("create_calendar_event", {"summary": "Study", "start_time": "monday at 3pm",
                                          "duration_minutes": 60})], Intent("no_change"))
    assert len(_changes(db)) == 1


def test_undo_after_thirty_minutes_is_410(client, db, clock):
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    change_id = client.delete(f"/tasks/{task_id}").json()["change_id"]
    clock["now"] = NOON_UTC + timedelta(minutes=31)
    expired = client.post(f"/tasks/changes/{change_id}/undo")
    assert expired.status_code == 410 and expired.json()["code"] == "expired"
    assert _task(db, task_id)["archived_at"] is not None


def test_a_summary_only_change_is_409_not_undoable(client, db):
    change_id = task_changes.log_summary("set_timer", "setting a timer")
    refused = client.post(f"/tasks/changes/{change_id}/undo")
    assert refused.status_code == 409 and refused.json()["code"] == "not_undoable"


def test_undo_of_an_add_after_a_reopen_and_a_complete_round_trip(client, db):
    task_id = db.add_task("Reading", "daily")
    done = client.post(f"/tasks/{task_id}/complete", json={"day": "2026-11-25"}).json()
    assert done["change_id"] and db.task_completed_on(task_id, "2026-11-25")
    client.post(f"/tasks/changes/{done['change_id']}/undo")
    assert not db.task_completed_on(task_id, "2026-11-25")


# ── The calendar's own undo ──

def test_a_calendar_change_is_logged_and_undo_hands_it_to_the_calendar(turn, db, monkeypatch):
    undone = []
    monkeypatch.setattr(calendar_tools, "add_miles_event", lambda *a, **kw: ("miles-cal", "event-1"))
    monkeypatch.setattr(calendar_tools, "_write_delete", lambda cal, event: undone.append(event))
    calendar_tools._recent_changes.clear()
    calendar_tools._insert_event("Study", datetime(2026, 11, 26, 15), datetime(2026, 11, 26, 16))
    [change] = _changes(db)
    assert (change["kind"], change["undoable"]) == ("calendar", 1)
    result = _say(turn, "undo that")
    assert result.text == "Removed Study." and undone == ["event-1"]
    assert _changes(db)[0]["undone_at"] is not None


def test_a_calendar_change_lost_to_a_restart_writes_nothing(turn, db, monkeypatch):
    monkeypatch.setattr(calendar_tools, "add_miles_event", lambda *a, **kw: ("miles-cal", "event-1"))
    calendar_tools._recent_changes.clear()
    calendar_tools._insert_event("Study", datetime(2026, 11, 26, 15), datetime(2026, 11, 26, 16))
    calendar_tools._recent_changes.clear()           # the service restarted
    result = _say(turn, "undo that")
    assert result.text.startswith("Nothing was changed. I no longer hold that calendar change")
    assert _changes(db)[0]["undone_at"] is None


# ── Calendar blocks on move ──

class FakeBlocks:
    """get_miles_event and move_miles_event for one block, with a chosen failure."""

    def __init__(self, day, fail=None, readback="moved"):
        self.start = datetime.combine(day, datetime.min.time()).replace(hour=15)
        self.fail, self.readback, self.moves = fail, readback, []
        self.reads = 0

    def get(self, event_id):
        self.reads += 1
        if self.reads > 1 and self.readback == "unreadable":
            raise socket.timeout("read timed out")
        return {"id": event_id, "title": "Block", "start": self.start,
                "end": self.start + timedelta(hours=1), "all_day": False}

    def move(self, event_id, start, end, summary=None, description=None):
        self.moves.append(start)
        if self.fail == "timeout":
            if self.readback == "moved":
                self.start = start
            raise socket.timeout("Google timed out")
        self.start = start


def _install(monkeypatch, fake):
    monkeypatch.setattr(calendar_tools, "get_miles_event", fake.get)
    monkeypatch.setattr(calendar_tools, "move_miles_event", fake.move)


def _with_block(db, day="2026-11-25"):
    task_id = db.add_task("Call the bank", scheduled_for=day)
    db.set_task_calendar_event(task_id, "block-1")
    return task_id


@pytest.mark.parametrize("readback, outcome, sentence", [
    ("moved", "moved", ""),
    ("not_moved", "not_moved", " Its calendar block is still on today; I couldn't move it."),
    ("unreadable", "unknown", " I couldn't confirm whether its calendar block moved; check your calendar."),
])
def test_a_google_timeout_is_read_back(turn, db, monkeypatch, readback, outcome, sentence):
    fake = FakeBlocks(WEDNESDAY, fail="timeout", readback=readback)
    _install(monkeypatch, fake)
    task_id = _with_block(db)
    result = _say(turn, "move call the bank to friday", [block("task_move", {"task": "call the bank", "to": "friday"})])
    assert result.text == "Moved Call the bank to Friday." + sentence
    task = _task(db, task_id)
    # The task stays moved and keeps its block id whatever the calendar did.
    assert task["scheduled_for"] == "2026-11-27" and task["calendar_event_id"] == "block-1"
    assert fake.moves == [datetime(2026, 11, 27, 15)]


def test_patch_move_reports_the_block_and_undo_moves_it_back(client, db, monkeypatch):
    fake = FakeBlocks(WEDNESDAY)
    _install(monkeypatch, fake)
    task_id = _with_block(db)
    body = client.patch(f"/tasks/{task_id}", json={"scheduled_for": "2026-11-27"}).json()
    assert body["calendar"] == "moved" and body["task"]["scheduled_for"] == "2026-11-27"
    undone = client.post(f"/tasks/changes/{body['change_id']}/undo").json()
    assert undone["calendar"] == "moved" and undone["task"]["scheduled_for"] == "2026-11-25"
    assert fake.moves == [datetime(2026, 11, 27, 15), datetime(2026, 11, 25, 15)]


def test_a_block_move_that_hangs_is_cut_off_and_read_back(db, monkeypatch):
    fake = FakeBlocks(WEDNESDAY)

    def slow(event_id, start, end, summary=None, description=None):
        time.sleep(0.5)
    monkeypatch.setattr(calendar_tools, "get_miles_event", fake.get)
    monkeypatch.setattr(calendar_tools, "move_miles_event", slow)
    started = time.monotonic()
    # The write is still running, so the readback cannot say the block stayed put.
    assert tasks_view.move_block("block-1", date(2026, 11, 27), timeout=0.05) == "unknown"
    assert time.monotonic() - started < 0.4


def test_a_later_move_is_queued_behind_the_outstanding_write_and_lands_last(db, monkeypatch):
    fake = FakeBlocks(WEDNESDAY)
    sent = []

    def slow(event_id, start, end, summary=None, description=None):
        sent.append(start)
        time.sleep(0.3)
        fake.start = start
    monkeypatch.setattr(calendar_tools, "get_miles_event", fake.get)
    monkeypatch.setattr(calendar_tools, "move_miles_event", slow)
    assert tasks_view.move_block("block-1", date(2026, 11, 27), timeout=0.05) == "unknown"
    # The undo arrives while the first write is outstanding: it is not sent over
    # it, and it is not dropped either. It is queued and sent after it.
    assert tasks_view.move_block("block-1", date(2026, 11, 25), timeout=0.05) == "unknown"
    assert sent == [datetime(2026, 11, 27, 15)]
    deadline = time.monotonic() + 3
    while tasks_view._INFLIGHT and time.monotonic() < deadline:
        time.sleep(0.02)
    assert sent == [datetime(2026, 11, 27, 15), datetime(2026, 11, 25, 15)]
    assert fake.start == datetime(2026, 11, 25, 15)
    # Each finished write takes its own entry with it (N5).
    assert tasks_view._INFLIGHT == {}


def test_a_write_that_finishes_after_the_readback_is_unknown_not_not_moved(db, monkeypatch):
    import threading
    fake = FakeBlocks(WEDNESDAY)
    read_back, release = threading.Event(), threading.Event()
    reads = {"n": 0}

    def get(event_id):
        reads["n"] += 1
        event = fake.get(event_id)
        if reads["n"] == 2:
            # The readback sees the old day, then the write finishes at once,
            # before the caller decides.
            release.set()
            read_back.wait(1)
        return event

    def move(event_id, start, end, summary=None, description=None):
        release.wait(1)
        fake.start = start
        read_back.set()
    monkeypatch.setattr(calendar_tools, "get_miles_event", get)
    monkeypatch.setattr(calendar_tools, "move_miles_event", move)
    assert tasks_view.move_block("block-1", date(2026, 11, 27), timeout=0.05) == "unknown"


def test_two_moves_at_once_send_one_write_at_a_time_in_order(db, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    fake = FakeBlocks(WEDNESDAY)
    running, overlaps, sent = [0], [], []
    gate = threading.Barrier(2)

    def get(event_id):
        event = fake.get(event_id)
        gate.wait(1)              # both callers have read the block before either registers
        return event

    def move(event_id, start, end, summary=None, description=None):
        running[0] += 1
        overlaps.append(running[0])
        sent.append(start)
        time.sleep(0.1)
        fake.start = start
        running[0] -= 1
    monkeypatch.setattr(calendar_tools, "get_miles_event", get)
    monkeypatch.setattr(calendar_tools, "move_miles_event", move)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(tasks_view.move_block, "block-1", date(2026, 11, 27), 2)
        second = pool.submit(tasks_view.move_block, "block-1", date(2026, 11, 26), 2)
        outcomes = {first.result(timeout=5), second.result(timeout=5)}
    assert outcomes == {"moved"} and len(sent) == 2 and max(overlaps) == 1


# ── REST routes ──

@pytest.mark.parametrize("body", [{}, {"color": "red"}, {"weekdays": []}, {"weekdays": [1, 1]}, {"weekdays": [[1]]}, {"weekdays": [{"a": 1}]}, {"weekdays": [True]},
                                  {"weekdays": "1"}, {"weekdays": [1.0]},
                                  {"weekdays": [8]}, {"repeat": False, "title": "x"}, {"repeat": True},
                                  {"scheduled_for": None}, {"scheduled_for": "2026-02-30"}, {"title": "  "}])
def test_patch_validates_the_whole_body_first(client, db, body):
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    response = client.patch(f"/tasks/{task_id}", json=body)
    assert response.status_code == 422
    # Before the lookup: an unknown id with a bad body is 422 too.
    assert client.patch("/tasks/999", json=body).status_code == 422
    assert len(_changes(db)) == 1


@pytest.mark.parametrize("weekdays", [[[1]], [{"a": 1}], [True], [1.0], "1", [0], [1, 1], []])
def test_create_refuses_malformed_weekdays_with_422(client, db, weekdays):
    response = client.post("/tasks", json={"title": "Stretch", "where": "repeat", "weekdays": weekdays})
    assert response.status_code == 422


def test_patch_409s_and_404(client, db):
    one = db.add_task("Call the bank", scheduled_for="2026-11-25")
    daily = db.add_task("Reading", "daily")
    assert client.patch("/tasks/999", json={"title": "x"}).status_code == 404
    assert client.patch(f"/tasks/{one}", json={"weekdays": [7]}).json()["code"] == "not_recurring"
    assert client.patch(f"/tasks/{one}", json={"repeat": False}).json()["code"] == "not_recurring"
    assert client.patch(f"/tasks/{daily}", json={"scheduled_for": "2026-11-27"}).json()["code"] == "not_one_time"
    assert client.patch(f"/tasks/{daily}", json={"due_date": None}).json()["code"] == "not_one_time"


def test_patch_weekdays_title_and_stop(client, db):
    daily = db.add_task("Reading", "daily")
    body = client.patch(f"/tasks/{daily}", json={"weekdays": [4, 1], "title": "Read"}).json()
    task = body["task"]
    assert (task["title"], task["weekdays"], task["repeat_label"], task["daily"]) == ("Read", [1, 4], "Mon, Thu", True)
    assert body["calendar"] is None and body["change_id"]
    stopped = client.patch(f"/tasks/{daily}", json={"repeat": False}).json()
    assert stopped["task"] is None and _task(db, daily)["archived_at"] is not None


def test_post_repeat_with_weekdays(client, db):
    created = client.post("/tasks", json={"title": "Stretch", "where": "repeat", "weekdays": [7]})
    assert created.status_code == 201
    task = created.json()["task"]
    assert (task["weekdays"], task["repeat_label"], task["daily"]) == ([7], "Sundays", True)
    assert client.post("/tasks", json={"title": "Stretch", "where": "repeat"}).status_code == 422
    assert client.post("/tasks", json={"title": "Stretch", "where": "today", "weekdays": [7]}).status_code == 422
    assert client.post("/tasks", json={"title": "Stretch", "where": "repeat", "weekdays": [7, 7]}).status_code == 422
    assert _changes(db)[-1]["origin"] == "app"


def test_delete_404_for_unknown_or_archived(client, db):
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    assert client.delete("/tasks/999").status_code == 404
    assert client.delete(f"/tasks/{task_id}").status_code == 200
    assert client.delete(f"/tasks/{task_id}").status_code == 404


def test_complete_accepts_an_assignment_and_ignores_it_on_an_ordinary_task(client, db):
    task_id = db.add_task("Reading", "daily")
    body = client.post(f"/tasks/{task_id}/complete", json={"day": "2026-11-25", "assignment": "simple:5"})
    assert body.status_code == 200 and body.json()["task"]["assignment"] is None
    assert client.post(f"/tasks/{task_id}/complete", json={"assignment": "x"}).status_code == 422
    assert client.post(f"/tasks/{task_id}/reopen", json={"day": "2026-11-25", "assignment": "x"}).status_code == 422


def test_an_idempotent_retry_returns_the_same_answer_without_acting_again(client, db, clock):
    task_id = db.add_task("Reading", "daily")
    headers = {"Idempotency-Key": "key-one"}
    first = client.post(f"/tasks/{task_id}/complete", json={"day": "2026-11-25"}, headers=headers)
    # After 4 a.m. the day guard would refuse a fresh request; the replay is not re-checked.
    clock["now"] = datetime(2026, 11, 26, 10, 0, tzinfo=timezone.utc)
    again = client.post(f"/tasks/{task_id}/complete", json={"day": "2026-11-25"}, headers=headers)
    assert again.status_code == 200 and again.json() == first.json()
    assert [c["kind"] for c in _changes(db)] == ["task_add", "task_complete"]
    fresh = client.post(f"/tasks/{task_id}/complete", json={"day": "2026-11-25"})
    assert fresh.json()["code"] == "day_changed"


def test_overlapping_retries_with_one_key_create_one_task(client, db, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    first_inside = threading.Event()
    real = tasks_view.create

    def slow_create(*args, **kwargs):
        first_inside.set()
        time.sleep(0.3)           # the second request arrives while the first still writes
        return real(*args, **kwargs)
    monkeypatch.setattr(tasks_view, "create", slow_create)
    headers = {"Idempotency-Key": "key-overlap"}
    body = {"title": "Call the bank", "where": "today"}

    def post(delay):
        time.sleep(delay)
        return client.post("/tasks", json=body, headers=headers)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(post, 0), pool.submit(post, 0.1)]
        responses = [f.result(timeout=10) for f in futures]
    assert [r.status_code for r in responses] == [201, 201]
    assert responses[0].json() == responses[1].json()
    assert [c["kind"] for c in _changes(db)].count("task_add") == 1


def test_a_reused_key_with_another_body_is_422(client, db):
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    headers = {"Idempotency-Key": "key-two"}
    client.patch(f"/tasks/{task_id}", json={"title": "Call the credit union"}, headers=headers)
    reused = client.patch(f"/tasks/{task_id}", json={"title": "Call mom"}, headers=headers)
    assert reused.status_code == 422 and reused.json()["code"] == "key_reused"
    other_route = client.delete(f"/tasks/{task_id}", headers=headers)
    assert other_route.status_code == 422 and _task(db, task_id)["text"] == "Call the credit union"


def test_a_failed_request_stores_no_key(client, db):
    headers = {"Idempotency-Key": "key-three"}
    assert client.delete("/tasks/999", headers=headers).status_code == 404
    task_id = db.add_task("Call the bank", scheduled_for="2026-11-25")
    assert client.patch(f"/tasks/{task_id}", json={"title": "Call mom"}, headers=headers).status_code == 200


# ── Daily cleanup ──

def test_the_daily_tick_deletes_old_changes_and_keys(db, clock, tmp_path, monkeypatch):
    monkeypatch.setattr(sessions, "_receipts_marker", lambda: str(tmp_path / "marker"))
    old = NOON_UTC - timedelta(days=8)
    clock["now"] = old
    task_changes.log_summary("set_timer", "setting a timer")
    db.store_request("old-key", "POST /tasks", "hash", 201, "{}")
    clock["now"] = NOON_UTC - timedelta(hours=2)
    kept = task_changes.log_summary("set_timer", "setting a timer")
    db.store_request("new-key", "POST /tasks", "hash", 201, "{}")
    clock["now"] = NOON_UTC
    sessions.expire_chat_receipts_daily(datetime(2026, 11, 25, 12, 0))
    assert [c["id"] for c in _changes(db)] == [kept]
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        assert [r[0] for r in conn.execute("SELECT key FROM request_keys")] == ["new-key"]


def _list_add(item):
    return lists_tasks.list_add_tool(item, "grocery")


def test_a_lost_process_after_a_local_write_leaves_its_record_so_undo_stops_there(db):
    db.add_task("Sample task")
    with pytest.raises(SystemExit):
        with task_changes.tool_call(("list_add", {"item": "milk", "list_name": "grocery"})):
            _list_add("milk")
            raise SystemExit      # the write committed, then the process stopped before the executor's step
    # The record committed with the write, so undo stops at the list add. Since
    # looser wording 3.4 it takes that add back; it never reaches the task before it.
    undone = task_changes.undo()
    assert undone["kind"] == "list_add" and "milk" in undone["summary"]
    assert db.unchecked_items_matching(None, "milk") == []
    assert db.get_task(1)["archived_at"] is None


def test_a_lost_process_before_the_write_reports_no_write(db):
    db.add_task("Sample task")
    with pytest.raises(SystemExit):
        with task_changes.tool_call(("list_add", {"item": "milk", "list_name": "grocery"})):
            raise SystemExit      # the record was saved, then the process stopped before the write ran
    # The grocery add never happened, so it is neither the last change nor a stop.
    undone = task_changes.undo()
    assert undone["kind"] == "task_add" and db.get_task(1) is None


def test_a_write_does_not_run_when_its_record_cannot_be_saved(db, monkeypatch):
    from tools import ToolNotice

    def broken(kind, summary):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(task_changes, "_insert_summary", broken)
    ran = []
    with pytest.raises(ToolNotice):
        with task_changes.tool_call(("list_add", {"item": "milk", "list_name": "grocery"})):
            ran.append(_list_add("milk"))
    assert ran == [] and db.list_items(db.get_or_create_list("grocery")) == []


def _from_another_request(work):
    """Run work on its own thread, as another request would, outside this call."""
    import threading
    worker = threading.Thread(target=work)
    worker.start()
    worker.join()


def test_a_task_committed_between_the_record_and_the_write_stays_behind_the_write(db):
    db.add_task("Sample task")
    with task_changes.tool_call(("list_add", {"item": "milk", "list_name": "grocery"})) as call:
        _from_another_request(lambda: db.add_task("Call Jordan"))   # commits while this tool runs
        _list_add("milk")
    task_changes.log_tool_write("list_add", {"item": "milk", "list_name": "grocery"}, call)
    # The list add is the newest change, behind nothing the other request wrote.
    # Since looser wording 3.4 undo takes it back, where it used to refuse.
    undone = task_changes.undo()
    assert undone["kind"] == "list_add" and "milk" in undone["summary"]
    assert [t["text"] for t in db.task_candidates("2026-11-25")] == ["Sample task", "Call Jordan"]
    with task_changes.tool_call(("set_timer", {"minutes": 5})) as call:
        _from_another_request(lambda: db.add_task("Email Alex"))
    task_changes.log_tool_write("set_timer", {"minutes": 5}, call)
    with pytest.raises(task_changes.UndoRefused) as refused:
        task_changes.undo()
    assert "timer" in refused.value.said


def test_an_outside_write_that_fails_is_marked_failed_and_undo_ignores_it(db):
    db.add_task("Sample task")
    with pytest.raises(RuntimeError):
        with task_changes.tool_call(("set_timer", {"minutes": 5})):
            raise RuntimeError("timer service down")
    assert [c["status"] for c in _changes(db)] == ["done", "failed"]
    undone = task_changes.undo()
    assert undone["kind"] == "task_add"


def test_a_tool_notice_drops_the_operation_record_and_a_normal_write_keeps_one(db):
    from tools import ToolNotice
    before = len(_changes(db))
    with pytest.raises(ToolNotice):
        with task_changes.tool_call(("list_add", {"item": "milk"})):
            raise ToolNotice("nothing changed")
    assert len(_changes(db)) == before
    with task_changes.tool_call(("list_add", {"item": "milk"})) as call:
        pass
    assert task_changes.log_tool_write("list_add", {"item": "milk"}, call) is not None
    assert len(_changes(db)) == before + 1 and _changes(db)[-1]["undoable"] == 0


def test_confirming_two_calendar_steps_together_leaves_the_calendar_change_on_top(db, monkeypatch):
    import threading
    deleted = []
    ids = iter(["event-1", "event-2"])
    monkeypatch.setattr(calendar_tools, "add_miles_event", lambda *a, **kw: ("miles-cal", next(ids)))
    monkeypatch.setattr(calendar_tools, "_write_delete", lambda cal, event: deleted.append(event))
    monkeypatch.setattr(pa, "_conversations", {})
    calendar_tools._recent_changes.clear()
    scope = ("pi", "voice", None, None)
    with pa.committed_turn(scope, "hokage", "yes", threading.Event()):
        for title in ("Study", "Gym"):
            pa._run_logged(f"Add {title}", lambda title=title: calendar_tools._insert_event(
                title, datetime(2026, 11, 26, 15), datetime(2026, 11, 26, 16)))
    assert [c["kind"] for c in _changes(db)] == ["calendar"]
    assert tasks_view.undo()["said"]
    assert sorted(deleted) == ["event-1", "event-2"]


def test_calendar_changes_on_two_turns_are_two_changes(db, monkeypatch):
    import threading
    deleted = []
    ids = iter(["event-1", "event-2"])
    monkeypatch.setattr(calendar_tools, "add_miles_event", lambda *a, **kw: ("miles-cal", next(ids)))
    monkeypatch.setattr(calendar_tools, "_write_delete", lambda cal, event: deleted.append(event))
    monkeypatch.setattr(pa, "_conversations", {})
    calendar_tools._recent_changes.clear()
    scope = ("pi", "voice", None, None)
    for title in ("Study", "Gym"):
        with pa.committed_turn(scope, "hokage", f"add {title}", threading.Event()):
            calendar_tools._insert_event(title, datetime(2026, 11, 26, 15), datetime(2026, 11, 26, 16))
    assert [c["kind"] for c in _changes(db)] == ["calendar", "calendar"]
    assert tasks_view.undo()["said"] == "Removed Gym." and deleted == ["event-2"]
