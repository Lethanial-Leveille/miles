"""Amendment 2 of docs/work/pause-schedules-coach-contract.md: a weekly item
(a weekdays schedule, the 052 weekdays, a track slot) not done on its day stays
on the list for the next three task days, labelled "From <day>"."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import database
import pauses
import schedules
import server
import tracks
from test_pauses import rows  # noqa: F401  (a helper)

# Sunday Nov 22 2026 is the due day; Mon 23, Tue 24, Wed 25, Thu 26 follow.
SUNDAY = "2026-11-22"


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    state = {"now": datetime(2026, 11, 22, 17, 0, tzinfo=timezone.utc)}
    monkeypatch.setattr(database, "_utc_now", lambda: state["now"])
    return state


def day(clock, iso):
    clock["now"] = datetime.fromisoformat(iso + "T17:00:00").replace(tzinfo=timezone.utc)


@pytest.fixture
def client(db):
    server.app.dependency_overrides[server.get_current_user] = lambda: "fake-actor"
    yield TestClient(server.app)
    server.app.dependency_overrides.clear()


def stretch(db, days=(7,), text="Stretch L"):
    task = db.add_task(text, "daily", weekdays=list(days))
    # The task was made before the due day, so Sunday counts for it.
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE tasks SET created_at = '2026-11-01T10:00:00' WHERE id = ?", (task,))
    return task


def on_list(iso):
    return [r[1] for r in database.tasks_today(datetime.fromisoformat(iso + "T12:00:00"))]


def complete(task_id, today, expected=None):
    return database.apply_task_completion(task_id, complete=True, now=database.task_clock(), today=today,
                                          expected_day=expected)[0]


def test_a_missed_sunday_shows_monday_to_wednesday_and_not_thursday(db):
    stretch(db)
    assert on_list("2026-11-22") == ["Stretch L"]
    assert on_list("2026-11-23") == ["Stretch L"]
    assert on_list("2026-11-24") == ["Stretch L"]
    assert on_list("2026-11-25") == ["Stretch L"]
    assert on_list("2026-11-26") == []


def test_the_label_names_the_missed_day_in_the_overview_voice_and_text(db, client, clock):
    task = stretch(db)
    day(clock, "2026-11-24")
    shown = client.get("/tasks/overview").json()["days"][0]["tasks"]
    assert [(t["id"], t["carried_from"]) for t in shown] == [(task, SUNDAY)]
    day(clock, "2026-11-22")
    assert client.get("/tasks/overview").json()["days"][0]["tasks"][0]["carried_from"] is None
    import lists_tasks
    day(clock, "2026-11-24")
    assert lists_tasks.tasks_today_tool() == "Still to do today: Stretch L (Sundays, from Sunday)."
    assert lists_tasks.tasks_today_tool(voice=True) == "One left today: Stretch L, from Sunday."


def test_done_tuesday_clears_it_counts_for_sunday_and_moves_the_track_once(db, clock):
    with tracks.creating() as (conn, change):
        track_id = tracks.insert_track(conn, change, kind="series", name="Show B", title="Show B",
                                       item=1, item_label="episode", weekdays=[7])
    [task] = [r for r in rows(db, "SELECT * FROM tasks WHERE track_id = ?", track_id)]
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE tasks SET created_at = '2026-11-01T10:00:00'")
    day(clock, "2026-11-24")
    assert on_list("2026-11-24") == ["Show B episode 1"]
    assert complete(task["id"], "2026-11-24") == "ok"
    completions = rows(db, "SELECT * FROM task_completions")
    assert [(c["task_id"], c["date"]) for c in completions] == [(task["id"], SUNDAY)]
    assert rows(db, "SELECT item FROM tracks")[0]["item"] == 2          # moved on once
    assert on_list("2026-11-24") == []                                   # it left the list
    # A second does nothing: done today already (since the review, Nov 30
    # 2026, it stays on Tuesday's list as done, so a repeat is a no-op "ok").
    assert complete(task["id"], "2026-11-24") == "ok"
    assert len(rows(db, "SELECT * FROM task_completions")) == 1
    assert rows(db, "SELECT item FROM tracks")[0]["item"] == 2
    assert [r["day"] for r in rows(db, "SELECT day FROM track_log")] == [SUNDAY]


def test_a_late_completion_can_be_reopened_and_undone(db, clock):
    import task_changes
    task = stretch(db)
    day(clock, "2026-11-24")
    assert complete(task, "2026-11-24") == "ok"
    assert database.apply_task_completion(task, complete=False, now=database.task_clock(), today="2026-11-24",
                                          expected_day=None)[0] == "ok"
    assert rows(db, "SELECT * FROM task_completions") == [] and on_list("2026-11-24") == ["Stretch L"]
    assert complete(task, "2026-11-24") == "ok"
    task_changes.undo()                                                   # the newest change
    assert rows(db, "SELECT * FROM task_completions") == []


def test_a_skipped_sunday_gets_no_grace(db, clock):
    task = stretch(db)
    assert database.skip_task_if_due(task, SUNDAY) == "ok"
    assert on_list("2026-11-23") == [] and on_list("2026-11-24") == []


def test_skipping_a_carried_item_skips_its_missed_day_and_it_stays_gone(db, clock):
    task = stretch(db)
    day(clock, "2026-11-23")
    assert database.skip_task_if_due(task, "2026-11-23") == "ok"
    assert [r["date"] for r in rows(db, "SELECT date FROM task_skips")] == [SUNDAY]
    assert on_list("2026-11-23") == [] and on_list("2026-11-24") == []


def test_the_next_due_day_inside_the_grace_replaces_the_carried_one(db):
    stretch(db, days=(7, 2))                       # Sunday and Tuesday
    assert on_list("2026-11-23") == ["Stretch L"]                         # carried from Sunday
    assert on_list("2026-11-24") == ["Stretch L"]                         # Tuesday itself, never twice
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        task = dict(conn.execute("SELECT * FROM tasks").fetchone())
        assert schedules.presence(conn, task, "2026-11-24").carried_from is None
        assert schedules.presence(conn, task, "2026-11-25").carried_from == "2026-11-24"
        assert schedules.presence(conn, task, "2026-11-23").carried_from == SUNDAY


def test_a_done_tuesday_ends_the_old_sundays_grace(db, clock):
    task = stretch(db, days=(7, 2))
    day(clock, "2026-11-24")
    assert complete(task, "2026-11-24") == "ok"                           # Tuesday itself
    assert on_list("2026-11-25") == []                                    # Sunday's is superseded, Tuesday's done


def test_a_paused_day_gets_no_grace(db):
    task = stretch(db)
    pauses.start("task", task, resume_day="2026-11-23", start_day="2026-11-22")
    # Sunday was paused: Monday is back, but there is nothing to carry.
    assert on_list("2026-11-22") == [] and on_list("2026-11-23") == []


def test_days_missed_while_paused_get_no_grace(db):
    task = stretch(db)
    pauses.start("task", task, resume_day="2026-11-24", start_day="2026-11-22")
    assert on_list("2026-11-24") == []                                    # Sunday was a paused day


def test_a_pause_covering_today_hides_a_carried_item(db, clock):
    task = stretch(db)
    day(clock, "2026-11-23")
    pauses.start("task", task, resume_day="2026-11-27")
    assert on_list("2026-11-23") == []


def test_complete_after_the_grace_is_task_not_due(db, clock):
    task = stretch(db)
    day(clock, "2026-11-26")
    assert complete(task, "2026-11-26") == "not_today"
    with pytest.raises(database.TaskNotDue):
        database.complete_task(task, day="2026-11-26")


def test_the_grace_setting_changed_to_one(db):
    stretch(db)
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        schedules.set_grace_days(conn, 1)
    assert on_list("2026-11-23") == ["Stretch L"] and on_list("2026-11-24") == []
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        schedules.set_grace_days(conn, 0)
    assert on_list("2026-11-23") == []
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        with pytest.raises(schedules.ScheduleError):
            schedules.set_grace_days(conn, 99)


def test_a_daily_every_n_days_and_per_week_item_get_no_grace(db):
    daily = db.add_task("Daily", "daily")
    every = db.add_task("Rope D", "daily", schedule={"kind": "every_n_days", "n": 7, "anchor": SUNDAY})
    weekly = db.add_task("Run B", "daily", schedule={"kind": "per_week", "n": 1, "days": [7]})
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE tasks SET created_at = '2026-11-01T10:00:00'")
    assert on_list("2026-11-23") == ["Daily"]                             # only the daily item
    assert daily and every and weekly


def test_an_item_made_after_its_due_day_has_nothing_to_carry(db, clock):
    day(clock, "2026-11-24")
    db.add_task("Stretch L", "daily", weekdays=[7])                       # made Tuesday, due Sundays
    assert on_list("2026-11-24") == [] and on_list("2026-11-25") == []


def test_a_future_day_never_carries(db):
    task = stretch(db)
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        assert not schedules.presence(conn, db.get_task(task), "2026-11-24", "2026-11-22").shown


def _counts(for_day):
    counts = database.tasks_for_day(for_day, today=for_day)
    return sum(1 for t in counts if t["status"] == "done"), len(counts)


def test_done_late_counts_on_the_day_it_was_done_and_never_rewrites_the_missed_day(db, clock):
    # Review, Nov 30 2026, Amendment 2: "done late, it counts for the day it
    # was done on the list, and the missed day's count is not rewritten."
    task = stretch(db)
    assert _counts(SUNDAY) == (0, 1)
    day(clock, "2026-11-24")
    assert _counts("2026-11-24") == (0, 1)
    assert complete(task, "2026-11-24") == "ok"
    assert _counts(SUNDAY) == (0, 1), "Sunday's history is not rewritten"
    assert _counts("2026-11-24") == (1, 1), "it counts on Tuesday, the day it was done"
    assert on_list("2026-11-24") == []
    [row] = rows(db, "SELECT * FROM task_completions")
    assert (row["date"], row["completed_on"]) == (SUNDAY, "2026-11-24")


def test_reopening_the_next_day_never_deletes_an_on_time_completion(db, clock):
    # Review, Nov 30 2026: done on Sunday itself, then "reopen" on Monday.
    task = stretch(db)
    assert complete(task, SUNDAY) == "ok"
    day(clock, "2026-11-23")
    result = database.apply_task_completion(task, complete=False, now=database.task_clock(),
                                            today="2026-11-23", expected_day=None)[0]
    assert result == "not_done"
    assert [r["date"] for r in rows(db, "SELECT date FROM task_completions")] == [SUNDAY]
    assert _counts(SUNDAY) == (1, 1)


def test_the_rest_route_completes_a_carried_item_for_the_missed_day(db, client, clock):
    task = stretch(db)
    day(clock, "2026-11-24")
    done = client.post(f"/tasks/{task}/complete", json={"day": "2026-11-24"})
    assert done.status_code == 200 and done.json()["task"]["carried_from"] == SUNDAY
    assert done.json()["task"]["status"] == "done"
    assert [r["date"] for r in rows(db, "SELECT date FROM task_completions")] == [SUNDAY]
    reopened = client.post(f"/tasks/{task}/reopen", json={"day": "2026-11-24"})
    assert reopened.status_code == 200 and reopened.json()["task"]["status"] == "pending"
    assert client.post(f"/tasks/{task}/reopen", json={"day": "2026-11-24"}).json()["code"] == "not_done"
