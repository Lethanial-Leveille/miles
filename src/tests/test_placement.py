"""Optional calendar placement (piece B of docs/work/pause-schedules-coach-contract.md,
migration 055). Offline: a fake Google calendar, made up items (Run B, Hard C, Rope D,
Course E, Lift L1) and fake calendar ids only."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import calendar_tools
import database
import pauses
import placement
import server
import tasks_view
from fake_calendar import MILES, PRIMARY, http_error
from fake_google import install

# Wednesday Nov 25 2026, 07:00 in New York (12:00 UTC). The task day is the 25th.
SEVEN_UTC = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc)
TODAY = "2026-11-25"


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    state = {"now": SEVEN_UTC}
    monkeypatch.setattr(database, "_utc_now", lambda: state["now"])
    monkeypatch.setattr(placement.config, "PLACEMENT_BEDTIME", "00:00")
    monkeypatch.setattr(placement.config, "PLACEMENT_WAKE", "09:00")
    return state


@pytest.fixture
def cal(monkeypatch, db):
    return install(monkeypatch)


def at(clock, hour, minute=0, day=25):
    clock["now"] = datetime(2026, 11, day, hour, minute, tzinfo=database.TASK_ZONE).astimezone(timezone.utc)


def ny(hour, minute=0, day=25):
    return datetime(2026, 11, day, hour, minute, tzinfo=database.TASK_ZONE)


def rows(sql, *args):
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


def write(sql, *args):
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        return conn.execute(sql, args).lastrowid


def item(db, title, category="workout", duration=45, window=None, intensity=None, placed=True):
    """A daily task set up for placement directly in the database, so no
    request runs before the test asks for one."""
    task = db.add_task(title, "daily", category=category, intensity=intensity)
    write("UPDATE tasks SET placed = ?, duration_min = ?, window_start = ?, window_end = ? WHERE id = ?",
          int(placed), duration, window[0] if window else None, window[1] if window else None, task)
    return task


def blocks(day=TODAY):
    return rows("SELECT item_kind, item_id, event_id, starts_at, ends_at, state, outcome FROM placements "
                "WHERE day = ? ORDER BY id", day)


def active(day=TODAY):
    return [r for r in blocks(day) if r["state"] == "active"]


def start_of(row):
    return datetime.fromisoformat(row["starts_at"])


def miles_events(cal):
    return cal.events[MILES]


def run(day=TODAY):
    return placement.reconcile(day)


def change_rows():
    return rows("SELECT id FROM task_changes")


# ── The schema ──

def test_055_adds_the_columns_and_tables_and_keeps_every_row(tmp_path, monkeypatch):
    path = str(tmp_path / "at54.db")
    monkeypatch.setattr(database, "DB_PATH", path)
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= 54])
        database.init_db()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO tasks (id, text, recurrence, created_at) VALUES (1, 'Run B', 'daily', 't')")
        before = conn.execute("SELECT * FROM tasks").fetchall()
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    # Up to 055 only: 056 (piece C) adds its own tables after these.
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= 55])
        database.init_db()
        database.init_db()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (55,)
        after = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert after - tables == {"placements", "placement_misses"}
        task = conn.execute("SELECT * FROM tasks").fetchall()
        assert [r[:len(before[0])] for r in task] == before
        assert task[0][len(before[0]):] == (0, None, None, None)   # placed, window_start, window_end, duration_min
        assert {"placed", "window_start", "window_end", "duration_min"} <= {
            r[1] for r in conn.execute("PRAGMA table_info(tracks)")}
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_one_active_placement_per_item_and_day(db):
    insert = ("INSERT INTO placements (item_kind, item_id, day, event_id, starts_at, ends_at, state, created_at, "
              "updated_at) VALUES ('task', 1, ?, 'e', 's', 'e', ?, 't', 't')")
    write(insert, TODAY, "active")
    write(insert, TODAY, "removed")
    write(insert, TODAY, "removed")
    with pytest.raises(sqlite3.IntegrityError):
        write(insert, TODAY, "active")
    with pytest.raises(sqlite3.IntegrityError):
        write(insert.replace("'task'", "'list'"), "2026-11-26", "active")


# ── Reconciling ──

def test_a_placed_item_gets_the_earliest_slot_after_his_wake_time(db, cal):
    task = item(db, "Run B", window=("07:00", "21:00"))
    assert run() == [("create", "task", task, "created")]
    [row] = active()
    assert start_of(row) == ny(9) and datetime.fromisoformat(row["ends_at"]) == ny(9, 45)
    [event] = miles_events(cal).values()
    assert event["summary"] == "Run B"
    assert event["extendedProperties"]["private"] == {"milesPlacement": f"task:{task}:{TODAY}"}
    assert [w[1] for w in cal.writes] == [MILES]


def test_reconcile_is_idempotent_a_second_run_writes_nothing(db, cal):
    item(db, "Run B")
    run()
    writes, before, changes = list(cal.writes), blocks(), change_rows()
    assert run() == [] and run() == []
    assert cal.writes == writes and blocks() == before and change_rows() == changes


def test_placement_runs_never_write_the_change_log(db, cal):
    task = item(db, "Run B")
    logged = change_rows()
    run()
    db.complete_task(task, day=TODAY)
    logged = change_rows()
    run()
    assert change_rows() == logged


def test_busy_events_his_sleep_and_evallo_sessions_are_avoided_and_only_read(db, cal):
    cal.add(PRIMARY, "class-1", "Class", ny(9), ny(10))
    cal.add(PRIMARY, "evallo-1", "Tutoring", ny(10), ny(11), extendedProperties={"private": {
        "evalloEvent": "true", "evalloSessionId": "b" * 24, "orgId": "fake-org"}})
    item(db, "Run B")
    run()
    assert start_of(active()[0]) == ny(11)
    assert all(calendar_id == MILES for _verb, calendar_id, _id in cal.writes)
    assert "class-1" in cal.events[PRIMARY] and "evallo-1" in cal.events[PRIMARY]


def test_a_changed_calendar_moves_the_block_never_re_creates_it(db, cal):
    task = item(db, "Run B")
    run()
    [first] = active()
    cal.add(PRIMARY, "meeting", "Meeting", ny(9), ny(10))
    cal.writes.clear()
    assert run() == [("move", "task", task, "moved")]
    [moved] = active()
    assert moved["event_id"] == first["event_id"] and start_of(moved) == ny(10)
    assert cal.written(("insert", "delete")) == [] and cal.writes == [("patch", MILES, first["event_id"])]
    assert len(blocks()) == 1


def test_an_earlier_slot_that_opens_moves_the_block_earlier(db, cal):
    cal.add(PRIMARY, "meeting", "Meeting", ny(9), ny(10))
    item(db, "Run B")
    run()
    assert start_of(active()[0]) == ny(10)
    cal.remove(PRIMARY, "meeting")
    run()
    assert start_of(active()[0]) == ny(9)


def test_a_block_does_not_creep_later_as_the_morning_passes(db, cal, clock):
    at(clock, 10, 2)
    item(db, "Run B")
    run()
    assert start_of(active()[0]) == ny(10, 20)
    cal.writes.clear()
    at(clock, 10, 4)                     # now plus 15 minutes has moved, the block need not
    assert run() == [] and cal.writes == []


@pytest.mark.parametrize("how", ["done", "pause", "archive", "unschedule", "skip"])
def test_the_block_is_removed_when_the_item_no_longer_qualifies(db, cal, how):
    task = item(db, "Run B")
    run()
    [row] = active()
    if how == "done":
        db.complete_task(task, day=TODAY)
        run()
    elif how == "pause":
        pauses.start("task", task, resume_day="2026-11-28")     # the pause seam runs it
    elif how == "archive":
        db.archive_task(task)
        run()
    elif how == "unschedule":
        placement.clear_item("task", task)                     # its own request runs it
    else:
        db.skip_task_day(task, TODAY)
        run()
    assert active() == [] and blocks()[0]["state"] == "removed"
    assert row["event_id"] not in miles_events(cal)


def test_a_one_time_task_sent_to_the_backlog_loses_its_block(db, cal):
    task = db.add_task("Course E", scheduled_for=TODAY)
    write("UPDATE tasks SET placed = 1, duration_min = 30, window_start = '13:00', window_end = '15:00' WHERE id = ?",
          task)
    run()
    [row] = active()
    assert start_of(row) == ny(13)
    tasks_view.to_backlog(task, lambda *a: None)
    run()
    assert active() == [] and row["event_id"] not in miles_events(cal)


def test_nothing_is_placed_in_the_past_or_in_the_next_fifteen_minutes(db, cal, clock):
    at(clock, 14, 0)
    item(db, "Run B")
    run()
    assert start_of(active()[0]) == ny(14, 15)


def test_a_block_that_has_started_is_his_record_and_is_left_alone(db, cal, clock):
    task = item(db, "Run B")
    run()
    at(clock, 9, 30)
    db.complete_task(task, day=TODAY)
    cal.writes.clear()
    assert run() == [] and cal.writes == [] and len(active()) == 1


def test_other_kinds_have_no_default_window_and_are_not_placed(db, cal):
    item(db, "Course E", category="reading")
    item(db, "Rope D", category=None)
    assert run() == [] and blocks() == [] and cal.writes == []


def test_a_window_he_gave_is_used(db, cal):
    item(db, "Course E", category="reading", duration=30, window=("18:00", "20:00"))
    run()
    assert start_of(active()[0]) == ny(18)


def test_two_workout_blocks_are_sixty_minutes_apart(db, cal):
    item(db, "Run B")
    item(db, "Rope D", category="cardio", duration=30)
    run()
    first, second = active()
    assert start_of(first) == ny(9) and start_of(second) == ny(10, 45)


def test_a_non_workout_item_may_sit_right_next_to_a_workout(db, cal):
    item(db, "Run B")
    item(db, "Course E", category="reading", duration=30, window=("09:00", "12:00"))
    run()
    first, second = active()
    assert start_of(second) == ny(9, 45)


def test_a_hard_item_never_ends_less_than_three_hours_before_bed(db, cal):
    cal.add(PRIMARY, "day", "Busy day", ny(9), ny(20, 30))
    hard = item(db, "Hard C", window=("07:00", "23:00"), intensity="hard")
    easy = item(db, "Run B", category="other", window=("07:00", "23:00"))
    run()
    assert [(r["item_id"], start_of(r)) for r in active()] == [(easy, ny(20, 30))]
    assert placement.task_state(db.get_task(hard), TODAY) == (False, "Couldn't find a time today.")


def test_no_slot_is_a_note_not_a_refusal_and_it_clears_when_a_slot_opens(db, cal, client):
    cal.add(PRIMARY, "day", "Busy day", ny(7), ny(21))
    task = item(db, "Run B")
    run()
    shown = client.get("/tasks/overview").json()["days"][0]["tasks"]
    [mine] = [t for t in shown if t["id"] == task]
    assert mine["placement_note"] == "Couldn't find a time today." and mine["has_block"] is False
    cal.remove(PRIMARY, "day")
    run()
    [mine] = [t for t in client.get("/tasks/overview").json()["days"][0]["tasks"] if t["id"] == task]
    assert mine["placement_note"] is None and mine["has_block"] is True
    assert rows("SELECT * FROM placement_misses") == []


def test_after_places_an_item_right_after_the_routine_on_his_calendar(db, cal):
    cal.add(PRIMARY, "lift", "Lift L1", ny(11), ny(12))
    run_b = item(db, "Run B", category="cardio", duration=30)
    write("INSERT INTO week_plan (weekday, position, item_kind, routine_id, routine_title, body) "
          "VALUES (3, 1, 'hevy_routine', 'fake-routine', 'Lift L1', 'upper')")
    write("INSERT INTO week_plan (weekday, position, item_kind, item_id, after_position) VALUES (3, 2, 'task', ?, 1)",
          run_b)
    run()
    assert start_of(active()[0]) == ny(12)


def test_after_a_placed_item_and_placed_normally_when_the_earlier_one_is_missing(db, cal):
    run_b = item(db, "Run B")
    course = item(db, "Course E", category="reading", duration=30, window=("08:00", "20:00"))
    write("INSERT INTO week_plan (weekday, position, item_kind, item_id) VALUES (3, 1, 'task', ?)", run_b)
    write("INSERT INTO week_plan (weekday, position, item_kind, item_id, after_position) VALUES (3, 2, 'task', ?, 1)",
          course)
    cal.add(PRIMARY, "x", "Class", ny(9), ny(10))
    run()
    assert [start_of(r) for r in active()] == [ny(10), ny(10, 45)]
    # With no routine event that day the item after it is placed normally.
    write("UPDATE week_plan SET item_kind = 'hevy_routine', item_id = NULL, routine_title = 'Lift L1' "
          "WHERE position = 1")
    write("UPDATE tasks SET placed = 0 WHERE id = ?", run_b)
    run()
    assert [(r["item_id"], start_of(r)) for r in active()] == [(course, ny(10))]


def test_today_and_two_days_ahead_and_a_paused_day_has_no_block(db, cal):
    task = item(db, "Run B")
    pauses.start("task", task, start_day="2026-11-26", resume_day="2026-11-27")
    placement.reconcile_all()
    assert [r["day"] for r in rows("SELECT day FROM placements WHERE state = 'active' ORDER BY day")] == [
        "2026-11-25", "2026-11-27"]


def test_a_track_is_placed_through_its_main_task(db, cal, client):
    import tracks
    tracks.add_track(name="Run B", title="Run B", kind="simple")
    [track] = rows("SELECT id FROM tracks")
    [task] = rows("SELECT id FROM tasks WHERE track_id = ?", track["id"])
    write("UPDATE tracks SET placed = 1, duration_min = 30, category = 'cardio' WHERE id = ?", track["id"])
    run()
    [row] = active()
    assert (row["item_kind"], row["item_id"], start_of(row)) == ("track", track["id"], ny(9))
    [shown] = [t for t in client.get("/tasks/overview").json()["days"][0]["tasks"] if t["id"] == task["id"]]
    assert shown["has_block"] is True
    db.complete_task(task["id"], day=TODAY)
    run()
    assert active() == []


# ── Calendar safety: only a provable MILES block is ever written ──

def test_a_placement_pointing_at_another_calendars_event_never_writes_it(db, cal):
    cal.add(PRIMARY, "his-event", "Run B", ny(9), ny(10))
    task = item(db, "Run B", placed=False)
    write("INSERT INTO placements (item_kind, item_id, day, event_id, starts_at, ends_at, state, outcome, created_at,"
          " updated_at) VALUES ('task', ?, ?, 'his-event', ?, ?, 'active', 'created', 't', 't')",
          task, TODAY, ny(9).isoformat(), ny(10).isoformat())
    run()
    assert cal.writes == [] and "his-event" in cal.events[PRIMARY]
    assert blocks()[0]["state"] == "removed"


def test_a_miles_event_without_this_items_tag_is_never_moved_or_deleted(db, cal):
    cal.add(MILES, "review-block", "Study", ny(9), ny(10))
    other = cal.add(MILES, "other-tag", "Run B", ny(12), ny(13),
                    extendedProperties={"private": {"milesPlacement": f"task:999:{TODAY}"}})
    task = item(db, "Run B", placed=False)
    for event_id in ("review-block", other):
        write("INSERT INTO placements (item_kind, item_id, day, event_id, starts_at, ends_at, state, outcome, "
              "created_at, updated_at) VALUES ('task', ?, ?, ?, ?, ?, 'active', 'created', 't', 't')",
              task, TODAY, event_id, ny(9).isoformat(), ny(10).isoformat())
        run()
    assert cal.written() == [] and {"review-block", "other-tag"} <= set(miles_events(cal))
    assert [r["outcome"] for r in blocks()] == ["not_ours", "not_ours"]


def test_an_evallo_event_on_the_miles_calendar_is_refused_by_the_guard(db, cal):
    task = item(db, "Run B", placed=False)
    cal.add(MILES, "evallo-x", "Tutoring", ny(9), ny(10), extendedProperties={"private": {
        "evalloEvent": "true", "evalloSessionId": "c" * 24, "orgId": "fake-org",
        "milesPlacement": f"task:{task}:{TODAY}"}})
    write("INSERT INTO placements (item_kind, item_id, day, event_id, starts_at, ends_at, state, outcome, created_at,"
          " updated_at) VALUES ('task', ?, ?, 'evallo-x', ?, ?, 'active', 'created', 't', 't')",
          task, TODAY, ny(9).isoformat(), ny(10).isoformat())
    assert run() == [("delete", "task", task, "not_ours")]
    assert cal.written() == [] and "evallo-x" in miles_events(cal)
    assert blocks()[0]["state"] == "removed" and run() == [] and cal.written() == []


def test_an_evallo_key_is_never_written_on_a_new_event(db, cal):
    with pytest.raises(ValueError):
        calendar_tools.add_miles_event("Run B", ny(9), ny(10), private={"evalloEvent": "true"})
    assert cal.writes == []


# ── Block outcomes ──

def _failing(cal, verb, error):
    real = cal.events_

    def events_():
        client = real()
        original = getattr(client, verb)

        def broken(*args, **kwargs):
            raise error
        setattr(client, verb, broken)
        client.original = original
        return client
    cal.events_ = events_


def _changed_after_read(cal, change):
    """Each read of an event is followed, before any write, by `change` to it
    in Google (Evallo's sync, or he edits it): a new version."""
    real = cal.events_

    def events_():
        client = real()
        original = client.get

        def get(calendarId, eventId):
            answer = original(calendarId=calendarId, eventId=eventId)
            if calendarId in cal.events and eventId in cal.events[calendarId]:
                change(cal.events[calendarId][eventId])
                cal.touch(calendarId, eventId)
            return answer
        client.get = get
        return client
    cal.events_ = events_


@pytest.mark.parametrize("change", [
    lambda e: e.setdefault("extendedProperties", {}).setdefault("private", {}).update(evalloEvent="true"),
    lambda e: e["extendedProperties"]["private"].pop("milesPlacement"),
])
def test_a_block_changed_between_its_check_and_the_write_is_not_written(db, cal, change):
    # Review, Nov 30 2026 (Blocker 5): the tag and the Evallo properties are
    # checked on one read, and the write carries that read's etag (If-Match).
    task = item(db, "Run B")
    run()
    db.complete_task(task, day=TODAY)
    at_nine = active()[0]
    _changed_after_read(cal, change)
    cal.writes.clear()
    report = run()
    assert report == [("delete", "task", task, "not_removed")]
    assert cal.written() == [] and at_nine["event_id"] in miles_events(cal)
    assert ("refused_412", MILES, at_nine["event_id"]) in cal.writes


def test_the_generic_guarded_write_is_conditional_on_the_checked_version(db, cal):
    cal.add(MILES, "plain", "Study", ny(9), ny(10))
    _changed_after_read(cal, lambda e: e.update(extendedProperties={"private": {"orgId": "fake-org"}}))
    with pytest.raises(calendar_tools.EventChanged):
        calendar_tools._write_delete(MILES, "plain")
    assert "plain" in miles_events(cal) and cal.written() == []


def test_a_shared_calendar_named_miles_never_receives_a_block(db, cal):
    # Review, Nov 30 2026: a writable calendar someone shared, also named
    # MILES and listed first, is not his MILES calendar.
    cal.CALENDARS = [("fake-shared@example.com", "MILES", "writer", False)] + list(cal.CALENDARS)
    cal.events["fake-shared@example.com"] = {}
    calendar_tools._calendar_cache.clear()
    item(db, "Run B")
    run()
    assert cal.events["fake-shared@example.com"] == {} and len(miles_events(cal)) == 1


def test_two_of_his_calendars_named_miles_write_nothing(db, cal):
    cal.CALENDARS = list(cal.CALENDARS) + [("fake-second@example.com", "MILES", "owner", False)]
    cal.events["fake-second@example.com"] = {}
    calendar_tools._calendar_cache.clear()
    item(db, "Run B")
    run()
    assert cal.writes == []
    with pytest.raises(calendar_tools.CalendarAmbiguous):
        calendar_tools.add_miles_event("Run B", ny(9), ny(10))


def test_no_second_miles_calendar_is_made_while_one_he_does_not_own_exists(db, cal):
    # Second review, Nov 30 2026 (N-S2): the only MILES on his list is shared
    # to him (or the Pi's login is not its owner). Making another would send
    # every new block there and lose the old blocks; nothing is written.
    cal.CALENDARS = [(cid, name, "writer" if name == "MILES" else role, primary)
                     for cid, name, role, primary in cal.CALENDARS]
    calendar_tools._calendar_cache.clear()
    with pytest.raises(calendar_tools.CalendarAmbiguous, match="didn't make another one"):
        calendar_tools.add_miles_event("Run B", ny(9), ny(10))
    item(db, "Run B")
    run()
    assert cal.writes == []


def test_two_of_his_miles_calendars_still_let_the_week_be_read(db, cal):
    cal.CALENDARS = list(cal.CALENDARS) + [("fake-second@example.com", "MILES", "owner", False)]
    cal.events["fake-second@example.com"] = {}
    cal.add(MILES, "study", "Study", ny(9), ny(10))
    calendar_tools._calendar_cache.clear()
    week = calendar_tools.events_for_app(ny(0), ny(23))
    assert [e["title"] for e in week["events"]] == ["Study"]
    assert not any(e["editable"] for e in week["events"]), "nothing is editable while MILES is unclear"
    with pytest.raises(calendar_tools.CalendarAmbiguous, match="more than one calendar named MILES"):
        calendar_tools.get_miles_event("study")


def test_the_designated_calendar_id_wins_over_the_name(db, cal, monkeypatch):
    cal.CALENDARS = list(cal.CALENDARS) + [("fake-second@example.com", "MILES", "owner", False)]
    cal.events["fake-second@example.com"] = {}
    calendar_tools._calendar_cache.clear()
    monkeypatch.setenv("MILES_CALENDAR_ID", "fake-second@example.com")
    assert calendar_tools.add_miles_event("Run B", ny(9), ny(10))[0] == "fake-second@example.com"
    monkeypatch.setenv("MILES_CALENDAR_ID", "fake-not-his@example.com")
    with pytest.raises(calendar_tools.CalendarAmbiguous):
        calendar_tools.add_miles_event("Run B", ny(9), ny(10))


def test_a_create_google_refuses_is_not_created_and_tried_again_next_run(db, cal):
    task = item(db, "Run B")
    _failing(cal, "insert", http_error(500))
    assert run() == [("create", "task", task, "not_created")] and blocks() == []
    del cal.events_
    assert run() == [("create", "task", task, "created")]


def test_a_create_that_times_out_and_landed_is_read_back_as_created(db, cal, monkeypatch):
    task = item(db, "Run B")
    real = calendar_tools.add_miles_event

    def late(*args, **kwargs):
        real(*args, **kwargs)
        raise TimeoutError("read timed out")
    monkeypatch.setattr(calendar_tools, "add_miles_event", late)
    assert run() == [("create", "task", task, "created")]
    [row] = active()
    assert row["event_id"] in miles_events(cal) and len(miles_events(cal)) == 1


def test_a_create_that_times_out_and_did_not_land_is_unknown_then_retried(db, cal, monkeypatch, clock):
    task = item(db, "Run B")

    def late(*args, **kwargs):
        raise TimeoutError("read timed out")
    with monkeypatch.context() as patch:
        patch.setattr(calendar_tools, "add_miles_event", late)
        assert run() == [("create", "task", task, "unknown")]
    [row] = active()
    assert row["event_id"] is None and row["outcome"] == "unknown"
    # Review, Nov 30 2026: inside the grace the claim is kept, since the
    # insert may still land, so no second one goes out beside it.
    assert run() == [] and cal.inserts == []
    at(clock, 7, 20)
    assert run() == [("forget", "task", task, "not_created"), ("create", "task", task, "created")]
    assert active()[0]["event_id"] in miles_events(cal)


def test_a_timed_out_create_that_lands_after_its_replacement_is_deleted(db, cal, monkeypatch, clock):
    task = item(db, "Run B")
    real = calendar_tools.add_miles_event
    lost = []

    def late(*args, **kwargs):
        lost.append((args, kwargs))
        raise TimeoutError("read timed out")
    with monkeypatch.context() as patch:
        patch.setattr(calendar_tools, "add_miles_event", late)
        assert run() == [("create", "task", task, "unknown")]
    at(clock, 7, 20)
    run()                                                    # the claim is given up and the item made again
    [row] = active()
    args, kwargs = lost[0]
    real(*args, **kwargs)                                   # the lost insert lands after all
    assert len(miles_events(cal)) == 2
    report = run()
    assert ("duplicate", "task", task, "removed") in report
    assert list(miles_events(cal)) == [row["event_id"]]


def test_an_unknown_create_that_landed_later_is_adopted_not_doubled(db, cal, monkeypatch):
    task = item(db, "Run B")
    real = calendar_tools.add_miles_event
    landed = []

    def late(*args, **kwargs):
        landed.append(args)
        raise TimeoutError("read timed out")
    with monkeypatch.context() as patch:
        patch.setattr(calendar_tools, "add_miles_event", late)
        patch.setattr(calendar_tools, "miles_events_tagged", lambda *a: (_ for _ in ()).throw(OSError()))
        assert run() == [("create", "task", task, "unknown")]
    real(*landed[0][:3], private=landed[0][4])              # the lost write lands after all
    assert run() == [("adopt", "task", task, "created")]
    assert len(miles_events(cal)) == 1 and active()[0]["event_id"] in miles_events(cal)


def test_a_claimed_create_another_run_may_still_be_making_is_left_alone(db, cal):
    task = item(db, "Run B")
    now = placement._now().isoformat()
    write("INSERT INTO placements (item_kind, item_id, day, event_id, starts_at, ends_at, state, outcome, created_at,"
          " updated_at) VALUES ('task', ?, ?, NULL, ?, ?, 'active', 'pending', ?, ?)",
          task, TODAY, ny(9).isoformat(), ny(9, 45).isoformat(), now, now)
    assert run() == [] and cal.writes == []


def test_a_delete_google_refuses_is_not_removed_and_retried(db, cal):
    task = item(db, "Run B")
    run()
    db.complete_task(task, day=TODAY)
    _failing(cal, "delete", http_error(500))
    assert run() == [("delete", "task", task, "not_removed")]
    assert active()[0]["outcome"] == "not_removed"
    del cal.events_
    assert run() == [("delete", "task", task, "removed")] and active() == []


def test_a_delete_whose_read_back_fails_is_unknown(db, cal, monkeypatch):
    task = item(db, "Run B")
    run()
    db.complete_task(task, day=TODAY)
    monkeypatch.setattr(calendar_tools, "placement_write", lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    monkeypatch.setattr(calendar_tools, "get_miles_event", lambda *a: (_ for _ in ()).throw(OSError()))
    assert run() == [("delete", "task", task, "unknown")] and active()[0]["outcome"] == "unknown"


def test_a_block_he_deleted_by_hand_is_made_again(db, cal):
    task = item(db, "Run B")
    run()
    [row] = active()
    cal.remove(MILES, row["event_id"])
    cal.add(PRIMARY, "meeting", "Meeting", ny(9), ny(10))
    report = run()
    assert report == [("verify", "task", task, "gone"), ("create", "task", task, "created")]
    assert start_of(active()[0]) == ny(10)


def test_a_block_he_deleted_by_hand_is_made_again_even_where_it_was(db, cal):
    # Review, Nov 30 2026: an unchanged slot no longer passes unchecked.
    task = item(db, "Run B")
    run()
    [row] = active()
    cal.remove(MILES, row["event_id"])
    assert run() == [("verify", "task", task, "gone"), ("create", "task", task, "created")]
    assert len(miles_events(cal)) == 1


def test_a_failed_move_never_gets_a_block_put_on_top_of_it(db, cal):
    # Review, Nov 30 2026: A cannot leave its slot, so B is not made there.
    first = item(db, "Run B", duration=60)
    run()
    [held] = active()
    assert start_of(held) == ny(9)
    second = item(db, "Rope D", category="other", duration=60)
    write("UPDATE tasks SET window_start = '09:00', window_end = '10:00' WHERE id = ?", second)
    write("UPDATE tasks SET window_start = '10:00', window_end = '12:00' WHERE id = ?", first)
    _failing(cal, "patch", http_error(500))
    report = run()
    assert ("move", "task", first, "not_moved") in report
    assert not any(step[0] == "create" and step[3] == "created" for step in report)
    starts = sorted(e["start"]["dateTime"] for e in miles_events(cal).values())
    assert len(starts) == 1


def test_a_move_google_refuses_is_not_moved_and_the_old_slot_kept(db, cal):
    task = item(db, "Run B")
    run()
    cal.add(PRIMARY, "meeting", "Meeting", ny(9), ny(10))
    _failing(cal, "patch", http_error(500))
    assert run() == [("move", "task", task, "not_moved")]
    assert start_of(active()[0]) == ny(9)


def test_a_calendar_that_cannot_be_read_places_nothing_new_and_keeps_blocks(db, cal, monkeypatch):
    item(db, "Run B")
    run()
    before = blocks()
    item(db, "Rope D", category="cardio", duration=30)
    monkeypatch.setattr(calendar_tools, "busy_blocks", lambda *a, **k: (_ for _ in ()).throw(RuntimeError()))
    cal.writes.clear()
    assert run() == [] and cal.writes == [] and blocks() == before


# ── When it runs ──

def test_nothing_placed_means_no_calendar_read_and_no_write(db, cal):
    db.add_task("Run B", "daily")
    assert placement.request() is False and placement.tick() == []
    assert cal.gets == [] and cal.writes == [] and rows("SELECT * FROM task_settings WHERE name LIKE 'placement%'") == []


def test_the_task_day_and_a_change_to_his_own_events_trigger_the_tick(db, cal):
    item(db, "Run B")
    assert placement.tick() == ["day", "calendar"]
    assert len(active()) == 1
    cal.add(PRIMARY, "meeting", "Meeting", ny(9), ny(10))
    assert placement.tick() == ["calendar"]
    assert start_of(active()[0]) == ny(10)


def test_its_own_writes_never_trigger_it(db, cal):
    item(db, "Run B")
    placement.tick()
    writes = list(cal.writes)
    # Its own block is on the calendar now, and another MILES event appears:
    # neither is a change to a non-MILES event.
    cal.add(MILES, "review-block", "Study", ny(15), ny(16))
    assert placement.tick() == [] and cal.writes == writes


def test_an_unknown_placement_is_retried_by_the_tick(db, cal, monkeypatch):
    task = item(db, "Run B")
    placement.tick()
    db.complete_task(task, day=TODAY)
    with monkeypatch.context() as patch:
        patch.setattr(calendar_tools, "placement_write", lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
        patch.setattr(calendar_tools, "get_miles_event", lambda *a: (_ for _ in ()).throw(OSError()))
        placement.reconcile_all()
    assert active()[0]["outcome"] == "unknown"
    assert placement.tick() == ["retry"] and active() == []


def test_the_next_task_day_reconciles_at_four(db, cal, clock):
    item(db, "Run B")
    placement.tick()
    at(clock, 3, 55, day=26)
    assert placement.tick() == []
    at(clock, 4, 0, day=26)
    assert placement.tick() == ["day"]
    assert [r["day"] for r in rows("SELECT DISTINCT day FROM placements WHERE state = 'active' ORDER BY day")] == [
        "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-28"]


def test_the_sessions_timer_runs_the_tick(db, cal, monkeypatch):
    import sessions
    seen = []
    monkeypatch.setattr(placement, "tick", lambda now=None: seen.append(now))
    sessions.tick(datetime(2026, 11, 25, 7, 0), notify=lambda *a, **k: 1)
    assert len(seen) == 1


def test_a_change_to_a_placed_item_through_the_app_runs_it(db, cal, client):
    task = item(db, "Run B")
    run()
    assert client.post(f"/tasks/{task}/complete", json={"day": TODAY}).status_code == 200
    assert active() == []


def test_undo_of_a_pause_places_the_blocks_again_and_undo_of_a_resume_removes_them(db, cal, client):
    task = item(db, "Run B")
    run()
    made = pauses.start("task", task, resume_day="2026-11-28")
    assert active() == []
    assert client.post(f"/tasks/changes/{made['change_id']}/undo").status_code == 200
    assert len(active()) == 1
    made = pauses.start("task", task, resume_day="2026-11-28")
    ended = pauses.resume(made["id"])
    assert len(active()) == 1
    assert client.post(f"/tasks/changes/{ended['change_id']}/undo").status_code == 200
    assert active() == []


def test_a_google_failure_never_undoes_the_database_write(db, cal):
    task = item(db, "Run B", placed=False)
    _failing(cal, "insert", http_error(500))
    made = placement.set_item("task", task, 45)
    assert rows("SELECT placed FROM tasks WHERE id = ?", task) == [{"placed": 1}] and made["change_id"]


# ── The setting and its undo ──

def test_schedule_and_unschedule_are_undoable(db, cal):
    task = item(db, "Run B", placed=False, duration=None)
    made = placement.set_item("task", task, 45)
    assert len(active()) == 1
    tasks_view.undo(made["change_id"])
    assert rows("SELECT placed, duration_min FROM tasks WHERE id = ?", task) == [{"placed": 0, "duration_min": None}]
    placement.request()
    assert active() == []
    placement.set_item("task", task, 45, ("18:00", "20:00"))
    cleared = placement.clear_item("task", task)
    assert active() == []
    tasks_view.undo(cleared["change_id"])
    placement.request()
    assert start_of(active()[0]) == ny(18)


def test_unschedule_of_an_item_that_is_not_placed_changes_nothing(db, cal):
    task = item(db, "Run B", placed=False)
    logged = change_rows()
    with pytest.raises(placement.PlacementRefused) as refused:
        placement.clear_item("task", task)
    assert refused.value.said == "Nothing was changed. Run B isn't on your calendar." and change_rows() == logged


@pytest.mark.parametrize("minutes", [0, 4, 481, "45"])
def test_a_duration_out_of_range_is_refused(db, minutes):
    task = item(db, "Run B", placed=False)
    with pytest.raises(placement.PlacementRefused):
        placement.set_item("task", task, minutes)


# ── fixtures ──

@pytest.fixture
def client(db):
    server.app.dependency_overrides[server.get_current_user] = lambda: "fake-actor"
    yield TestClient(server.app)
    server.app.dependency_overrides.clear()
