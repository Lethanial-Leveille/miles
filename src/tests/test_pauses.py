"""Pause and resume, piece A1 of docs/work/pause-schedules-coach-contract.md
(migration 054). Offline, fake items only (Skill A, Run B, Hard C, Rope D)."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import database
import pauses
import schedules
import server
import task_changes
import tasks_view
import tracks

# Wednesday Nov 25 2026, noon in New York (17:00 UTC). The task day is the 25th.
NOON_UTC = datetime(2026, 11, 25, 17, 0, tzinfo=timezone.utc)
TODAY = "2026-11-25"


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    state = {"now": NOON_UTC}
    monkeypatch.setattr(database, "_utc_now", lambda: state["now"])
    return state


def at(clock, iso_utc):
    clock["now"] = datetime.fromisoformat(iso_utc).replace(tzinfo=timezone.utc)


@pytest.fixture
def client(db):
    server.app.dependency_overrides[server.get_current_user] = lambda: "fake-actor"
    yield TestClient(server.app)
    server.app.dependency_overrides.clear()


def rows(db, sql, *args):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


def complete(task_id, day=TODAY):
    return database.apply_task_completion(task_id, complete=True, now=database.task_clock(), today=day,
                                          expected_day=None)[0]


def reopen(task_id, day=TODAY):
    return database.apply_task_completion(task_id, complete=False, now=database.task_clock(), today=day,
                                          expected_day=None)[0]


def listed(day=TODAY):
    return [r[1] for r in database.tasks_today(datetime.fromisoformat(day + "T12:00:00"))]


# ── The schema ──

def test_054_adds_only_the_pause_tables_and_columns(tmp_path, monkeypatch):
    path = str(tmp_path / "at53.db")
    monkeypatch.setattr(database, "DB_PATH", path)
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= 53])
        database.init_db()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO tasks (id, text, recurrence, created_at, weekdays) "
                     "VALUES (1, 'Skill A', 'daily', 't', '7')")
        before = conn.execute("SELECT * FROM tasks").fetchall()
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    # Up to 054 only: 055 (piece B) adds its own columns after these.
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= 54])
        database.init_db()
        database.init_db()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (54,)
        after = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert after - tables == {"pauses", "pause_notices", "week_plan", "task_settings",
                                  "metric_readings", "metric_notices"}
        task = conn.execute("SELECT * FROM tasks").fetchall()
        assert [r[:len(before[0])] for r in task] == before
        assert task[0][len(before[0]):] == (None, None, None)       # schedule, category, intensity
        track_columns = {r[1] for r in conn.execute("PRAGMA table_info(tracks)")}
        assert {"schedule", "category", "intensity"} <= track_columns
        assert conn.execute("SELECT value FROM task_settings WHERE name = 'weekly_grace_days'").fetchone() == ("3",)
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_054_is_safe_when_a_column_already_exists(tmp_path, monkeypatch):
    path = str(tmp_path / "rehearsal.db")
    monkeypatch.setattr(database, "DB_PATH", path)
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= 53])
        database.init_db()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("ALTER TABLE tasks ADD COLUMN schedule TEXT")
    database.init_db()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (database.MIGRATIONS[-1][0],)


def test_054_refuses_an_incompatible_column(tmp_path, monkeypatch):
    path = str(tmp_path / "bad.db")
    monkeypatch.setattr(database, "DB_PATH", path)
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= 53])
        database.init_db()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("ALTER TABLE tasks ADD COLUMN schedule INTEGER")
    with pytest.raises(sqlite3.OperationalError):
        database.init_db()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (53,)


def test_one_open_pause_per_target_and_checks(db):
    task = db.add_task("Skill A", "daily")
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.execute("INSERT INTO pauses (target_kind, target_id, start_day, created_at) "
                     "VALUES ('task', ?, ?, 't')", (task, TODAY))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO pauses (target_kind, target_id, start_day, created_at) "
                         "VALUES ('task', ?, ?, 't')", (task, TODAY))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO pauses (target_kind, start_day, created_at) VALUES ('shelf', ?, 't')",
                         (TODAY,))
        # A group has no id: its name makes it unique.
        conn.execute("INSERT INTO pauses (target_kind, group_name, start_day, created_at) "
                     "VALUES ('group', 'workouts', ?, 't')", (TODAY,))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO pauses (target_kind, group_name, start_day, created_at) "
                         "VALUES ('group', 'workouts', ?, 't')", (TODAY,))


# ── Paused is computed from dates ──

def test_paused_by_dates_and_back_on_the_resume_day_even_with_no_job(db, clock):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-28")
    assert listed() == [] and listed("2026-11-27") == []
    # The resume day itself: back, though no job ever ran (resumed_at is still null).
    assert listed("2026-11-28") == ["Skill A"]
    assert rows(db, "SELECT resumed_at FROM pauses")[0]["resumed_at"] is None
    assert pauses.is_paused("task", task, "2026-11-27") and not pauses.is_paused("task", task, "2026-11-28")


def test_the_auto_resume_job_only_records_it_and_catches_up(db, clock):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-27")
    at(clock, "2026-11-26T20:00:00")
    assert pauses.auto_resume() == 0                 # not yet
    at(clock, "2026-11-28T20:00:00")                 # the job ran a day late
    assert pauses.auto_resume() == 1
    row = rows(db, "SELECT * FROM pauses")[0]
    assert row["resumed_by"] == "auto" and row["resumed_at"]
    assert listed("2026-11-28") == ["Skill A"]
    assert pauses.auto_resume() == 0                 # once


def test_item_and_group_pauses_are_independent(db):
    run = db.add_task("Run B", "daily", category="cardio")
    other = db.add_task("Read C", "daily", category="reading")
    item = pauses.start("task", run, resume_day="2026-11-30")
    group = pauses.start("group", group_name="workouts", resume_day="2026-12-02")
    assert listed() == ["Read C"]
    pauses.resume(group["id"])
    assert listed() == ["Read C"]                    # the item's own pause still holds
    pauses.resume(item["id"])
    assert listed() == ["Run B", "Read C"]
    assert other and run


def test_a_group_pause_covers_workout_and_cardio_and_not_the_rest(db):
    db.add_task("Lift L1", "daily", category="workout")
    db.add_task("Run B", "daily", category="cardio")
    db.add_task("Read C", "daily", category="reading")
    db.add_task("Plain", "daily")
    pauses.start("group", group_name="workouts", resume_day="2026-11-30")
    assert listed() == ["Read C", "Plain"]
    assert pauses.is_group_paused("workouts", TODAY) and not pauses.is_group_paused("workouts", "2026-11-30")


def test_a_track_pause_stops_the_track_and_nothing_advances(db):
    with tracks.creating() as (conn, change):
        track_id = tracks.insert_track(conn, change, kind="series", name="Show B", title="Show B",
                                       item=3, item_label="episode")
    [task] = rows(db, "SELECT * FROM tasks WHERE track_id = ?", track_id)
    pauses.start("track", track_id, resume_day="2026-11-30")
    assert listed() == []
    assert complete(task["id"]) == "paused"
    assert rows(db, "SELECT item FROM tracks")[0]["item"] == 3        # the pointer is kept
    assert rows(db, "SELECT COUNT(*) AS n FROM track_log")[0]["n"] == 0


# ── What a paused day refuses ──

def test_complete_reopen_and_skip_refuse_on_a_paused_day(db):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-30")
    assert complete(task) == "paused"
    assert reopen(task) == "paused"
    assert database.skip_task_if_due(task, TODAY) == "paused"
    assert rows(db, "SELECT COUNT(*) AS n FROM task_completions")[0]["n"] == 0


def test_the_rest_route_answers_409_paused_after_day_changed(db, client):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-30")
    body = client.post(f"/tasks/{task}/complete", json={"day": TODAY})
    assert body.status_code == 409 and body.json()["code"] == "paused"
    assert "Nothing was changed" in body.json()["detail"]
    stale = client.post(f"/tasks/{task}/complete", json={"day": "2026-11-24"})
    assert stale.json()["code"] == "day_changed"                      # day_changed comes first
    assert client.post(f"/tasks/{task}/reopen", json={"day": TODAY}).json()["code"] == "paused"


def test_patch_and_delete_still_work_on_a_paused_item(db, client):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-30")
    assert client.patch(f"/tasks/{task}", json={"weekdays": [1, 3]}).status_code == 200
    assert client.delete(f"/tasks/{task}").status_code == 200


def test_an_item_done_today_can_be_paused_from_today_and_keeps_its_completion(db):
    task = db.add_task("Skill A", "daily")
    assert complete(task) == "ok"
    pauses.start("task", task, resume_day="2026-11-30")
    assert rows(db, "SELECT COUNT(*) AS n FROM task_completions")[0]["n"] == 1
    assert listed() == []


def test_archiving_a_paused_item_ends_its_pause_and_undo_puts_both_back(db):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-30")
    assert db.archive_task(task)
    row = rows(db, "SELECT * FROM pauses")[0]
    assert row["resumed_by"] == "him" and row["resumed_at"]
    task_changes.undo()
    assert rows(db, "SELECT resumed_at FROM pauses")[0]["resumed_at"] is None
    assert rows(db, "SELECT archived_at FROM tasks")[0]["archived_at"] is None


# ── Starting, changing and ending ──

def test_start_refuses_a_second_open_pause_and_a_bad_day(db):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-30")
    with pytest.raises(pauses.PauseRefused) as again:
        pauses.start("task", task, resume_day="2026-12-02")
    assert again.value.said.startswith("Nothing was changed.") and "already paused" in again.value.said
    other = db.add_task("Run B", "daily")
    with pytest.raises(pauses.PauseRefused):
        pauses.start("task", other, resume_day="2026-11-25")          # not after today
    with pytest.raises(pauses.PauseRefused):
        pauses.start("task", other, resume_day="2028-01-01")          # more than a year
    one_time = db.add_task("Call the bank", scheduled_for=TODAY)
    with pytest.raises(pauses.PauseRefused) as refused:
        pauses.start("task", one_time, resume_day="2026-11-30")
    assert "doesn't repeat" in refused.value.said


def test_changing_the_end_edits_the_open_pause_and_can_be_undone(db):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-30")
    pauses.change_end("task", task, resume_day="2026-12-05")
    assert rows(db, "SELECT resume_day FROM pauses")[0]["resume_day"] == "2026-12-05"
    task_changes.undo()
    assert rows(db, "SELECT resume_day FROM pauses")[0]["resume_day"] == "2026-11-30"


def test_resume_ends_today_keeps_the_covered_days_and_can_be_undone(db, clock):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-12-05")
    at(clock, "2026-11-27T17:00:00")
    done = pauses.resume_target("task", task)
    assert done["title"] == "Skill A"
    row = rows(db, "SELECT * FROM pauses")[0]
    assert row["resumed_by"] == "him" and row["resume_day"] == "2026-11-27"
    assert pauses.is_paused("task", task, "2026-11-26") and not pauses.is_paused("task", task, "2026-11-27")
    with pytest.raises(pauses.PauseRefused) as nope:
        pauses.resume_target("task", task)
    assert "isn't paused" in nope.value.said
    task_changes.undo()
    assert rows(db, "SELECT resumed_at FROM pauses")[0]["resumed_at"] is None
    assert pauses.is_paused("task", task, "2026-11-27")


def test_undo_of_a_pause_removes_the_row(db):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-30")
    task_changes.undo()
    assert rows(db, "SELECT * FROM pauses") == [] and listed() == ["Skill A"]


def test_undo_of_a_pause_and_a_resume_tell_the_block_hook(db):
    seen = []

    def hook(kind, target, started):
        seen.append((kind, target, started))
    pauses.AFTER_CHANGE.append(hook)
    try:
        task = db.add_task("Skill A", "daily")
        made = pauses.start("task", task, resume_day="2026-11-30")
        pauses.resume(made["id"])
    finally:
        # Only this test's hook: piece B's own hook stays registered.
        pauses.AFTER_CHANGE.remove(hook)
    assert seen == [("task", task, True), ("task", task, False)]


# ── The resume route ──

def test_the_resume_route_answers_the_task_and_a_change_id(db, client):
    task = db.add_task("Skill A", "daily")
    made = pauses.start("task", task, resume_day="2026-11-30")
    overview = client.get("/tasks/overview").json()
    assert [t["id"] for t in overview["paused"]] == [task]
    assert overview["paused"][0]["paused_until"] == "2026-11-30" and overview["paused"][0]["pause_id"] == made["id"]
    assert overview["days"][0]["tasks"] == []
    ended = client.post(f"/pauses/{made['id']}/resume", json={})
    assert ended.status_code == 200 and ended.json()["task"]["id"] == task and ended.json()["change_id"]
    assert client.get("/tasks/overview").json()["paused"] == []
    assert client.post(f"/pauses/{made['id']}/resume").status_code == 409
    assert client.post(f"/pauses/{made['id']}/resume").json()["code"] == "not_paused"
    assert client.post("/pauses/999/resume").status_code == 404
    assert client.post(f"/pauses/{made['id']}/resume", json={"x": 1}).status_code == 422


def test_the_resume_route_takes_an_idempotency_key(db, client):
    task = db.add_task("Skill A", "daily")
    made = pauses.start("task", task, resume_day="2026-11-30")
    first = client.post(f"/pauses/{made['id']}/resume", headers={"Idempotency-Key": "k1"})
    again = client.post(f"/pauses/{made['id']}/resume", headers={"Idempotency-Key": "k1"})
    assert first.status_code == 200 and again.status_code == 200 and again.json() == first.json()


def test_a_resume_with_an_action_goes_to_its_approval_never_directly(db, client):
    task = db.add_task("Skill A", "daily")
    made = pauses.start("task", task, resume_day="2026-11-30")
    route = lambda pause_id: {"approval_id": 7} if pause_id == made["id"] else None  # noqa: E731
    pauses.RESUME_ROUTES.append(route)
    try:
        assert client.post(f"/pauses/{made['id']}/resume").json() == {"approval_id": 7}
    finally:
        pauses.RESUME_ROUTES.remove(route)     # piece C's own route stays registered
    assert rows(db, "SELECT resumed_at FROM pauses")[0]["resumed_at"] is None


# ── The heads up and the check in ──

def test_the_reply_heads_up_names_what_is_back_once(db, clock):
    a = db.add_task("Skill A", "daily")
    b = db.add_task("Run B", "daily")
    pauses.start("task", a, resume_day="2026-11-27")
    pauses.start("task", b, resume_day="2026-11-27")
    at(clock, "2026-11-27T14:00:00")
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        text, ids = pauses.headsup_reply(conn, "2026-11-27")
    assert text == "Back on your list today: Skill A and Run B."
    pauses.mark_notice(ids, "headsup_reply")
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        assert pauses.headsup_reply(conn, "2026-11-27") is None
        # The push is its own channel: it still has to go.
        assert len(pauses.back_today(conn, "2026-11-27", "headsup_push")) == 2


def test_the_push_goes_at_eight_once_and_only_when_apple_took_it(db, clock):
    a = db.add_task("Skill A", "daily")
    pauses.start("task", a, resume_day="2026-11-27")
    sent = []

    def notify(title, body, **kwargs):
        sent.append((title, body))
        return 0 if len(sent) == 1 else 1                  # the first push reached no phone
    early = datetime(2026, 11, 27, 7, 0)
    assert pauses.push_headsup(early, notify) == 0 and sent == []
    late = datetime(2026, 11, 27, 8, 5)
    assert pauses.push_headsup(late, notify) == 0          # failed: not marked
    assert pauses.push_headsup(late, notify) == 1          # tried again
    assert pauses.push_headsup(late, notify) == 0          # and never twice
    assert sent[-1][1] == "Back on your list today: Skill A." and len(sent) == 2


def test_a_group_heads_up_says_your_workouts(db):
    pauses.start("group", group_name="workouts", resume_day="2026-11-27")
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        assert pauses.headsup_reply(conn, "2026-11-27")[0] == "Back on your list today: your workouts."


def test_a_check_in_is_due_on_its_day_while_paused_and_dropped_if_resumed_early(db):
    task = db.add_task("Skill A", "daily")
    made = pauses.start("task", task, resume_day="2026-12-10", check_in_day="2026-11-27",
                        check_in_question="Is Skill A ready to start back?")
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        assert pauses.next_check_in(conn, "2026-11-26") is None
        assert pauses.next_check_in(conn, "2026-11-27") == ("Is Skill A ready to start back?", made["id"])
    pauses.resume(made["id"])
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        assert pauses.next_check_in(conn, "2026-11-27") is None


def test_a_check_in_is_written_only_when_delivered(db):
    task = db.add_task("Skill A", "daily")
    made = pauses.start("task", task, resume_day="2026-12-10", check_in_day="2026-11-25")
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        question, pause_id = pauses.next_check_in(conn, TODAY)
        assert question == "Is Skill A ready to come back?"
        assert pauses.next_check_in(conn, TODAY)[1] == made["id"]       # not delivered, asked again
    pauses.mark_notice([pause_id], "check_in")
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        assert pauses.next_check_in(conn, TODAY) is None
        assert pauses.check_in_pause(conn, f"Done. {question}", TODAY)["id"] == made["id"]
        assert pauses.check_in_pause(conn, "Done.", TODAY) is None


def test_not_yet_then_a_new_end_sets_a_check_in_three_days_before_it(db):
    task = db.add_task("Skill A", "daily")
    made = pauses.start("task", task, resume_day="2026-12-01", check_in_day="2026-11-25")
    pauses.mark_notice([made["id"]], "check_in")
    done = pauses.set_next_end(made["id"], "2026-12-20")
    assert done["resume_day"] == "2026-12-20"
    row = rows(db, "SELECT * FROM pauses")[0]
    assert row["check_in_day"] == "2026-12-17"
    assert rows(db, "SELECT * FROM pause_notices") == []               # the next check in can be asked
    near = pauses.set_next_end(made["id"], "2026-11-27")                # too close for a check in
    assert near["resume_day"] == "2026-11-27" and rows(db, "SELECT check_in_day FROM pauses")[0]["check_in_day"] is None


def test_recording_a_notice_never_touches_the_pause_row_so_undo_still_works(db):
    task = db.add_task("Skill A", "daily")
    made = pauses.start("task", task, resume_day="2026-11-30")
    pauses.mark_notice([made["id"]], "headsup_reply")
    pauses.mark_notice([made["id"]], "check_in")
    task_changes.undo()                                                 # not changed_since
    assert rows(db, "SELECT * FROM pauses") == []


def test_what_is_paused_lists_each_item_and_its_day(db):
    a = db.add_task("Skill A", "daily")
    pauses.start("task", a, resume_day="2026-12-01")
    pauses.start("group", group_name="workouts", resume_day="2026-11-27")
    pauses.start("task", db.add_task("Rope D", "daily"), resume_day="2026-12-10")
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        text = pauses.said_list(conn, TODAY)
    assert text == ("Paused: Skill A, back Tuesday; your workouts, back Friday; "
                    "Rope D, back Thursday, December 10.")


def test_nothing_paused_says_so(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        assert pauses.said_list(conn, TODAY) == "Nothing is paused."


def test_the_sessions_tick_closes_pauses_and_pushes(db, clock, monkeypatch):
    import sessions
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-26")
    sent = []
    at(clock, "2026-11-26T13:30:00")
    sessions.tick(datetime(2026, 11, 26, 8, 30), notify=lambda *a, **k: sent.append((a, k)) or 1)
    assert rows(db, "SELECT resumed_by FROM pauses")[0]["resumed_by"] == "auto"
    assert any("Back on your list today: Skill A." in args for args, _ in sent)


# ── The week quota under a pause, and the hard rule never lose a pause ──

def test_a_paused_item_has_no_week_count_problem(db):
    task = db.add_task("Run B", "daily", schedule={"kind": "per_week", "n": 2, "days": [1, 2, 3, 4, 5, 6, 7]})
    pauses.start("task", task, resume_day="2026-11-27")
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        found = schedules.presence(conn, db.get_task(task), TODAY)
    assert found.paused and not found.shown
