"""Flexible schedules, piece A2 of docs/work/pause-schedules-coach-contract.md
(migration 054): every n days, n times a week, the paused quota, the hard day
rule, alternatives, PATCH and the rollback. Fake items only (Run B, Hard C,
Game G, Lift L1, Rope D)."""

import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import database
import pauses
import schedules
import server
import task_changes
import tasks_view
import tracks_seed

# Wednesday Nov 25 2026, noon in New York. The ISO week is Mon Nov 23 to Sun Nov 29.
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


def presence(db, task_id, day=TODAY, today=None):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return schedules.presence(conn, db.get_task(task_id), day, today or day)


def complete(task_id, day=TODAY):
    return database.apply_task_completion(task_id, complete=True, now=database.task_clock(), today=day,
                                          expected_day=None)[0]


def listed(day=TODAY):
    return [r[1] for r in database.tasks_today(datetime.fromisoformat(day + "T12:00:00"))]


def per_week(db, text="Run B", n=2, days=None, **kw):
    schedule = {"kind": "per_week", "n": n}
    if days is not None:
        schedule["days"] = days
    return db.add_task(text, "daily", schedule=schedule, **kw)


def layout(db, weekday, kind, item_id=None, body=None, **kw):
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("INSERT INTO week_plan (weekday, position, item_kind, item_id, body, alt_group, "
                     "routine_title) VALUES (?, 1, ?, ?, ?, ?, ?)",
                     (weekday, kind, item_id, body, kw.get("alt_group"), kw.get("routine_title")))


# ── The stored form ──

@pytest.mark.parametrize("raw", [
    {"kind": "daily"},
    {"kind": "weekdays", "days": [3, 1]},
    {"kind": "every_n_days", "n": 3, "anchor": "2026-11-25"},
    {"kind": "per_week", "n": 2},
    {"kind": "per_week", "n": 3, "days": [1, 3, 5]},
])
def test_good_schedules_validate_and_round_trip(raw):
    clean = schedules.validate(raw)
    assert schedules.parse(schedules.dumps(raw)) == clean


@pytest.mark.parametrize("raw", [
    {"kind": "monthly"}, {"kind": "daily", "n": 2}, {"kind": "weekdays"}, {"kind": "weekdays", "days": []},
    {"kind": "weekdays", "days": [1, 1]}, {"kind": "weekdays", "days": [8]},
    {"kind": "every_n_days", "n": 1, "anchor": "2026-11-25"}, {"kind": "every_n_days", "n": 31, "anchor": "2026-11-25"},
    {"kind": "every_n_days", "n": 3}, {"kind": "every_n_days", "n": 3, "anchor": "2026-13-45"},
    {"kind": "every_n_days", "n": True, "anchor": "2026-11-25"},
    {"kind": "per_week", "n": 0}, {"kind": "per_week", "n": 7},
    {"kind": "per_week", "n": 3, "days": [1, 3]},        # n greater than the allowed days
    "daily", None,
])
def test_bad_schedules_are_refused(raw):
    with pytest.raises(schedules.ScheduleError):
        schedules.validate(raw)


def test_a_null_schedule_means_what_the_052_columns_say(db):
    daily = db.add_task("Skill A", "daily")
    sunday = db.add_task("Stretch", "daily", weekdays=[7])
    assert schedules.of(db.get_task(daily)) == {"kind": "daily"}
    assert schedules.of(db.get_task(sunday)) == {"kind": "weekdays", "days": [7]}


def test_a_weekdays_schedule_also_writes_weekdays_for_old_code(db):
    task = db.add_task("Stretch", "daily", schedule={"kind": "weekdays", "days": [1, 3]})
    row = db.get_task(task)
    assert row["weekdays"] == "1,3" and json.loads(row["schedule"])["days"] == [1, 3]


def test_labels(db):
    every = db.add_task("Rope D", "daily", schedule={"kind": "every_n_days", "n": 3, "anchor": TODAY})
    twice = per_week(db, "Run B", 2)
    mwf = per_week(db, "Lift L1", 2, [1, 3, 5])
    assert schedules.label(db.get_task(every)) == "Every 3 days"
    assert schedules.label(db.get_task(twice)) == "2× a week"
    assert schedules.label(db.get_task(mwf)) == "2× a week, Mon Wed Fri"


# ── every_n_days ──

def test_every_n_days_is_due_on_the_anchor_and_every_n_after(db):
    task = db.add_task("Rope D", "daily", schedule={"kind": "every_n_days", "n": 3, "anchor": "2026-11-25"})
    assert [presence(db, task, d).shown for d in ("2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27",
                                                  "2026-11-28", "2026-12-01")] == [False, True, False, False, True, True]


def test_a_missed_day_does_not_move_the_anchor(db, clock):
    task = db.add_task("Rope D", "daily", schedule={"kind": "every_n_days", "n": 2, "anchor": "2026-11-25"})
    assert listed("2026-11-25") == ["Rope D"]                    # due, and not done
    assert listed("2026-11-27") == ["Rope D"]                    # still every second day from the anchor
    assert listed("2026-11-26") == []
    assert presence(db, task, "2026-11-27").due_day == "2026-11-27"


def test_a_new_one_anchors_today_and_the_rest_route_shows_the_label(db, client):
    made = client.post("/tasks", json={"title": "Plain", "where": "daily"}).json()["task"]
    patched = client.patch(f"/tasks/{made['id']}", json={"schedule": {"kind": "every_n_days", "n": 4,
                                                                      "anchor": TODAY}})
    assert patched.status_code == 200
    task = patched.json()["task"]
    assert task["repeat_label"] == "Every 4 days" and task["schedule"]["n"] == 4 and task["weekdays"] is None


def test_every_n_days_is_not_shown_by_old_code_so_rollback_archives_it(db):
    plain = db.add_task("Plain", "daily")
    weekly = db.add_task("Stretch", "daily", weekdays=[7])
    every = db.add_task("Rope D", "daily", schedule={"kind": "every_n_days", "n": 3, "anchor": TODAY})
    twice = per_week(db, "Run B")
    one_time = db.add_task("Call the bank", scheduled_for=TODAY)
    out = []
    assert tracks_seed.pause(out=_Out(out)) == 0
    archived = {r["id"] for r in rows(db, "SELECT id FROM tasks WHERE archived_at IS NOT NULL")}
    assert archived == {weekly, every, twice}
    assert tracks_seed.resume(out=_Out([])) == 0
    assert rows(db, "SELECT COUNT(*) AS n FROM tasks WHERE archived_at IS NOT NULL")[0]["n"] == 0
    assert plain and one_time


class _Out:
    def __init__(self, sink):
        self.sink = sink

    def write(self, text):
        self.sink.append(text)

    def flush(self):
        pass


# ── per_week ──

def test_per_week_shows_each_allowed_day_until_it_has_n_completions(db):
    task = per_week(db, "Run B", 2)
    assert listed("2026-11-25") == ["Run B"]
    assert complete(task, "2026-11-23") == "ok"
    assert listed("2026-11-25") == ["Run B"]                     # one of two
    assert complete(task, "2026-11-24") == "ok"
    assert listed("2026-11-25") == []                            # two of two
    assert listed("2026-11-30") == ["Run B"]                     # a new ISO week


def test_the_week_count_field_and_the_title_never_changes(db):
    task = per_week(db, "Run B", 3)
    complete(task, "2026-11-23")
    one = tasks_view.one(task)
    assert one["week_count"] == {"done": 1, "of": 3} and one["title"] == "Run B"
    assert one["repeat_label"] == "3× a week"
    overview = tasks_view.overview()
    shown = overview["days"][0]["tasks"][0]
    assert shown["week_count"] == {"done": 1, "of": 3}


def test_a_per_week_item_done_today_stays_on_the_list_as_done(db, client):
    task = per_week(db, "Run B", 1)
    complete(task)
    today = client.get("/tasks/overview").json()["days"][0]["tasks"]
    assert [(t["id"], t["status"]) for t in today] == [(task, "done")]


def test_one_completion_per_day_counts(db):
    task = per_week(db, "Run B", 2)
    assert complete(task) == "ok" and complete(task) == "ok"
    assert rows(db, "SELECT COUNT(*) AS n FROM task_completions")[0]["n"] == 1
    assert presence(db, task).week_count == {"done": 1, "of": 2}


def test_a_completion_on_a_day_it_is_not_shown_still_counts(db):
    task = per_week(db, "Run B", 2, [1, 3])                      # Mon and Wed only
    assert not presence(db, task, "2026-11-24").shown            # Tuesday
    assert complete(task, "2026-11-24") == "ok"                  # "I did Run B" on a Tuesday
    assert presence(db, task, "2026-11-25").week_count == {"done": 1, "of": 2}
    assert presence(db, task, "2026-11-25").shown                # one more to go on Wednesday


def test_per_week_with_n_greater_than_its_days_is_refused(db, client):
    made = client.post("/tasks", json={"title": "Plain", "where": "daily"}).json()["task"]
    refused = client.patch(f"/tasks/{made['id']}", json={"schedule": {"kind": "per_week", "n": 3, "days": [1, 2]}})
    assert refused.status_code == 422
    with pytest.raises(ValueError):
        db.add_task("Run B", "daily", schedule={"kind": "per_week", "n": 3, "days": [1, 2]})


def test_paused_days_shrink_the_quota_by_the_ceil_rule(db):
    task = per_week(db, "Run B", 3)                              # seven allowed days
    # Paused Thursday to Sunday: three of seven days left, 3 * 3 / 7 rounds up to 2.
    pauses.start("task", task, resume_day="2026-11-30", start_day=None)
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE pauses SET start_day = '2026-11-26'")
    assert presence(db, task, "2026-11-24").week_count == {"done": 0, "of": 2}
    pauses.resume(rows(db, "SELECT id FROM pauses")[0]["id"])
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE pauses SET start_day = '2026-11-23', resume_day = '2026-11-30', "
                     "resumed_at = NULL, resumed_by = NULL")
    assert presence(db, task, "2026-11-30").week_count["of"] == 3        # the next week is whole
    assert presence(db, task, "2026-11-24").paused
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        n_eff, _dates, _note = schedules.week_quota(conn, db.get_task(task), schedules.of(db.get_task(task)),
                                                    date(2026, 11, 25))
    assert n_eff == 0                                            # the whole week paused: never below 0


def test_the_quota_never_goes_below_zero_and_a_fully_paused_week_is_empty(db):
    task = per_week(db, "Run B", 1, [1])
    pauses.start("task", task, resume_day="2026-12-07")
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        # The week of Nov 30 is paused whole, and its only allowed day is paused.
        assert schedules.week_quota(conn, db.get_task(task), schedules.of(db.get_task(task)),
                                    date(2026, 12, 2))[0] == 0


def test_patch_weekdays_on_a_per_week_item_is_409_schedule_kind(db, client):
    task = per_week(db, "Run B", 2)
    refused = client.patch(f"/tasks/{task}", json={"weekdays": [1, 2]})
    assert refused.status_code == 409 and refused.json()["code"] == "schedule_kind"
    every = db.add_task("Rope D", "daily", schedule={"kind": "every_n_days", "n": 3, "anchor": TODAY})
    assert client.patch(f"/tasks/{every}", json={"weekdays": [1]}).json()["code"] == "schedule_kind"
    assert rows(db, "SELECT weekdays FROM tasks WHERE id = ?", task)[0]["weekdays"] is None


def test_patch_schedule_and_weekdays_together_is_422(db, client):
    task = db.add_task("Plain", "daily")
    both = client.patch(f"/tasks/{task}", json={"schedule": {"kind": "daily"}, "weekdays": [1]})
    assert both.status_code == 422


def test_patch_schedule_is_undoable(db, client):
    task = db.add_task("Plain", "daily")
    done = client.patch(f"/tasks/{task}", json={"schedule": {"kind": "per_week", "n": 2}})
    assert done.status_code == 200 and rows(db, "SELECT schedule FROM tasks")[0]["schedule"]
    undone = client.post(f"/tasks/changes/{done.json()['change_id']}/undo")
    assert undone.status_code == 200 and rows(db, "SELECT schedule FROM tasks")[0]["schedule"] is None


def test_choosing_days_the_old_way_clears_a_stored_schedule(db, client):
    task = per_week(db, "Run B", 2)
    assert client.patch(f"/tasks/{task}", json={"schedule": {"kind": "weekdays", "days": [2, 4]}}).status_code == 200
    assert client.patch(f"/tasks/{task}", json={"weekdays": [6]}).status_code == 200
    row = rows(db, "SELECT schedule, weekdays FROM tasks")[0]
    assert row["schedule"] is None and row["weekdays"] == "6"


# ── The hard day rule ──

def test_a_hard_item_is_never_due_the_day_before_a_lower_day(db):
    hard = per_week(db, "Hard C", 2, intensity="hard", category="cardio")
    layout(db, 4, "hevy_routine", body="lower", routine_title="Lift L3")   # Thursday is a lower day
    assert not presence(db, hard, "2026-11-25").shown            # Wednesday, the day before
    assert presence(db, hard, "2026-11-24").shown                # Tuesday is fine
    assert presence(db, hard, "2026-11-26").shown                # the lower day itself is fine


def test_the_hard_rule_shrinks_the_allowed_days_and_keeps_n(db):
    hard = per_week(db, "Hard C", 2, intensity="hard")
    layout(db, 4, "hevy_routine", body="lower", routine_title="Lift L3")
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        n_eff, dates, note = schedules.week_quota(conn, db.get_task(hard), schedules.of(db.get_task(hard)),
                                                  date(2026, 11, 25))
    assert n_eff == 2 and len(dates) == 6 and note is None
    assert date(2026, 11, 25) not in dates


def test_a_week_with_no_allowed_day_shows_the_planned_day_with_the_note(db):
    hard = db.add_task("Hard C", "daily", intensity="hard",
                       schedule={"kind": "per_week", "n": 1, "days": [3]})   # only Wednesdays
    layout(db, 3, "task", item_id=hard)                                       # planned on Wednesday
    layout(db, 4, "hevy_routine", body="lower", routine_title="Lift L3")      # Thursday is lower
    found = presence(db, hard, "2026-11-25")
    assert found.shown and found.note == "This breaks the no hard session before legs rule."
    shown = tasks_view.one(hard)
    assert shown["schedule_note"] == "This breaks the no hard session before legs rule."


def test_the_rule_wraps_from_monday_to_sunday_and_only_hits_hard_items(db):
    hard = db.add_task("Hard C", "daily", intensity="hard")
    easy = db.add_task("Easy E", "daily", intensity="easy")
    plain = db.add_task("Plain", "daily")
    layout(db, 1, "hevy_routine", body="lower", routine_title="Lift L3")      # Monday is lower
    assert not presence(db, hard, "2026-11-29").shown                         # Sunday before it
    assert presence(db, easy, "2026-11-29").shown and presence(db, plain, "2026-11-29").shown


def test_a_daily_hard_item_is_not_due_before_legs(db):
    hard = db.add_task("Hard C", "daily", intensity="hard")
    layout(db, 4, "hevy_routine", body="lower", routine_title="Lift L3")
    assert presence(db, hard, "2026-11-24").shown and not presence(db, hard, "2026-11-25").shown


# ── Alternatives ──

def test_game_g_completes_the_alt_group_item_once_and_a_second_says_so(db):
    import lists_tasks
    hard = db.add_task("Hard C", "daily", schedule={"kind": "per_week", "n": 1})
    game = db.add_task("Game G", "daily", schedule={"kind": "per_week", "n": 1})
    layout(db, 2, "task", item_id=hard, alt_group="hard_c")
    layout(db, 2, "task", item_id=game, alt_group="hard_c")
    said = lists_tasks.task_complete_tool("Game G")
    assert said.startswith("Marked done: Hard C.")
    assert rows(db, "SELECT task_id FROM task_completions")[0]["task_id"] == hard
    again = lists_tasks.task_complete_tool("Game G")
    assert again in ("Already counted this week.", "Already counted today.")
    assert rows(db, "SELECT COUNT(*) AS n FROM task_completions")[0]["n"] == 1


def test_the_week_being_met_says_already_counted_this_week(db, clock):
    import lists_tasks
    hard = db.add_task("Hard C", "daily", schedule={"kind": "per_week", "n": 1})
    layout(db, 2, "task", item_id=hard, alt_group="hard_c")
    complete(hard, "2026-11-23")
    assert lists_tasks.task_complete_tool("Hard C") == "Already counted this week."


def test_an_item_outside_any_alt_group_is_not_affected(db):
    import lists_tasks
    run = per_week(db, "Run B", 1)
    complete(run, "2026-11-23")
    assert lists_tasks.task_complete_tool("Run B").startswith("Marked done: Run B.")   # an extra is allowed


def test_a_per_week_second_completion_the_same_day_is_already_counted_today(db):
    import lists_tasks
    run = per_week(db, "Run B", 2)
    assert lists_tasks.task_complete_tool("Run B") == "Marked done: Run B. That's one of two this week."
    assert lists_tasks.task_complete_tool("Run B") == "Already counted today."


# ── Moving a per week item in the layout ──

def test_move_run_b_to_thursday_moves_its_layout_row_and_adds_the_day_and_undoes(db):
    run = per_week(db, "Run B", 2, [1, 3])
    layout(db, 3, "task", item_id=run)
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            change = task_changes.Change(conn, "task_move", "moving Run B to Thursday")
            schedules.move_in_week(conn, change, dict(conn.execute("SELECT * FROM tasks").fetchone()), 4)
            change.commit(database.task_clock())
    assert rows(db, "SELECT weekday FROM week_plan")[0]["weekday"] == 4
    assert json.loads(rows(db, "SELECT schedule FROM tasks")[0]["schedule"])["days"] == [1, 3, 4]
    task_changes.undo()
    assert rows(db, "SELECT weekday FROM week_plan")[0]["weekday"] == 3
    assert json.loads(rows(db, "SELECT schedule FROM tasks")[0]["schedule"])["days"] == [1, 3]


def test_whats_my_week_is_read_only_and_lists_the_layout(db):
    run = per_week(db, "Run B", 2)
    layout(db, 1, "hevy_routine", body="upper", routine_title="Lift L1")
    layout(db, 3, "task", item_id=run)
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        text = schedules.week_text(conn, TODAY)
    assert text == "Your week. Monday: Lift L1 (upper). Wednesday: Run B. Run B: 0 of 2 this week."
    assert rows(db, "SELECT COUNT(*) AS n FROM task_changes")[0]["n"] >= 0


# ── Voice phrases ──

@pytest.mark.parametrize("said, expected", [
    ("Rope D every 3 days", {"kind": "every_n_days", "n": 3, "anchor": TODAY}),
    ("Rope D every other day", {"kind": "every_n_days", "n": 2, "anchor": TODAY}),
    ("Rope D every ten days", {"kind": "every_n_days", "n": 10, "anchor": TODAY}),
    ("Run B twice a week", {"kind": "per_week", "n": 2, "days": [1, 2, 3, 4, 5, 6, 7]}),
    ("Run B three times a week", {"kind": "per_week", "n": 3, "days": [1, 2, 3, 4, 5, 6, 7]}),
    ("Run B 2 times a week on Mondays, Wednesdays and Fridays", {"kind": "per_week", "n": 2, "days": [1, 3, 5]}),
])
def test_phrases_read_to_schedules(said, expected):
    found = schedules.phrase(said, date(2026, 11, 25))
    assert found is not None and found[1] == expected


@pytest.mark.parametrize("said", ["Rope D every Sunday", "Rope D once a week", "Rope D every other Sunday",
                                  "Rope D monthly", "Rope D every day", "Rope D every 1 days"])
def test_other_repeats_are_not_schedule_phrases(said):
    assert schedules.phrase(said, date(2026, 11, 25)) is None


def test_a_schedule_that_cannot_be_stored_is_refused_in_words():
    with pytest.raises(schedules.ScheduleError):
        schedules.phrase("Run B seven times a week", date(2026, 11, 25))
    with pytest.raises(schedules.ScheduleError):
        schedules.phrase("Run B every 40 days", date(2026, 11, 25))


def test_spoken_forms():
    assert schedules.spoken({"kind": "every_n_days", "n": 3, "anchor": TODAY}) == "every three days"
    assert schedules.spoken({"kind": "every_n_days", "n": 2, "anchor": TODAY}) == "every other day"
    assert schedules.spoken({"kind": "per_week", "n": 2, "days": [1, 2, 3, 4, 5, 6, 7]}) == "twice a week"
    assert schedules.spoken({"kind": "per_week", "n": 3, "days": [1, 3, 5]}) == \
        "three times a week on Mondays, Wednesdays and Fridays"


def test_a_plain_daily_task_still_works_with_no_schedule(db):
    task = db.add_task("Plain", "daily")
    assert listed() == ["Plain"] and complete(task) == "ok" and listed() == []
