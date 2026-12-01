"""Daily steps from Oura (Amendment 1 of
docs/work/pause-schedules-coach-contract.md): the metric track, its title, the
self completion, the evening nudge, the goal and the read by voice, and the
weekly average. Offline: Oura is a fake (metrics.fetch), and the targets are
made up."""

import asyncio
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import database
import metrics
import pauses
import server
import task_changes
import tasks_view
import tracks
from task_intent import Intent
from test_task_intent import block, turn  # noqa: F401  (turn is a fixture)

# Wednesday Nov 25 2026, noon in New York.
NOON_UTC = datetime(2026, 11, 25, 17, 0, tzinfo=timezone.utc)
DAY = "2026-11-25"
TARGET = 6000


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    state = {"now": NOON_UTC}
    monkeypatch.setattr(database, "_utc_now", lambda: state["now"])
    return state


@pytest.fixture
def oura(monkeypatch):
    """The fake ring. reading is what Oura says next (a dict, None, or an
    exception to raise); calls counts the reads."""
    state = {"reading": None, "calls": 0}

    def fetch(day):
        state["calls"] += 1
        if isinstance(state["reading"], Exception):
            raise state["reading"]
        return state["reading"]
    monkeypatch.setattr(metrics, "fetch", fetch)
    return state


@pytest.fixture
def client(db):
    server.app.dependency_overrides[server.get_current_user] = lambda: "fake-actor"
    yield TestClient(server.app)
    server.app.dependency_overrides.clear()


def at(clock, iso_utc):
    clock["now"] = datetime.fromisoformat(iso_utc).replace(tzinfo=timezone.utc)


def evening(clock):
    """19:10 in New York on the 25th."""
    at(clock, "2026-11-26T00:10:00")


def rows(db, sql, *args):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


def say(turn, words, intent=None, draft=""):
    return asyncio.run(turn.run(words, [], intent=intent, draft=draft))


def make_steps(target=TARGET):
    with tracks.creating() as (conn, change):
        track_id = tracks.insert_steps(conn, change, name="steps", target=target)
    # The setup's own change row is not what these tests look at.
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("DELETE FROM task_changes")
    return track_id


def steps_task(db):
    return rows(db, "SELECT * FROM tasks WHERE track_id IS NOT NULL")[0]["id"]


def listed_title(db):
    """The title the Tasks list shows today for the steps task."""
    task_id = steps_task(db)
    today = tasks_view.overview()["days"][0]["tasks"]
    return next(t["title"] for t in today if t["id"] == task_id)


def reading(steps, hour=12, minute=0):
    return {"steps": steps, "as_of": datetime(2026, 11, 25, hour, minute)}


# ── The schema ──

def test_the_track_kind_is_widened_by_a_rebuild_that_keeps_every_row(tmp_path, monkeypatch):
    path = str(tmp_path / "at53.db")
    monkeypatch.setattr(database, "DB_PATH", path)
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= 53])
        database.init_db()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO tracks (id, name, kind, title, created_at) VALUES (7, 'show', 'simple', 'Show B', 't')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO tracks (name, kind, title, created_at) VALUES ('x', 'metric', 'Steps', 't')")
    database.init_db()
    database.init_db()
    with closing(sqlite3.connect(path)) as conn, conn:
        assert conn.execute("SELECT id, name, kind FROM tracks").fetchall() == [(7, "show", "simple")]
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert "tracks_active_name" in indexes
        conn.execute("INSERT INTO tracks (name, kind, title, created_at) VALUES ('steps', 'metric', 'Steps', 't')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO tracks (name, kind, title, created_at) VALUES ('x', 'monthly', 'Steps', 't')")
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)


# ── The title ──

def test_the_title_has_no_reading_until_oura_says_one(db, oura):
    make_steps()
    assert listed_title(db) == "Steps: no reading yet"
    oura["reading"] = reading(4200)
    metrics.refresh(force=True)
    assert listed_title(db) == "Steps: 4,200 of 6,000"


def test_the_task_is_daily_category_other_and_not_cardio(db):
    make_steps()
    [task] = rows(db, "SELECT * FROM tasks WHERE track_id IS NOT NULL")
    assert task["recurrence"] == "daily" and task["category"] == "other"
    assert rows(db, "SELECT category FROM tracks")[0]["category"] == "other"


def test_oura_is_asked_once_in_fifteen_minutes(db, oura, clock):
    make_steps()
    oura["reading"] = reading(1000)
    metrics.refresh()
    metrics.refresh()
    assert oura["calls"] == 1
    at(clock, "2026-11-25T17:16:00")
    metrics.refresh()
    assert oura["calls"] == 2


def test_oura_failing_keeps_the_last_value(db, oura, clock):
    make_steps()
    oura["reading"] = reading(3300)
    metrics.refresh()
    at(clock, "2026-11-25T17:20:00")
    oura["reading"] = RuntimeError("ring unreachable")
    metrics.refresh()
    assert oura["calls"] == 2
    assert listed_title(db) == "Steps: 3,300 of 6,000"
    # A failed attempt counts for the cache, so a dead ring is not asked at every list build.
    metrics.refresh()
    assert oura["calls"] == 2


def test_a_first_failure_leaves_no_reading_yet(db, oura):
    make_steps()
    oura["reading"] = RuntimeError("ring unreachable")
    assert listed_title(db) == "Steps: no reading yet"


# ── It completes itself ──

def test_it_completes_itself_at_the_target_once_with_a_log_row_and_no_undo_entry(db, oura, clock):
    make_steps()
    task_id = steps_task(db)
    oura["reading"] = reading(5999)
    metrics.refresh()
    assert rows(db, "SELECT * FROM task_completions") == []
    oura["reading"] = reading(6000)
    at(clock, "2026-11-25T17:20:00")
    metrics.refresh()
    assert [(r["task_id"], r["date"]) for r in rows(db, "SELECT * FROM task_completions")] == [(task_id, DAY)]
    [entry] = rows(db, "SELECT * FROM track_log")
    assert entry["label"] == "Steps: 6,000 of 6,000" and entry["item"] == 6000 and entry["day"] == DAY
    assert rows(db, "SELECT * FROM task_changes") == []
    # Reaching it again the same day writes nothing.
    oura["reading"] = reading(9000)
    at(clock, "2026-11-25T17:40:00")
    metrics.refresh()
    assert len(rows(db, "SELECT * FROM task_completions")) == 1
    assert len(rows(db, "SELECT * FROM track_log")) == 1
    assert listed_title(db) == "Steps: 6,000 of 6,000"          # the done day shows the logged reading
    assert tasks_view.overview()["days"][0]["tasks"][0]["status"] == "done"


def test_a_skipped_or_paused_day_does_not_complete_itself(db, oura):
    make_steps()
    task_id = steps_task(db)
    oura["reading"] = reading(8000)
    assert database.skip_task_if_due(task_id, DAY) == "ok"
    metrics.refresh()
    assert rows(db, "SELECT * FROM task_completions") == []


def test_a_paused_track_is_not_read_or_completed(db, oura):
    track_id = make_steps()
    pauses.start("track", track_id, resume_day="2026-11-28")
    oura["reading"] = reading(8000)
    metrics.refresh()
    assert oura["calls"] == 0 and rows(db, "SELECT * FROM task_completions") == []


def test_a_paused_main_task_does_not_complete_itself(db, oura):
    # Review, Nov 30 2026: the task's own pause counts, not only the track's.
    track_id = make_steps()
    task_id = steps_task(db)
    pauses.start("task", task_id, resume_day="2026-11-28")
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("INSERT INTO metric_readings (track_id, day, value, as_of, fetched_at, attempted_at) "
                     "VALUES (?, ?, 8000, ?, ?, ?)", (track_id, DAY, "2026-11-25T12:00:00",
                                                     "2026-11-25T12:00:00", "2026-11-25T12:00:00"))
    assert metrics.complete_if_met(track_id, DAY) is False
    assert rows(db, "SELECT * FROM task_completions") == []


# ── Manual complete ──

def test_a_manual_complete_is_409_metric_and_writes_nothing(db, oura, client):
    make_steps()
    task_id = steps_task(db)
    response = client.post(f"/tasks/{task_id}/complete", json={"day": DAY})
    assert response.status_code == 409
    assert response.json()["detail"] == "This one checks itself from your Oura ring."
    assert "metric" in response.text
    assert rows(db, "SELECT * FROM task_completions") == [] and rows(db, "SELECT * FROM task_changes") == []


def test_a_manual_reopen_is_refused_too(db, oura, client):
    make_steps()
    oura["reading"] = reading(7000)
    metrics.refresh()
    task_id = steps_task(db)
    assert client.post(f"/tasks/{task_id}/reopen", json={"day": DAY}).status_code == 409
    assert len(rows(db, "SELECT * FROM task_completions")) == 1


def test_a_voice_complete_is_refused_with_the_same_words(turn, db, oura):
    make_steps()
    result = asyncio.run(turn.run("I did steps", [block("task_complete", {"task": "steps"})],
                                  intent=Intent("task_complete", "steps")))
    assert result.text == "Nothing was changed. This one checks itself from your Oura ring."
    assert rows(db, "SELECT * FROM task_completions") == []


# ── The evening nudge ──

def test_the_nudge_under_75_percent_names_the_sync_time_and_goes_once(db, oura, clock):
    make_steps(8000)
    evening(clock)
    oura["reading"] = reading(5200, 18, 40)
    text = metrics.nudge_text()
    assert text == ("You're at 5,200 of 8,000 steps as of 6:40 PM. A 20 minute walk would close most of it.")
    metrics.mark_nudge()
    assert metrics.nudge_text() is None
    assert rows(db, "SELECT kind, day FROM metric_notices") == [{"kind": "steps_nudge", "day": DAY}]


def test_no_nudge_at_75_percent_or_before_seven(db, oura, clock):
    make_steps(8000)
    oura["reading"] = reading(6000, 18, 40)
    evening(clock)
    assert metrics.nudge_text() is None                        # exactly 75%
    oura["reading"] = reading(100, 11, 40)
    at(clock, "2026-11-25T23:30:00")                           # 18:30
    assert metrics.nudge_text() is None


def test_the_nudge_is_skipped_after_cardio_and_after_a_run_or_game_workout(db, oura, clock):
    make_steps(8000)
    evening(clock)
    oura["reading"] = reading(1000, 18, 40)
    cardio = db.add_task("Hard C", "daily")
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE tasks SET category = 'cardio' WHERE id = ?", (cardio,))
    assert metrics.nudge_text() is not None
    db.complete_task(cardio, day=DAY)
    assert metrics.nudge_text() is None
    # A workout item planned as a run.
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("DELETE FROM task_completions")
        conn.execute("UPDATE tasks SET category = 'workout', text = 'Run B' WHERE id = ?", (cardio,))
    assert metrics.nudge_text() is not None
    db.complete_task(cardio, day=DAY)
    assert metrics.nudge_text() is None
    # A workout that is not a run or a game does not skip it.
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE tasks SET text = 'Lift L1' WHERE id = ?", (cardio,))
    assert metrics.nudge_text() is not None


def test_the_nudge_is_skipped_on_a_paused_day(db, oura, clock):
    track_id = make_steps(8000)
    pauses.start("track", track_id, resume_day="2026-11-28")
    evening(clock)
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("INSERT INTO metric_readings (track_id, day, value, as_of, fetched_at, attempted_at) "
                     "VALUES (?, ?, 1000, ?, ?, ?)", (track_id, DAY, "2026-11-25T18:40:00",
                                                       "2026-11-25T19:09:00", "2026-11-25T19:09:00"))
    assert metrics.nudge_text() is None


def test_a_stale_reading_says_the_sync_time_once_instead(db, oura, clock):
    make_steps(8000)
    evening(clock)
    oura["reading"] = reading(1000, 15, 0)                     # 4 hours 10 minutes old
    text = metrics.nudge_text()
    assert text == "Your ring hasn't synced since 3:00 PM."
    metrics.mark_nudge()
    assert metrics.nudge_text() is None


def test_a_reading_with_no_sync_time_gets_no_nudge(db, oura, clock):
    make_steps(8000)
    evening(clock)
    oura["reading"] = {"steps": 1000, "as_of": None}
    assert metrics.nudge_text() is None


def test_the_first_reply_after_seven_says_it_and_marks_it_when_delivered(turn, db, oura, clock):
    make_steps(8000)
    evening(clock)
    oura["reading"] = reading(5200, 18, 40)
    first = say(turn, "how is the weather", Intent("no_change"), draft="It is sunny.")
    assert first.text.endswith("You're at 5,200 of 8,000 steps as of 6:40 PM. A 20 minute walk would close most of it.")
    assert any("20 minute walk" in line for line in turn.audio)
    again = say(turn, "how is the weather", Intent("no_change"), draft="It is sunny.")
    assert "20 minute walk" not in again.text


def test_the_timer_pushes_it_at_seven_once_and_only_when_a_phone_took_it(db, oura, clock):
    make_steps(8000)
    evening(clock)
    oura["reading"] = reading(5200, 18, 40)
    sent = []

    def notify(title, body, **kwargs):
        sent.append(body)
        return 0 if len(sent) == 1 else 1
    now = datetime(2026, 11, 25, 19, 10)
    metrics.daily(now, notify)
    metrics.daily(now, notify)
    metrics.daily(now, notify)
    assert len(sent) == 2 and sent[1].startswith("You're at 5,200 of 8,000 steps as of 6:40 PM")


def test_a_reply_racing_the_push_never_says_the_nudge_twice(turn, db, oura, clock, monkeypatch):
    # Review, Nov 30 2026: the nudge is claimed before it is delivered. The
    # reply read it before the push claimed and sent it; the reply's own
    # claim then fails and it says nothing.
    make_steps(8000)
    evening(clock)
    oura["reading"] = reading(5200, 18, 40)
    read_before = metrics.nudge_text()
    sent = []
    metrics.daily(datetime(2026, 11, 25, 19, 10), lambda title, body, **kw: sent.append(body) or 1)
    monkeypatch.setattr(metrics, "nudge_text", lambda now=None: read_before)
    reply = say(turn, "how is the weather", Intent("no_change"), draft="It is sunny.")
    assert len(sent) == 1
    assert "20 minute walk" not in reply.text


@pytest.mark.parametrize("failure", [asyncio.CancelledError, RuntimeError])
def test_a_nudge_cut_by_a_cancel_or_an_error_is_given_back_and_pushed_later(turn, db, oura, clock,
                                                                           monkeypatch, failure):
    # Second review, Nov 30 2026 (N-S1): the claim was only given back on the
    # cancelled flag, so a cancel arriving as CancelledError, or an error in
    # saying it, left the row and the 19:00 push then skipped the nudge.
    import brain
    make_steps(8000)
    evening(clock)
    oura["reading"] = reading(5200, 18, 40)
    real_say = brain._say

    async def say_or_fail(text, channel, device):
        if "20 minute walk" in text:
            raise failure()
        return await real_say(text, channel, device)
    monkeypatch.setattr(brain, "_say", say_or_fail)
    with pytest.raises(BaseException):
        say(turn, "how is the weather", Intent("no_change"), draft="It is sunny.")
    assert rows(db, "SELECT * FROM metric_notices") == []
    sent = []
    metrics.daily(datetime(2026, 11, 25, 19, 10), lambda title, body, **kw: sent.append(body) or 1)
    assert len(sent) == 1


def test_a_heads_up_cut_by_an_error_is_given_back(turn, db, clock, monkeypatch):
    import brain
    task = db.add_task("Skill A", "daily")
    pause = pauses.start("task", task, resume_day="2026-11-27")
    at(clock, "2026-11-27T14:00:00")
    real_say = brain._say

    async def say_or_fail(text, channel, device):
        if text.startswith("Back on your list"):
            raise RuntimeError("speaker gone")
        return await real_say(text, channel, device)
    monkeypatch.setattr(brain, "_say", say_or_fail)
    with pytest.raises(BaseException):
        say(turn, "how is the weather", Intent("no_change"), draft="It is sunny.")
    assert rows(db, "SELECT * FROM pause_notices WHERE pause_id = ?", pause["id"]) == []


def test_a_check_in_claimed_by_another_reply_is_not_said_again(db):
    task = db.add_task("Skill A", "daily")
    pause = pauses.start("task", task, resume_day="2026-12-09")
    assert pauses.claim_notice([pause["id"]], "check_in") == [pause["id"]]
    assert pauses.claim_notice([pause["id"]], "check_in") == []
    pauses.release_notice([pause["id"]], "check_in")
    assert pauses.claim_notice([pause["id"]], "check_in") == [pause["id"]]


# ── The goal and the read by voice ──

def test_set_my_step_goal_changes_the_target_and_undo_restores_it(turn, db, oura):
    track_id = make_steps()
    result = say(turn, "set my step goal to 9,000", Intent("steps_goal_set"))
    assert result.text == "Your step goal is now 9,000."
    assert metrics.target_of(_track(db, track_id)) == 9000
    assert rows(db, "SELECT kind, undoable FROM task_changes ORDER BY id DESC")[0] == {
        "kind": "steps_goal", "undoable": 1}
    assert say(turn, "undo that", Intent("task_undo")).text.startswith("Undid")
    assert metrics.target_of(_track(db, track_id)) == TARGET


def _track(db, track_id):
    import json
    [row] = rows(db, "SELECT * FROM tracks WHERE id = ?", track_id)
    row["state"] = json.loads(row["state"])
    return row


@pytest.mark.parametrize("words", ["set my step goal to 500", "set my step goal to 60,000",
                                   "set my step goal to a lot"])
def test_a_goal_out_of_range_or_unreadable_writes_nothing(turn, db, oura, words):
    track_id = make_steps()
    result = say(turn, words, Intent("steps_goal_set"))
    assert result.text.startswith("Nothing was changed.")
    assert metrics.target_of(_track(db, track_id)) == TARGET and rows(db, "SELECT * FROM task_changes") == []


def test_the_bounds_are_inclusive(turn, db, oura):
    track_id = make_steps()
    assert say(turn, "set my step goal to 1,000", Intent("steps_goal_set")).text == "Your step goal is now 1,000."
    assert say(turn, "set my step goal to 50000", Intent("steps_goal_set")).text == "Your step goal is now 50,000."
    assert metrics.target_of(_track(db, track_id)) == 50000


def test_how_many_steps_today_is_a_read_with_the_sync_time(turn, db, oura):
    make_steps(8000)
    oura["reading"] = reading(5200, 11, 40)
    result = say(turn, "how many steps today", Intent("no_change"))
    assert result.text == "You're at 5,200 of 8,000 steps as of 11:40 AM."
    assert rows(db, "SELECT * FROM task_changes") == []


def test_how_many_steps_with_no_reading_says_so(turn, db, oura):
    make_steps(8000)
    assert say(turn, "how many steps today", Intent("no_change")).text == \
        "I don't have a step reading from your ring yet today."


def test_pause_steps_is_an_ordinary_pause_and_a_paused_task_gets_409_paused(turn, db, oura, client):
    make_steps()
    result = say(turn, "pause steps for 3 days", Intent("pause_set", "steps", "for 3 days"))
    assert result.text.startswith("Paused")
    task_id = steps_task(db)
    response = client.post(f"/tasks/{task_id}/complete", json={"day": DAY})
    assert response.status_code == 409 and "paused" in response.text


# ── The weekly read ──

def test_whats_my_week_adds_the_daily_average_of_the_last_seven_readings(turn, db, oura):
    track_id = make_steps()
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        for n, steps in enumerate([5000, 6000, 7000, 8000, 9000, 10000, 11000, 99999], start=1):
            day = f"2026-11-{n + 10:02d}"
            conn.execute("INSERT INTO metric_readings (track_id, day, value, attempted_at) VALUES (?, ?, ?, 't')",
                         (track_id, day, steps))
        # Newer than today: never counted.
        conn.execute("INSERT INTO metric_readings (track_id, day, value, attempted_at) VALUES (?, '2026-12-30', 1, 't')",
                     (track_id,))
    result = say(turn, "what's my week", Intent("no_change"))
    # The seven newest on or before today: 6,000 to 11,000 and 99,999 -> 7 values.
    expected = round((6000 + 7000 + 8000 + 9000 + 10000 + 11000 + 99999) / 7)
    assert f"Steps: averaging {expected:,} a day over your last 7 readings" in result.text


def test_the_weekly_read_without_readings_is_unchanged(turn, db, oura):
    make_steps()
    assert say(turn, "what's my week", Intent("no_change")).text == "Nothing is planned for your week."
