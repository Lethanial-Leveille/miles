"""Pause, resume and the flexible schedules by voice and chat, the short voice
list, and the heads up and check in around a reply (piece A of
docs/work/pause-schedules-coach-contract.md). Offline, with a fake model and
fake items only (Skill A, Run B, Rope D, Show B, Lift L1)."""

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone

import pytest

import database
import pause_intent
import pauses
import task_changes
import task_intent
from task_intent import Intent
from test_task_intent import block, turn  # noqa: F401  (turn is a fixture)

# Wednesday Nov 25 2026, noon in New York. The task day is the 25th.
NOON_UTC = datetime(2026, 11, 25, 17, 0, tzinfo=timezone.utc)
TODAY = date(2026, 11, 25)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    state = {"now": NOON_UTC}
    monkeypatch.setattr(database, "_utc_now", lambda: state["now"])
    monkeypatch.setattr(pause_intent, "_WHEN", {})
    return state


def at(clock, iso_utc):
    clock["now"] = datetime.fromisoformat(iso_utc).replace(tzinfo=timezone.utc)


def say(turn, words, intent=None, blocks=(), draft=""):
    return asyncio.run(turn.run(words, list(blocks), intent=intent, draft=draft))


def rows(db, sql, *args):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


# ── pause ──

def test_a_pause_extension_waits_only_in_its_own_conversation(db):
    # Review, Nov 30 2026: "Until when?" after a check in is kept per conversation.
    import threading
    from types import SimpleNamespace

    import pending_action
    task = db.add_task("Skill A", "daily")
    pause = pauses.start("task", task, resume_day="2026-12-09")
    first, second = ("pi", "voice", None, 1.0), ("app", "text", "fake-actor", "c2")
    with pending_action.committed_turn(first, "hokage", "x", threading.Event()):
        pause_intent._WHEN[pending_action.conversation_key()] = (pause["id"], __import__("time").monotonic())
    answer = SimpleNamespace(question="Until when?", answer="two weeks", earlier="")
    with pending_action.committed_turn(second, "hokage", "x", threading.Event()):
        verdict = pause_intent.answer(answer, TODAY)
    assert verdict is None or verdict.kind != "act"
    with pending_action.committed_turn(first, "hokage", "x", threading.Event()):
        verdict = pause_intent.answer(answer, TODAY)
    assert verdict.kind == "act" and verdict.gate.plan["pause_id"] == pause["id"]


def test_pause_for_two_weeks_names_the_day(turn, db):
    task = db.add_task("Skill A", "daily")
    result = say(turn, "pause Skill A for two weeks", Intent("pause_set", "Skill A", "for two weeks"))
    assert result.text == "Paused Skill A. It's back on Wednesday, December 9."
    [row] = rows(db, "SELECT * FROM pauses")
    assert (row["target_kind"], row["target_id"], row["start_day"], row["resume_day"]) == (
        "task", task, "2026-11-25", "2026-12-09")


def test_pause_for_n_days_and_a_week(turn, db):
    db.add_task("Skill A", "daily")
    db.add_task("Run B", "daily")
    assert say(turn, "pause Skill A for 3 days", Intent("pause_set", "Skill A", "for 3 days")).text == \
        "Paused Skill A. It's back on Saturday, November 28."
    assert say(turn, "pause Run B for a week", Intent("pause_set", "Run B", "for a week")).text == \
        "Paused Run B. It's back on Wednesday, December 2."


def test_pause_until_a_date_is_through_it_and_back_the_day_after(turn, db):
    db.add_task("Skill A", "daily")
    result = say(turn, "pause Skill A until Friday", Intent("pause_set", "Skill A", "until Friday"))
    assert result.text == "Paused Skill A through Friday. It's back Saturday."
    assert rows(db, "SELECT resume_day FROM pauses")[0]["resume_day"] == "2026-11-28"


def test_pause_with_no_length_asks_and_writes_nothing_then_the_answer_pauses(turn, db):
    db.add_task("Skill A", "daily")
    asked = say(turn, "pause Skill A", Intent("pause_set", "Skill A"))
    assert asked.text == "Nothing was changed. Until when?" and rows(db, "SELECT * FROM pauses") == []
    answered = say(turn, "until Friday")
    assert answered.text == "Paused Skill A through Friday. It's back Saturday."
    assert rows(db, "SELECT resume_day FROM pauses")[0]["resume_day"] == "2026-11-28"


def test_the_answer_can_be_a_length(turn, db):
    db.add_task("Skill A", "daily")
    say(turn, "pause Skill A", Intent("pause_set", "Skill A"))
    assert say(turn, "two weeks").text == "Paused Skill A. It's back on Wednesday, December 9."


@pytest.mark.parametrize("words, why", [
    ("pause Skill A for 400 days", "more than a year"),
    ("pause Skill A until November 20", "passed"),
])
def test_a_past_date_and_a_date_too_far_ahead_are_refused_with_nothing_changed(turn, db, words, why):
    db.add_task("Skill A", "daily")
    result = say(turn, words, Intent("pause_set", "Skill A", words.removeprefix("pause Skill A ")))
    assert result.text.startswith("Nothing was changed.") and why in result.text
    assert rows(db, "SELECT * FROM pauses") == []


def test_an_already_paused_item_says_until_when_and_until_changes_it_and_undo_restores(turn, db):
    db.add_task("Skill A", "daily")
    say(turn, "pause Skill A for 3 days", Intent("pause_set", "Skill A", "for 3 days"))
    again = say(turn, "pause Skill A for a week", Intent("pause_set", "Skill A", "for a week"))
    assert again.text == ("Nothing was changed. Skill A is already paused until Saturday. "
                          "Say 'pause Skill A until …' to change it.")
    changed = say(turn, "pause Skill A until Sunday", Intent("pause_set", "Skill A", "until Sunday"))
    assert changed.text == "Changed the pause on Skill A. It's back on Monday, November 30."
    assert rows(db, "SELECT resume_day FROM pauses")[0]["resume_day"] == "2026-11-30"
    assert say(turn, "undo that", Intent("task_undo")).text.startswith("Undid")
    assert rows(db, "SELECT resume_day FROM pauses")[0]["resume_day"] == "2026-11-28"


def test_a_pause_by_voice_is_in_the_change_log_and_undone_by_undo(turn, db):
    db.add_task("Skill A", "daily")
    say(turn, "pause Skill A for two weeks", Intent("pause_set", "Skill A", "for two weeks"))
    last = rows(db, "SELECT * FROM task_changes ORDER BY id DESC")[0]
    assert last["kind"] == "pause" and last["undoable"] == 1 and last["origin"] in ("voice", "chat")
    say(turn, "undo that", Intent("task_undo"))
    assert rows(db, "SELECT * FROM pauses") == []


def test_the_model_misreading_a_pause_as_a_stop_does_not_archive_it(turn, db):
    task = db.add_task("Skill A", "daily")
    result = say(turn, "pause Skill A for two weeks", Intent("task_archive", "Skill A"))
    assert result.text.startswith("Paused Skill A.")
    assert db.get_task(task)["archived_at"] is None


def test_pausing_music_is_not_a_pause_of_a_task():
    assert task_intent.pause_intent.precedence("pause the music") is None
    assert task_intent.pause_intent.precedence("pause Skill A for two weeks") == "pause_set"
    assert task_intent.pause_intent.precedence("resume Skill A") == "pause_resume"


def test_stray_timing_on_a_pause_writes_nothing(turn, db):
    db.add_task("Skill A", "daily")
    result = say(turn, "pause Skill A for two weeks at 5 pm", Intent("pause_set", "Skill A", "for two weeks"))
    assert result.text.startswith("Nothing was changed. I can't set") and rows(db, "SELECT * FROM pauses") == []


def test_an_unknown_item_and_a_one_time_task_are_refused(turn, db):
    db.add_task("Call the bank", scheduled_for="2026-11-25")
    unknown = say(turn, "pause Gizmo for a week", Intent("pause_set", "Gizmo", "for a week"))
    assert unknown.text.startswith("Nothing was changed.") and "Gizmo" in unknown.text
    once = say(turn, "pause Call the bank for a week", Intent("pause_set", "Call the bank", "for a week"))
    assert once.text.startswith("Nothing was changed.") and rows(db, "SELECT * FROM pauses") == []


def test_a_track_and_a_task_with_the_same_name_ask_which_one(turn, db):
    import tracks
    db.add_task("Show B", "daily")
    with tracks.creating() as (conn, change):
        tracks.insert_track(conn, change, kind="simple", name="Show B", title="Watch Show B")
    result = say(turn, "pause Show B for a week", Intent("pause_set", "Show B", "for a week"))
    assert result.text.startswith("Nothing was changed. Do you mean the task Show B or the track Show B?")
    assert rows(db, "SELECT * FROM pauses") == []


def test_pausing_a_track_pauses_it_by_its_name(turn, db):
    import tracks
    with tracks.creating() as (conn, change):
        track_id = tracks.insert_track(conn, change, kind="simple", name="Show C", title="Watch Show C")
    result = say(turn, "pause Show C for a week", Intent("pause_set", "Show C", "for a week"))
    assert result.text == "Paused Show C. It's back on Wednesday, December 2."
    assert rows(db, "SELECT target_kind, target_id FROM pauses") == [{"target_kind": "track", "target_id": track_id}]


def test_pause_workouts_and_resume_workouts_act_on_the_group(turn, db):
    db.add_task("Lift L1", "daily", category="workout")
    db.add_task("Read C", "daily", category="reading")
    result = say(turn, "pause workouts for two weeks", Intent("pause_set", "workouts", "for two weeks"))
    assert result.text == "Paused your workouts. It's back on Wednesday, December 9."
    assert rows(db, "SELECT target_kind, group_name FROM pauses") == [{"target_kind": "group",
                                                                      "group_name": "workouts"}]
    assert [r[1] for r in database.tasks_today()] == ["Read C"]
    back = say(turn, "resume workouts", Intent("pause_resume", "workouts"))
    assert back.text == "Resumed your workouts. They're back on your list today."
    assert [r[1] for r in database.tasks_today()] == ["Lift L1", "Read C"]


# ── resume ──

def test_resume_ends_the_pause_today(turn, db):
    db.add_task("Skill A", "daily")
    say(turn, "pause Skill A for two weeks", Intent("pause_set", "Skill A", "for two weeks"))
    result = say(turn, "resume Skill A", Intent("pause_resume", "Skill A"))
    assert result.text == "Resumed Skill A. It's back on your list today."
    assert [r[1] for r in database.tasks_today()] == ["Skill A"]


def test_resume_of_an_item_that_is_not_paused_says_so(turn, db):
    db.add_task("Skill A", "daily")
    result = say(turn, "resume Skill A", Intent("pause_resume", "Skill A"))
    assert result.text == "Nothing was changed. Skill A isn't paused."
    assert say(turn, "resume workouts", Intent("pause_resume", "workouts")).text == \
        "Nothing was changed. Your workouts aren't paused."


def test_a_resume_with_an_action_is_routed_to_its_approval(turn, db):
    db.add_task("Skill A", "daily")
    made = say(turn, "pause Skill A for two weeks", Intent("pause_set", "Skill A", "for two weeks"))
    assert made.text.startswith("Paused")
    route = lambda pause_id: {"approval_id": 3}  # noqa: E731
    pauses.RESUME_ROUTES.append(route)
    try:
        result = say(turn, "resume Skill A", Intent("pause_resume", "Skill A"))
    finally:
        pauses.RESUME_ROUTES.remove(route)     # piece C's own route stays registered
    assert result.text == "I've put the change in Nova for you to approve."
    assert rows(db, "SELECT resumed_at FROM pauses")[0]["resumed_at"] is None


def test_complete_and_skip_of_a_paused_item_are_refused_by_name(turn, db):
    task = db.add_task("Skill A", "daily")
    say(turn, "pause Skill A for two weeks", Intent("pause_set", "Skill A", "for two weeks"))
    done = say(turn, "I did Skill A", Intent("task_complete", "Skill A"))
    assert done.text == "Nothing was changed. Skill A is paused. Say 'resume Skill A' first."
    assert rows(db, "SELECT * FROM task_completions") == [] and db.get_task(task)["archived_at"] is None
    skipped = say(turn, "skip Skill A today", Intent("task_skip_today", "Skill A"))
    assert skipped.text.startswith("Nothing was changed.") and "paused" in skipped.text


# ── The reads ──

def test_whats_paused_is_a_read_only_code_answer(turn, db):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-12-01")
    result = say(turn, "what's paused", Intent("no_change"))
    assert result.text == "Paused: Skill A, back Tuesday."
    assert say(turn, "What is paused?", Intent("no_change")).text == "Paused: Skill A, back Tuesday."
    before = len(rows(db, "SELECT * FROM task_changes"))
    say(turn, "what's paused", Intent("no_change"))
    assert len(rows(db, "SELECT * FROM task_changes")) == before


def test_nothing_paused(turn, db):
    assert say(turn, "what's paused", Intent("no_change")).text == "Nothing is paused."


def test_whats_my_week_is_read_only(turn, db):
    assert say(turn, "what's my week", Intent("no_change")).text == "Nothing is planned for your week."


# ── The short voice list ──

def _list(turn, db, names, channel="voice"):
    for name in names:
        db.add_task(name, scheduled_for="2026-11-25")
    return asyncio.run(turn.run("what's on my list", [], intent=Intent("no_change"), channel=channel)).text


def test_voice_list_for_none(turn, db):
    assert _list(turn, db, []) == "Nothing left today."


@pytest.mark.parametrize("names, said", [
    (["Call A"], "One left today: Call A."),
    (["Call A", "Call B"], "Two left today: Call A and Call B."),
    (["Call A", "Call B", "Call C"], "Three left today: Call A, Call B, and Call C."),
])
def test_voice_list_names_one_to_three_in_full(turn, db, names, said):
    assert _list(turn, db, names) == said


def test_voice_list_for_more_than_three_names_three_and_counts_the_rest(turn, db):
    names = [f"Call {c}" for c in "ABCDEFG"]
    assert _list(turn, db, names) == "Seven left today: Call A, Call B, Call C, and four more."


def test_the_voice_list_counts_only_pending_items(turn, db):
    done = db.add_task("Call A", scheduled_for="2026-11-25")
    db.complete_task(done)
    assert _list(turn, db, ["Call B", "Call C", "Call D", "Call E"]) == \
        "Four left today: Call B, Call C, Call D, and one more."


def test_the_text_channel_keeps_the_full_list(turn, db):
    names = [f"Call {c}" for c in "ABCDEFG"]
    said = _list(turn, db, names, channel="text")
    assert said == "Still to do today: " + ", ".join(names) + "."


# ── Schedules by voice ──

def _tasks(db):
    return rows(db, "SELECT text, schedule, weekdays, recurrence FROM tasks")


@pytest.mark.parametrize("words, timing, said, schedule", [
    ("add Rope D every 3 days", "every 3 days", "Added the repeating task: Rope D, every three days.",
     {"kind": "every_n_days", "n": 3, "anchor": "2026-11-25"}),
    ("add Rope D every other day", "every other day", "Added the repeating task: Rope D, every other day.",
     {"kind": "every_n_days", "n": 2, "anchor": "2026-11-25"}),
    ("add Rope D twice a week", "twice a week", "Added the repeating task: Rope D, twice a week.",
     {"kind": "per_week", "n": 2, "days": [1, 2, 3, 4, 5, 6, 7]}),
    ("add Rope D three times a week", "three times a week", "Added the repeating task: Rope D, three times a week.",
     {"kind": "per_week", "n": 3, "days": [1, 2, 3, 4, 5, 6, 7]}),
    ("add Rope D 2 times a week on Mondays, Wednesdays and Fridays", "2 times a week on Mondays, Wednesdays and Fridays",
     "Added the repeating task: Rope D, twice a week on Mondays, Wednesdays and Fridays.",
     {"kind": "per_week", "n": 2, "days": [1, 3, 5]}),
])
def test_adding_a_task_on_a_flexible_schedule(turn, db, words, timing, said, schedule):
    result = say(turn, words, Intent("task_add", "Rope D", timing))
    assert result.text == said
    [row] = _tasks(db)
    assert json.loads(row["schedule"]) == schedule and row["recurrence"] == "daily"


def test_the_model_cannot_swap_the_schedule_it_was_validated_for(turn, db):
    result = say(turn, "add Rope D every 3 days", Intent("task_add", "Rope D", "every 3 days"),
                 blocks=[block("task_add", {"task": "Rope D", "recurrence": "daily",
                                            "schedule": {"kind": "every_n_days", "n": 9, "anchor": "2026-11-25"}})])
    [row] = _tasks(db)
    assert json.loads(row["schedule"])["n"] == 3 and result.text.startswith("Added")


@pytest.mark.parametrize("words, timing", [
    ("add Rope D every other Sunday", "every other Sunday"),
    ("add Rope D monthly", "monthly"),
    ("add Rope D seven times a week", "seven times a week"),
    ("add Rope D every 40 days", "every 40 days"),
])
def test_what_is_not_supported_still_asks_and_writes_nothing(turn, db, words, timing):
    result = say(turn, words, Intent("task_add", "Rope D", timing))
    assert result.text.startswith("Nothing was changed.")
    assert _tasks(db) == []


def test_a_stray_start_day_with_a_schedule_writes_nothing(turn, db):
    result = say(turn, "add Rope D twice a week starting Monday", Intent("task_add", "Rope D", "twice a week"))
    assert result.text.startswith("Nothing was changed.") and _tasks(db) == []


def test_make_an_item_every_other_day_and_three_times_a_week(turn, db):
    db.add_task("Run B", "daily")
    first = say(turn, "make Run B every other day", Intent("task_repeat_edit", "Run B", "every other day"),
                blocks=[block("task_repeat_edit", {"task": "Run B", "schedule": {
                    "kind": "every_n_days", "n": 2, "anchor": "2026-11-25"}})])
    assert first.text == "Run B now repeats every other day."
    assert json.loads(_tasks(db)[0]["schedule"])["kind"] == "every_n_days"
    second = say(turn, "make Run B three times a week", Intent("task_repeat_edit", "Run B", "three times a week"),
                 blocks=[block("task_repeat_edit", {"task": "Run B", "schedule": {
                     "kind": "per_week", "n": 3, "days": [1, 2, 3, 4, 5, 6, 7]}})])
    assert second.text == "Run B now repeats three times a week."
    assert json.loads(_tasks(db)[0]["schedule"])["n"] == 3
    task_changes.undo()
    assert json.loads(_tasks(db)[0]["schedule"])["kind"] == "every_n_days"


def test_making_it_every_sunday_the_old_way_clears_the_stored_schedule(turn, db):
    db.add_task("Run B", "daily", schedule={"kind": "per_week", "n": 2})
    result = say(turn, "make Run B every Sunday", Intent("task_repeat_edit", "Run B", "every Sunday"),
                 blocks=[block("task_repeat_edit", {"task": "Run B", "weekdays": [7]})])
    assert result.text == "Run B now repeats every Sunday."
    row = _tasks(db)[0]
    assert row["schedule"] is None and row["weekdays"] == "7"


def test_move_run_b_to_thursday_moves_its_layout_row_and_adds_the_day(turn, db):
    task = db.add_task("Run B", "daily", schedule={"kind": "per_week", "n": 2, "days": [1, 3, 5]})
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("INSERT INTO week_plan (weekday, position, item_kind, item_id) VALUES (3, 1, 'task', ?)",
                     (task,))
    result = say(turn, "move Run B to Thursday", Intent("task_move", "Run B", "", False, "Thursday"),
                 blocks=[block("task_move", {"task": "Run B", "to": "Thursday"})])
    assert result.text == "Moved Run B to Thursday."
    assert rows(db, "SELECT weekday FROM week_plan")[0]["weekday"] == 4
    assert json.loads(_tasks(db)[0]["schedule"])["days"] == [1, 3, 4, 5]
    say(turn, "undo that", Intent("task_undo"))
    assert rows(db, "SELECT weekday FROM week_plan")[0]["weekday"] == 3
    assert json.loads(_tasks(db)[0]["schedule"])["days"] == [1, 3, 5]


def test_a_plain_repeating_task_still_moves_only_to_tomorrow(turn, db):
    db.add_task("Skill A", "daily")
    result = say(turn, "move Skill A to Friday", Intent("task_move", "Skill A", "", False, "Friday"),
                 blocks=[block("task_move", {"task": "Skill A", "to": "Friday"})])
    assert result.text.startswith("Nothing was changed.") and "tomorrow" in result.text


# ── The heads up and the check in around a reply ──

def _reply(turn, text="It is sunny.", words="how is the weather"):
    return asyncio.run(turn.run(words, [], draft=text, intent=Intent("no_change")))


def test_the_heads_up_follows_the_first_reply_of_the_day_once(turn, db, clock):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-27")
    at(clock, "2026-11-27T14:00:00")
    first = _reply(turn)
    assert first.text.endswith("Back on your list today: Skill A.")
    assert "Back on your list today: Skill A." in turn.audio
    assert "Back on your list today" not in _reply(turn).text            # once


def test_a_refusal_never_carries_the_heads_up_and_does_not_use_it_up(turn, db, clock):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-27")
    at(clock, "2026-11-27T14:00:00")
    refused = say(turn, "resume Gizmo", Intent("pause_resume", "Gizmo"))
    assert refused.text.startswith("Nothing was changed.") and "Back on your list" not in refused.text
    assert _reply(turn).text.endswith("Back on your list today: Skill A.")


def test_a_reply_that_asks_a_question_waits_for_the_heads_up(turn, db, clock):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task, resume_day="2026-11-27")
    at(clock, "2026-11-27T14:00:00")
    assert "Back on your list" not in _reply(turn, "Want a hand with that?").text
    assert _reply(turn).text.endswith("Back on your list today: Skill A.")


def test_the_heads_up_for_the_text_channel_too_and_a_group_says_your_workouts(turn, db, clock):
    pauses.start("group", group_name="workouts", resume_day="2026-11-27")
    at(clock, "2026-11-27T14:00:00")
    result = asyncio.run(turn.run("how is the weather", [], draft="It is sunny.", intent=Intent("no_change"),
                                  channel="text"))
    assert result.text.endswith("Back on your list today: your workouts.")


def _check_in_world(db, clock):
    task = db.add_task("Skill A", "daily")
    made = pauses.start("task", task, resume_day="2026-12-20", check_in_day="2026-11-26",
                        check_in_question="Is Skill A ready to start back?")
    at(clock, "2026-11-26T14:00:00")
    return made


def test_the_check_in_is_asked_at_the_end_of_a_turn_that_asked_nothing(turn, db, clock):
    made = _check_in_world(db, clock)
    asking = _reply(turn, "Want a hand with that?")
    assert asking.text == "Want a hand with that?"                          # it asked, so not now
    assert rows(db, "SELECT * FROM pause_notices") == []
    plain = _reply(turn)
    assert plain.text.endswith("Is Skill A ready to start back?")
    assert rows(db, "SELECT pause_id, kind FROM pause_notices") == [{"pause_id": made["id"], "kind": "check_in"}]
    assert "Is Skill A ready to start back?" not in _reply(turn, "Sure.").text   # once


def test_yes_to_the_check_in_resumes_it(turn, db, clock):
    made = _check_in_world(db, clock)
    _reply(turn)
    result = say(turn, "yes")
    assert result.text == "Resumed Skill A. It's back on your list today."
    assert rows(db, "SELECT resumed_by FROM pauses")[0]["resumed_by"] == "him" and made


def test_yes_to_a_check_in_with_a_resume_action_opens_its_approval(turn, db, clock):
    _check_in_world(db, clock)
    _reply(turn)
    route = lambda pause_id: {"approval_id": 9}  # noqa: E731
    pauses.RESUME_ROUTES.append(route)
    try:
        result = say(turn, "yes")
    finally:
        pauses.RESUME_ROUTES.remove(route)     # piece C's own route stays registered
    assert result.text == "I've put the change in Nova for you to approve."
    assert rows(db, "SELECT resumed_at FROM pauses")[0]["resumed_at"] is None


def test_not_yet_asks_until_when_and_the_answer_sets_the_end_and_a_new_check_in(turn, db, clock):
    _check_in_world(db, clock)
    _reply(turn)
    asked = say(turn, "not yet")
    assert asked.text == "Until when?" and rows(db, "SELECT resume_day FROM pauses")[0]["resume_day"] == "2026-12-20"
    answered = say(turn, "two more weeks")
    assert answered.text == "Okay. Skill A stays paused. It's back on Thursday, December 10."
    row = rows(db, "SELECT * FROM pauses")[0]
    assert row["resume_day"] == "2026-12-10" and row["check_in_day"] == "2026-12-07"
    assert rows(db, "SELECT * FROM pause_notices") == []


def test_anything_else_after_a_check_in_is_an_ordinary_turn(turn, db, clock):
    _check_in_world(db, clock)
    _reply(turn)
    result = asyncio.run(turn.run("how is the weather", [], draft="It is sunny.", intent=Intent("no_change")))
    assert result.text == "It is sunny." and rows(db, "SELECT resumed_at FROM pauses")[0]["resumed_at"] is None


def test_a_check_in_for_an_item_resumed_early_is_dropped(turn, db, clock):
    made = _check_in_world(db, clock)
    pauses.resume(made["id"])
    assert _reply(turn).text == "It is sunny."
