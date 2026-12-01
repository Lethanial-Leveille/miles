"""Looser wording, step two: references, "cancel that" and undo of list changes
(docs/work/looser-wording-contract.md 3.3 and 3.4). Offline, made up names."""

import asyncio
import sqlite3
from contextlib import closing

import pytest

import looser
import task_changes
from task_intent import Intent
from test_task_intent import block, turn  # noqa: F401  (turn is a fixture)

KEY = ("pi", None)


def say(turn, text, blocks=(), intent=None, **kw):
    return asyncio.run(turn.run(text, list(blocks), intent=intent, **kw))


def titles(db):
    return [row[1] for row in db.active_tasks_matching("")]


def items(db, checked=0):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        return [row[0] for row in conn.execute("SELECT text FROM list_items WHERE checked = ? ORDER BY id",
                                               (checked,))]


def changes(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute("SELECT * FROM task_changes ORDER BY id")]


def wrote_nothing(db, before):
    return len(changes(db)) == before


def add_eggs(turn):
    return say(turn, "add eggs to my grocery list", [block("list_add", {"item": "eggs", "list_name": "grocery"})])


# ── One thing fits ──

def test_move_it_after_an_add_moves_the_task_just_added(turn, db):
    say(turn, "add call alex")
    result = say(turn, "move it to tomorrow")
    assert "Call alex" in result.text and not result.text.startswith("Nothing was changed")
    task = db.get_task(1)
    assert task["scheduled_for"] is not None and task["scheduled_for"] != db.task_day()
    assert changes(db)[-1]["kind"] == "task_move"


def test_stop_it_after_a_refusal_that_named_the_task(turn, db):
    db.add_task("Water the plants", scheduled_for=db.task_day())
    refused = say(turn, "skip water the plants tomorrow")
    assert refused.text.startswith("Nothing was changed") and titles(db) == ["Water the plants"]
    result = say(turn, "stop it")
    assert result.text == "Stopped tracking: Water the plants."
    assert titles(db) == []


def test_check_it_off_after_a_list_add(turn, db):
    add_eggs(turn)
    result = say(turn, "check it off", intent=Intent("list_check", "it"))
    assert result.text == "Checked off Eggs."
    assert items(db) == [] and items(db, checked=1) == ["Eggs"]


def test_a_resolved_reference_is_spoken_by_title_and_runs_without_a_model_round(turn, db):
    db.add_task("Water the plants", scheduled_for=db.task_day())
    say(turn, "skip water the plants tomorrow")
    rounds_before = len(turn.offered)
    result = say(turn, "delete it", intent=Intent("task_archive", "", refers=("n1",)))
    assert "Water the plants" in result.text and " it" not in result.text
    assert len(turn.offered) == rounds_before


def test_one_fitting_line_is_the_target_and_a_second_one_asks(turn, db):
    db.add_task("Call Jordan", scheduled_for=db.task_day())
    say(turn, "add call alex")
    lines = looser.table(KEY, "hokage")
    outcome = looser.interpret(Intent("task_archive", "", refers=("n1",)), "delete it", lines,
                               key=KEY, tier="hokage", today=None)
    assert outcome.verdict is None and outcome.utterance == "delete Call alex" and outcome.by_code
    # The model's pick never settles it when two different things fit: code asks.
    two = lines + [looser.Ref("n9", "task", 1, "Call Jordan")]
    outcome = looser.interpret(Intent("task_archive", "", refers=("n9",)), "delete it", two,
                               key=KEY, tier="hokage", today=None)
    assert outcome.verdict.kind == "ask" and outcome.verdict.text == "Do you mean Call alex or Call Jordan?"


# ── Ordinals, counted by code ──

@pytest.fixture
def three(db):
    day = db.task_day()
    return [db.add_task(title, scheduled_for=day) for title in ("Call Alex", "Call Jordan", "Water the plants")]


def test_the_second_one_after_a_list_read(turn, db, three):
    listed = say(turn, "what's on my list", channel="text", device="app")
    assert "Call Alex" in listed.text
    result = say(turn, "mark the second one done", channel="text", device="app")
    assert "Call Jordan" in result.text
    assert titles(db) == ["Call Alex", "Water the plants"]


def test_the_last_one_after_a_list_read(turn, db, three):
    say(turn, "what's on my list", channel="text", device="app")
    say(turn, "mark the last one done", channel="text", device="app")
    assert titles(db) == ["Call Alex", "Call Jordan"]


def test_an_ordinal_past_the_end_asks_and_writes_nothing(turn, db, three):
    say(turn, "what's on my list", channel="text", device="app")
    before = len(changes(db))
    result = say(turn, "mark the fifth one done", channel="text", device="app")
    assert result.text == "Nothing was changed. I only named three. Which one do you mean?"
    assert wrote_nothing(db, before) and len(titles(db)) == 3


def test_on_voice_ordinals_count_only_the_names_said_aloud(turn, db):
    day = db.task_day()
    for title in ("Call Alex", "Call Jordan", "Water the plants", "Fold laundry", "Pay rent"):
        db.add_task(title, scheduled_for=day)
    listed = say(turn, "what's on my list")
    assert "two more" in listed.text and "Fold laundry" not in listed.text
    result = say(turn, "mark the fourth one done")
    assert result.text.startswith("Nothing was changed. I only named three.")
    assert len(titles(db)) == 5


def test_both_when_she_listed_three_is_refused(turn, db, three):
    say(turn, "what's on my list", channel="text", device="app")
    result = say(turn, "mark both done", intent=Intent("task_complete", "both"), channel="text", device="app")
    assert result.text.startswith("Nothing was changed. I named three, not two.")
    assert len(titles(db)) == 3


# ── Two things fit, or nothing does ──

def test_two_fitting_things_ask_once_and_the_answer_runs(turn, db):
    say(turn, "add call alex")
    say(turn, "add call jordan")
    before = len(changes(db))
    asked = say(turn, "move it to tomorrow")
    assert asked.text == "Do you mean Call jordan or Call alex?"
    assert wrote_nothing(db, before)
    calls = len(turn.intent_calls)
    result = say(turn, "the second one")
    assert "Call alex" in result.text and len(turn.intent_calls) == calls     # answered in code
    assert db.get_task(1)["scheduled_for"] != db.task_day()
    assert db.get_task(2)["scheduled_for"] == db.task_day()


def test_an_answer_by_title_runs_too(turn, db):
    say(turn, "add call alex")
    say(turn, "add call jordan")
    say(turn, "move it to tomorrow")
    result = say(turn, "jordan")
    assert "Call jordan" in result.text
    assert db.get_task(2)["scheduled_for"] != db.task_day()


def test_nothing_to_point_at_names_todays_titles_and_the_next_ordinal_resolves(turn, db, three):
    before = len(changes(db))
    asked = say(turn, "can you cancel that actually")
    assert asked.text == "Which task? Today you have Call Alex, Call Jordan and Water the plants."
    assert wrote_nothing(db, before)
    result = say(turn, "the third one")
    assert result.text == "Stopped tracking: Water the plants."
    assert titles(db) == ["Call Alex", "Call Jordan"]


def test_with_no_tasks_at_all_nothing_is_changed_and_nothing_is_claimed(turn, db):
    result = say(turn, "delete it", intent=Intent("task_archive", "it"))
    assert result.text == "Nothing was changed. Which task do you mean?"
    assert changes(db) == []


def test_a_staged_question_is_used_once(turn, db, three):
    say(turn, "can you cancel that actually")
    say(turn, "the third one")
    again = say(turn, "the first one", draft="Which first one?", intent=Intent("no_change"))
    assert titles(db) == ["Call Alex", "Call Jordan"] and "Stopped" not in again.text


def test_a_staged_question_lapses_after_two_minutes(turn, db, three, monkeypatch):
    say(turn, "can you cancel that actually")
    now = looser._clock()
    monkeypatch.setattr(looser, "_clock", lambda: now + looser.STAGED_WINDOW_S + 1)
    say(turn, "the third one", draft="The third what?", intent=Intent("no_change"))
    assert len(titles(db)) == 3


def test_another_conversation_cannot_answer_the_question(turn, db, three):
    say(turn, "can you cancel that actually", channel="text", device="app")
    say(turn, "the third one", draft="The third what?", intent=Intent("no_change"))
    assert len(titles(db)) == 3


def test_an_unrelated_message_drops_the_question(turn, db, three):
    say(turn, "can you cancel that actually")
    say(turn, "thanks anyway", draft="Sure.")
    assert not looser.has_staged(KEY) and len(titles(db)) == 3


# ── A reference never widens what may be touched ──

def test_a_daily_task_through_a_reference_still_asks_skip_or_stop(turn, db):
    say(turn, "add stretching every day")
    say(turn, "what is the weather", draft="Sunny.", intent=Intent("no_change"))
    before = len(changes(db))
    result = say(turn, "cancel it", intent=Intent("task_archive", "it"))
    assert result.text == "Nothing was changed. Stretching is a daily task. Skip today or stop it for good?"
    assert wrote_nothing(db, before)


def test_a_paused_item_through_a_reference_is_refused_as_when_named(turn, db):
    import pauses
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task)
    looser.remember(KEY, "is skill a paused", "Skill A is paused.", "hokage", flagged=True)
    before = len(changes(db))
    result = say(turn, "mark it done", intent=Intent("task_complete", "it"))
    assert result.text.startswith("Nothing was changed. Skill A is paused.")
    assert wrote_nothing(db, before)


def test_a_speaker_below_the_tier_learns_no_titles(db, three):
    looser.remember(KEY, "what is on the list", "Call Alex and Call Jordan.", "chunin", flagged=True)
    lines = looser.table(KEY, "chunin")
    for intent, words in ((Intent("task_archive", "it"), "delete it"), (Intent("no_change"), "cancel that")):
        verdict = looser.interpret(intent, words, lines, key=KEY, tier="chunin", today=None).verdict
        assert verdict.text == "Nothing was changed. You don't have permission for that."


# ── "Cancel that" and "never mind": the table of 3.4 ──

def test_never_mind_declines_a_waiting_skip_or_stop_question(turn, db):
    db.add_task("Reading", "daily")
    say(turn, "cancel reading")
    before = len(changes(db))
    result = say(turn, "never mind", intent=Intent("no_change"))
    assert result.text == "Okay. Nothing was changed."
    assert wrote_nothing(db, before) and titles(db) == ["Reading"]
    after = say(turn, "skip today", intent=Intent("task_skip_today", "Reading"))
    assert not after.text.startswith("Skipped")          # the question is gone


def test_cancel_that_declines_a_question_code_staged(turn, db, three):
    say(turn, "can you cancel that actually")
    result = say(turn, "cancel that", intent=Intent("no_change"))
    assert result.text == "Okay. Nothing was changed." and len(titles(db)) == 3
    assert not looser.has_staged(KEY)


def test_cancel_that_right_after_an_add_undoes_it_with_no_question(turn, db):
    db.add_task("Reading", "daily")
    say(turn, "add stretching every day")
    assert titles(db) == ["Reading", "Stretching"]
    result = say(turn, "can you cancel that actually", intent=Intent("no_change"))
    assert result.text == "Undid adding Stretching."
    assert titles(db) == ["Reading"]


def test_cancel_that_after_a_completion_undoes_the_completion(turn, db):
    task = db.add_task("Reading", "daily")
    say(turn, "i finished reading", [block("task_complete", {"task": "reading"})])
    assert db.task_completed_on(task, db.task_day())
    result = say(turn, "scratch that", intent=Intent("no_change"))
    assert result.text == "Undid marking Reading done."
    assert not db.task_completed_on(task, db.task_day())


def test_cancel_that_is_refused_when_something_newer_changed(turn, db):
    say(turn, "add call alex")
    with task_changes.origin("app"):
        db.add_task("Tapped in the app", scheduled_for=db.task_day())
    result = say(turn, "cancel that", intent=Intent("no_change"))
    assert result.text.startswith("Nothing was changed") and len(titles(db)) == 2


def test_cancel_that_with_one_named_task_and_no_change_runs_the_cancel_rules(turn, db):
    db.add_task("Call Alex", scheduled_for=db.task_day())
    say(turn, "is call alex on my list", draft="Yes, Call Alex is on it.", intent=Intent("no_change"))
    result = say(turn, "cancel that", intent=Intent("no_change"))
    assert result.text == "Stopped tracking: Call Alex." and titles(db) == []


def test_an_older_change_and_a_different_named_thing_ask_once(turn, db):
    db.add_task("Reading", "daily")
    say(turn, "add stretching every day")
    say(turn, "did I finish reading today", draft="Not yet, Reading is still open.", intent=Intent("no_change"))
    before = len(changes(db))
    result = say(turn, "cancel that", intent=Intent("no_change"))
    assert result.text == "Undo adding Stretching, or stop Reading?"
    assert wrote_nothing(db, before) and titles(db) == ["Reading", "Stretching"]


def test_the_answer_undo_takes_the_change_back(turn, db):
    db.add_task("Reading", "daily")
    say(turn, "add stretching every day")
    say(turn, "did I finish reading today", draft="Not yet, Reading is still open.", intent=Intent("no_change"))
    say(turn, "cancel that", intent=Intent("no_change"))
    result = say(turn, "undo it")
    assert result.text == "Undid adding Stretching." and titles(db) == ["Reading"]


def test_the_answer_stop_reading_stops_reading(turn, db):
    db.add_task("Reading", "daily")
    say(turn, "add stretching every day")
    say(turn, "did I finish reading today", draft="Not yet, Reading is still open.", intent=Intent("no_change"))
    say(turn, "cancel that", intent=Intent("no_change"))
    result = say(turn, "stop reading")
    assert "Reading" in result.text and titles(db) == ["Stretching"]


def test_an_older_change_alone_asks_before_undoing_and_yes_runs_it(turn, db):
    say(turn, "add call alex")
    say(turn, "what is the weather", draft="Sunny.", intent=Intent("no_change"))
    looser._memory[KEY][-1].said = ()
    looser._memory[KEY][0].listed = ()
    looser._memory[KEY][0].said = ()
    before = len(changes(db))
    asked = say(turn, "cancel that", intent=Intent("no_change"))
    assert asked.text == "Do you want me to undo adding Call alex?" and wrote_nothing(db, before)
    result = say(turn, "yes")
    assert result.text == "Undid adding Call alex." and titles(db) == []


def test_delete_it_is_a_remove_verb_never_an_undo(turn, db):
    task = db.add_task("Reading", "daily")
    say(turn, "i finished reading", [block("task_complete", {"task": "reading"})])
    result = say(turn, "delete it", intent=Intent("task_archive", "it"))
    # The thing, by the remove rules; the completion is not undone.
    assert db.task_completed_on(task, db.task_day())
    assert "Undid" not in result.text


# ── Undo of a list add and a check off ──

def test_undo_takes_a_list_add_back(turn, db):
    add_eggs(turn)
    assert items(db) == ["Eggs"]
    result = say(turn, "undo that")
    assert result.text == "Undid adding eggs to the grocery list."
    assert items(db) == [] and changes(db)[-1]["undone_at"] is not None


def test_cancel_that_after_a_list_add_takes_it_back_too(turn, db):
    add_eggs(turn)
    result = say(turn, "cancel that", intent=Intent("no_change"))
    assert result.text == "Undid adding eggs to the grocery list." and items(db) == []


def test_undo_puts_a_checked_item_back(turn, db):
    add_eggs(turn)
    say(turn, "check off eggs", [block("list_check", {"item": "eggs"})])
    assert items(db) == []
    result = say(turn, "undo that")
    assert result.text == "Undid checking off Eggs." and items(db) == ["Eggs"]


def test_undo_of_a_list_add_is_refused_when_the_item_changed_since(turn, db):
    add_eggs(turn)
    db.check_list_item(1)
    result = say(turn, "undo that")
    assert result.text == "Nothing was changed. That can't be undone because Eggs changed since."
    assert items(db, checked=1) == ["Eggs"]


def test_the_list_stays_when_its_only_item_is_undone(turn, db):
    add_eggs(turn)
    say(turn, "undo that")
    assert db.find_list("grocery") is not None


def test_a_list_change_made_outside_a_tool_call_logs_nothing(db):
    db.add_list_item(db.get_or_create_list("grocery"), "Milk")
    assert changes(db) == []
