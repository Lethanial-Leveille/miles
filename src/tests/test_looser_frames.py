"""Looser wording, step four: looser sentence frames and the yes or no question
(docs/work/looser-wording-contract.md 3.7). Offline, made up names."""

import asyncio
import sqlite3
from contextlib import closing

import pytest

import looser
from task_intent import Intent
from test_task_intent import block, turn  # noqa: F401  (turn is a fixture)

KEY = ("pi", None)


def say(turn, text, blocks=(), intent=None, **kw):
    return asyncio.run(turn.run(text, list(blocks), intent=intent, **kw))


def titles(db):
    return [row[1] for row in db.active_tasks_matching("")]


def changes(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        return conn.execute("SELECT COUNT(*) FROM task_changes").fetchone()[0]


@pytest.fixture
def plants(db):
    return db.add_task("Water the plants", scheduled_for=db.task_day())


@pytest.fixture
def reading(db):
    return db.add_task("Reading", "daily")


# ── Leftover words alone no longer refuse ──

def test_a_stray_letter_after_the_task_still_removes_it(turn, db, plants):
    result = say(turn, "delete water the plants p", intent=Intent("task_archive", "Water the plants"))
    assert result.text == "Stopped tracking: Water the plants." and titles(db) == []


def test_a_leading_clause_before_the_add(turn, db):
    result = say(turn, "as a daily task add flossing", intent=Intent("task_add", "flossing"))
    assert result.text == "Added the daily task: Flossing."
    assert [(row[1], row[2]) for row in db.active_tasks_matching("")] == [("Flossing", "daily")]


def test_an_add_that_names_its_kind_after_the_title(turn, db):
    result = say(turn, "add call alex as a task", intent=Intent("task_add", "call alex"))
    assert result.text == "Added the task: Call alex."


def test_an_add_with_a_reason_after_it(turn, db):
    result = say(turn, "add call alex because the invoice is late", intent=Intent("task_add", "call alex"))
    assert result.text == "Added the task: Call alex." and titles(db) == ["Call alex"]


def test_a_completion_with_a_reason_after_it(turn, db, reading):
    result = say(turn, "mark reading done because i did it on the bus", intent=Intent("task_complete", "reading"))
    assert result.text == "Marked done: Reading."
    assert db.task_completed_on(reading, db.task_day())


def test_an_add_the_old_frame_already_takes_is_left_exactly_as_it_was(turn, db):
    outcome = looser.loosen(Intent("task_add", "call alex"), "add call alex to my tasks", "hokage")
    assert outcome.utterance == "add call alex to my tasks" and not outcome.by_code


# ── The new remove verbs ──

@pytest.mark.parametrize("said", ["take off water the plants", "take water the plants off the list",
                                  "get rid of water the plants", "scratch water the plants",
                                  "can you knock off water the plants"])
def test_a_new_remove_verb_removes_a_one_time_task(turn, db, plants, said):
    # "Get rid of" was already a remove verb, so that one still goes through
    # the model's own call; the others are run by code.
    result = say(turn, said, [block("archive_task", {"task": "water the plants"})],
                 intent=Intent("task_archive", "water the plants"))
    assert result.text == "Stopped tracking: Water the plants." and titles(db) == []


def test_a_bare_new_verb_on_a_daily_task_still_asks_skip_or_stop(turn, db, reading):
    before = changes(db)
    result = say(turn, "take off reading", intent=Intent("task_archive", "reading"))
    assert result.text == "Nothing was changed. Reading is a daily task. Skip today or stop it for good?"
    assert changes(db) == before and titles(db) == ["Reading"]


@pytest.mark.parametrize("said", ["take reading off the list for good", "get rid of reading permanently"])
def test_for_good_with_a_new_verb_stops_a_daily_task(turn, db, reading, said):
    result = say(turn, said, [block("archive_task", {"task": "reading"})], intent=Intent("task_archive", "reading"))
    assert "Reading" in result.text and not result.text.startswith("Nothing was changed")
    assert titles(db) == []


def test_take_it_off_after_a_reply_that_named_the_task(turn, db, plants):
    say(turn, "is water the plants on my list", draft="Yes, Water the plants is on it.", intent=Intent("no_change"))
    result = say(turn, "take it off", intent=Intent("task_archive", "", refers=("n1",)))
    assert result.text == "Stopped tracking: Water the plants." and titles(db) == []


def test_take_off_two_for_good_is_a_batch(turn, db):
    db.add_task("Reading", "daily")
    db.add_task("Stretching", "daily")
    two = Intent("task_archive", "", "", False, "", (), (("stretching", "", ""), ("reading", "", "")))
    result = say(turn, "take off stretching and reading for good", intent=two)
    assert result.text == "Stopped tracking: Stretching and Reading." and titles(db) == []


# ── Doubt words refuse, as they always did ──

@pytest.mark.parametrize("said, intent", [
    ("I almost finished reading", Intent("task_complete", "reading")),
    ("I need to finish reading", Intent("task_complete", "reading")),
    ("if I finish reading mark it done", Intent("task_complete", "reading")),
    ("I might be done with reading", Intent("task_complete", "reading")),
    ("I started reading", Intent("task_complete", "reading")),
    ("don't stop reading", Intent("task_archive", "reading")),
    ("I'm not getting rid of reading", Intent("task_archive", "reading")),
    ("should I take off reading", Intent("task_archive", "reading")),
    ("take off reading tomorrow", Intent("task_archive", "reading")),
])
def test_a_doubt_word_still_refuses_and_writes_nothing(turn, db, reading, said, intent):
    before = changes(db)
    result = say(turn, said, intent=intent, draft="Okay.")
    assert changes(db) == before and titles(db) == ["Reading"]
    assert not db.task_completed_on(reading, db.task_day())
    assert "Do you want me to" not in result.text and "Stopped" not in result.text and "Marked" not in result.text


def test_a_report_verb_that_is_not_the_tasks_own_is_not_loosened(turn, db):
    task = db.add_task("Take vitamins", "daily")
    result = say(turn, "I bought my vitamins at the store", intent=Intent("task_complete", "vitamins"))
    assert not db.task_completed_on(task, db.task_day())
    assert result.text.startswith("Nothing was changed") or result.text.startswith("Do you want me to")


def test_an_add_with_an_unexplained_word_keeps_the_whole_task_question(turn, db):
    result = say(turn, "add call alex with the blue folder", intent=Intent("task_add", "call alex"))
    # The old question about the title stands; nothing is cut short without his say.
    assert result.text.startswith("Nothing was changed. I'm not sure of the task name")
    assert titles(db) == []


@pytest.mark.parametrize("said", ["as a task add call alex in four days", "add call alex in four days as a task"])
def test_uncaptured_timing_is_still_refused(turn, db, said):
    result = say(turn, said, intent=Intent("task_add", "call alex"))
    assert result.text.startswith("Nothing was changed.") and titles(db) == []


# ── The yes or no question ──

def test_a_verb_code_does_not_know_asks_and_writes_nothing(turn, db, plants):
    before = changes(db)
    result = say(turn, "obliterate water the plants", intent=Intent("task_archive", "water the plants"))
    assert result.text == "Do you want me to remove Water the plants?"
    assert changes(db) == before and titles(db) == ["Water the plants"]


@pytest.mark.parametrize("yes", ["yes", "yeah", "yep", "sure", "please do", "go ahead", "do it"])
def test_a_clear_yes_runs_the_bound_action_once(turn, db, plants, yes):
    say(turn, "obliterate water the plants", intent=Intent("task_archive", "water the plants"))
    calls = len(turn.intent_calls)
    result = say(turn, yes)
    assert result.text == "Stopped tracking: Water the plants." and titles(db) == []
    assert len(turn.intent_calls) == calls               # answered in code, no model
    again = say(turn, "yes", draft="Yes what?")
    assert "Stopped" not in again.text


@pytest.mark.parametrize("answer", ["no", "not now", "hmm let me think", "what's the weather"])
def test_anything_but_a_clear_yes_writes_nothing_and_drops_the_question(turn, db, plants, answer):
    say(turn, "obliterate water the plants", intent=Intent("task_archive", "water the plants"))
    before = changes(db)
    say(turn, answer, draft="Okay.", intent=Intent("no_change"))
    assert changes(db) == before and titles(db) == ["Water the plants"]
    late = say(turn, "yes", draft="Yes what?")
    assert titles(db) == ["Water the plants"] and "Stopped" not in late.text


def test_a_cancel_word_declines_the_question(turn, db, plants):
    say(turn, "obliterate water the plants", intent=Intent("task_archive", "water the plants"))
    result = say(turn, "never mind", intent=Intent("no_change"))
    assert result.text == "Okay. Nothing was changed." and titles(db) == ["Water the plants"]


def test_a_yes_after_two_minutes_runs_nothing(turn, db, plants, monkeypatch):
    say(turn, "obliterate water the plants", intent=Intent("task_archive", "water the plants"))
    now = looser._clock()
    monkeypatch.setattr(looser, "_clock", lambda: now + looser.STAGED_WINDOW_S + 1)
    say(turn, "yes", draft="Yes what?")
    assert titles(db) == ["Water the plants"]


def test_another_conversation_cannot_say_the_yes(turn, db, plants):
    say(turn, "obliterate water the plants", intent=Intent("task_archive", "water the plants"),
        channel="text", device="app")
    say(turn, "yes", draft="Yes what?")
    assert titles(db) == ["Water the plants"]


def test_another_speaker_cannot_say_the_yes(db, plants):
    looser.stage(KEY, "hokage", {"kind": "yesno", "action": "task_archive", "target": "Water the plants",
                                 "utterance": "cancel Water the plants"})
    assert looser.take_staged(KEY, "chunin") is None and not looser.has_staged(KEY)


def test_a_new_request_drops_the_question(turn, db, plants):
    say(turn, "obliterate water the plants", intent=Intent("task_archive", "water the plants"))
    say(turn, "add call alex")
    say(turn, "yes", draft="Yes what?")
    assert titles(db) == ["Water the plants", "Call alex"]


def test_a_yes_with_no_question_waiting_does_nothing(turn, db, plants):
    result = say(turn, "yes", draft="Yes?")
    assert titles(db) == ["Water the plants"] and result.text == "Yes?"


def test_an_unknown_verb_on_a_daily_task_asks_skip_or_stop_instead(turn, db, reading):
    result = say(turn, "obliterate reading", intent=Intent("task_archive", "reading"))
    assert result.text == "Nothing was changed. Reading is a daily task. Skip today or stop it for good?"


def test_a_completion_code_cannot_back_asks_then_marks_it(turn, db, reading):
    asked = say(turn, "reading is behind me", intent=Intent("task_complete", "reading"))
    assert asked.text == "Do you want me to mark Reading done?"
    assert not db.task_completed_on(reading, db.task_day())
    result = say(turn, "yes")
    assert result.text == "Marked done: Reading." and db.task_completed_on(reading, db.task_day())


@pytest.mark.parametrize("said", [
    "I finished reading the instructions for stretching", "my friend finished stretching",
    "finishing stretching is hard", "mark stretching done and stop", "I finished stretching the canvas"])
def test_a_family_verb_in_some_other_frame_keeps_the_old_refusal(turn, db, said):
    # F6 stays: the verb must be the action said about the task. A verb of the
    # family elsewhere in the sentence neither acts nor earns a yes or no question.
    task = db.add_task("Stretching", "daily")
    result = say(turn, said, intent=Intent("task_complete", "stretching"))
    assert result.text.startswith("Nothing was changed.") and "Do you want me to" not in result.text
    assert not db.task_completed_on(task, db.task_day()) and not looser.has_staged(KEY)


def test_a_day_the_model_folded_into_the_target_is_still_seen(turn, db, plants):
    # "tomorrow" inside the model's target must not turn into a change for today.
    result = say(turn, "take off water the plants tomorrow",
                 intent=Intent("task_archive", "water the plants tomorrow"))
    assert result.text.startswith("Nothing was changed") and titles(db) == ["Water the plants"]


def test_the_question_holds_no_claim_and_is_remembered_as_a_question(turn, db, plants):
    from voice_action_safety import claims_action
    result = say(turn, "obliterate water the plants", intent=Intent("task_archive", "water the plants"))
    assert not claims_action(result.text) and looser.has_staged(KEY)
