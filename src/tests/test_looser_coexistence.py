"""Looser wording beside piece A's pause and schedule phrasings, and the
no false "Done" guard (docs/work/looser-wording-contract.md 3.9 and 3.10).
Offline, made up names."""

import asyncio
import sqlite3
from contextlib import closing

import pytest

import looser
import pause_intent
import pauses
import task_intent
from task_intent import Intent
from test_task_intent import block, turn  # noqa: F401  (turn is a fixture)
from voice_action_safety import claims_action

KEY = ("pi", None)


@pytest.fixture(autouse=True)
def no_waiting_until_when(monkeypatch):
    monkeypatch.setattr(pause_intent, "_WHEN", {})


def say(turn, text, blocks=(), intent=None, **kw):
    return asyncio.run(turn.run(text, list(blocks), intent=intent, **kw))


def rows(db, sql, *args):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(sql, args)]


def change_count(db):
    return rows(db, "SELECT COUNT(*) AS n FROM task_changes")[0]["n"]


def titles(db):
    return [row[1] for row in db.active_tasks_matching("")]


def named(title):
    """As if the turn before had named this one thing."""
    looser.remember(KEY, f"is {title} on my list", f"Yes, {title} is on it.", "hokage", flagged=True)


# ── Every action declares itself ──

def test_every_intent_action_has_a_row_in_the_action_table():
    actions = set(task_intent.ACTIONS) - {"no_change"}
    assert actions == set(looser.ACTION_RULES), (
        "an intent action has no row in looser.ACTION_RULES (or a row names no action): "
        f"{sorted(actions ^ set(looser.ACTION_RULES))}")


def test_only_the_six_kinds_can_be_batched_and_a_reference_fits_tasks_and_list_items():
    assert set(looser.BATCHABLE) == {"task_add", "list_add", "list_check", "task_complete",
                                     "task_skip_today", "task_archive"}
    assert {"pause_set", "pause_resume", "task_move", "task_rename"} <= looser.TAKES_REFERENCE
    assert not {"task_add", "task_undo", "timer", "reminder", "book_edit", "track_swap"} & looser.TAKES_REFERENCE
    assert not {"pause_set", "pause_resume"} & set(looser.BATCHABLE)


# ── Pause and resume through a reference ──

def test_pause_it_for_two_days_pauses_the_thing_just_named(turn, db):
    task = db.add_task("Skill A", "daily")
    named("Skill A")
    result = say(turn, "pause it for two days", intent=Intent("pause_set", "it"))
    assert result.text.startswith("Paused Skill A. It's back on ")
    [pause] = rows(db, "SELECT * FROM pauses")
    assert (pause["target_kind"], pause["target_id"]) == ("task", task)


def test_a_pause_the_model_misread_as_a_stop_is_still_a_pause(turn, db):
    db.add_task("Skill A", "daily")
    named("Skill A")
    result = say(turn, "pause it for two days", intent=Intent("task_archive", "it"))
    assert result.text.startswith("Paused Skill A.") and titles(db) == ["Skill A"]


def test_resume_that_resumes_the_thing_just_named(turn, db):
    task = db.add_task("Skill A", "daily")
    pauses.start("task", task)
    named("Skill A")
    result = say(turn, "resume that", intent=Intent("pause_resume", "that"))
    assert "Skill A" in result.text and not result.text.startswith("Nothing was changed")
    assert rows(db, "SELECT * FROM pauses WHERE resumed_at IS NULL") == []


def test_pause_it_with_no_length_still_asks_until_when(turn, db):
    db.add_task("Skill A", "daily")
    named("Skill A")
    result = say(turn, "pause it", intent=Intent("pause_set", "it"))
    assert result.text == "Nothing was changed. Until when?" and rows(db, "SELECT * FROM pauses") == []


def test_until_when_is_answered_by_its_own_handler_first(turn, db):
    db.add_task("Skill A", "daily")
    say(turn, "pause Skill A", intent=Intent("pause_set", "Skill A"))
    result = say(turn, "two weeks")
    assert result.text.startswith("Paused Skill A.") and len(rows(db, "SELECT * FROM pauses")) == 1


def test_never_mind_to_until_when_declines_it(turn, db):
    db.add_task("Skill A", "daily")
    say(turn, "pause Skill A", intent=Intent("pause_set", "Skill A"))
    result = say(turn, "never mind", intent=Intent("no_change"))
    assert result.text == "Okay. Nothing was changed." and rows(db, "SELECT * FROM pauses") == []


def test_cancel_that_right_after_a_pause_undoes_the_pause(turn, db):
    db.add_task("Skill A", "daily")
    say(turn, "pause Skill A for two weeks", intent=Intent("pause_set", "Skill A", "for two weeks"))
    result = say(turn, "cancel that", intent=Intent("no_change"))
    assert result.text.startswith("Undid ") and rows(db, "SELECT * FROM pauses") == []


def test_a_paused_item_is_not_completed_through_an_ordinal(turn, db):
    task = db.add_task("Skill A", "daily")
    db.add_task("Reading", "daily")
    pauses.start("task", task)
    listed = say(turn, "what's on my list", channel="text", device="app")
    assert "Skill A" not in listed.text
    # The list she read did not hold it, so there is one thing and no "second one".
    result = say(turn, "mark the second one done", channel="text", device="app")
    assert not db.task_completed_on(task, db.task_day()) and "Skill A" not in result.text


def test_make_it_every_other_day_goes_to_the_schedule_edit(turn, db):
    db.add_task("Run B", "daily")
    named("Run B")
    result = say(turn, "make it every other day", intent=Intent("task_repeat_edit", "it", "every other day"))
    assert "Run B" in result.text and not result.text.startswith("Nothing was changed")


def test_a_schedule_add_is_untouched_by_the_looser_frames(db):
    for said, timing in (("add Run B twice a week", "twice a week"), ("add Skill A every 3 days", "every 3 days")):
        target = said.split(" ", 1)[1].replace(f" {timing}", "")
        intent = Intent("task_add", target, timing)
        outcome = looser.loosen(intent, said, "hokage")
        assert outcome.utterance == said and not outcome.by_code


# ── The no false "Done" guard ──

def _two_tasks(db):
    db.add_task("Reading", "daily")
    db.add_task("Call Alex", scheduled_for=db.task_day())


CASES = [
    ("cancel that", Intent("no_change")),                                            # asks which
    ("delete it", Intent("task_archive", "it")),                                     # asks which
    ("take off jogging", Intent("task_archive", "jogging")),                         # no such task
    ("obliterate call alex", Intent("task_archive", "call alex")),                   # the yes or no question
    ("take off call alex", Intent("task_archive", "call alex")),                     # runs
    ("take off reading", Intent("task_archive", "reading")),                         # skip or stop question
    ("i did reading and jogging",
     Intent("task_complete", "", "", False, "", (), (("reading", "", ""), ("jogging", "", "")))),   # partial
    ("remove jogging and rowing",
     Intent("task_archive", "", "", False, "", (), (("jogging", "", ""), ("rowing", "", "")))),     # none run
    ("add milk and eggs to my grocery list",
     Intent("list_add", "", "", False, "", (), (("milk", "", ""), ("eggs", "", "")))),              # all run
    ("add flossing and mark reading done", Intent("task_add", "flossing", "", True)),               # mixed
    ("I almost finished reading", Intent("task_complete", "reading")),               # doubt
]


@pytest.mark.parametrize("said, intent", CASES)
def test_nothing_was_changed_opens_a_reply_exactly_when_nothing_was_written(turn, db, said, intent):
    _two_tasks(db)
    before = change_count(db)
    result = say(turn, said, intent=intent, draft="Done, all set.")
    wrote = change_count(db) > before
    text = result.text
    if wrote:
        assert not text.startswith("Nothing was changed")
    else:
        # Nothing written: the reply says so, or it is a question code asked.
        assert text.startswith("Nothing was changed.") or text.endswith("?") or text.startswith("Which task?")
        assert not claims_action(text)
    assert text != "Done, all set."


@pytest.mark.parametrize("said, intent", [
    ("cancel that", Intent("no_change")),
    ("obliterate call alex", Intent("task_archive", "call alex")),
    ("add batteries", Intent("task_add", "batteries")),
])
def test_a_model_draft_that_claims_a_change_is_never_spoken_on_a_question_turn(turn, db, said, intent):
    _two_tasks(db)
    say(turn, "add milk to my grocery list", [block("list_add", {"item": "milk", "list_name": "grocery"})])
    say(turn, "what is the weather", draft="Sunny.", intent=Intent("no_change"))
    looser._memory[KEY][-1].list_name = "grocery"
    before = change_count(db)
    result = say(turn, said, intent=intent, draft="Done, I stopped it and added it.")
    assert "Done" not in result.text and not claims_action(result.text)
    assert change_count(db) == before
    assert not any("Done, I stopped it" in str(piece) for piece in turn.audio)


def test_a_resolved_reference_names_the_title_and_never_says_it(turn, db):
    db.add_task("Call Alex", scheduled_for=db.task_day())
    named("Call Alex")
    result = say(turn, "delete it", intent=Intent("task_archive", "it"))
    assert result.text == "Stopped tracking: Call Alex."


def test_a_bare_add_always_says_where_it_went(turn, db):
    say(turn, "add milk to my grocery list", [block("list_add", {"item": "milk", "list_name": "grocery"})])
    on_list = say(turn, "add bread", intent=Intent("task_add", "bread", place="list"))
    assert "grocery list" in on_list.text
    say(turn, "add eggs to my grocery list", [block("list_add", {"item": "eggs", "list_name": "grocery"})])
    as_task = say(turn, "add laundry", intent=Intent("task_add", "laundry", place="tasks"))
    assert "task" in as_task.text
