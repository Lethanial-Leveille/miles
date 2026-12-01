"""Looser wording, step three: several items in one request, and what a bare
"add X" means right after a list add (docs/work/looser-wording-contract.md 3.5
and 3.6). Offline, made up names."""

import asyncio
import sqlite3
from contextlib import closing

import pytest

import brain
import looser
from task_intent import Intent
from test_task_intent import block, turn  # noqa: F401  (turn is a fixture)

KEY = ("pi", None)


def say(turn, text, blocks=(), intent=None, **kw):
    return asyncio.run(turn.run(text, list(blocks), intent=intent, **kw))


def several(action, *targets, timing="", place=""):
    return Intent(action, "", timing, False, "", (), tuple((target, "", "") for target in targets), place)


def titles(db):
    return [row[1] for row in db.active_tasks_matching("")]


def items(db, checked=0):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        return [row[0] for row in conn.execute("SELECT text FROM list_items WHERE checked = ? ORDER BY id",
                                               (checked,))]


def lists(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        return [row[0] for row in conn.execute("SELECT name FROM lists ORDER BY id")]


def changes(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute("SELECT * FROM task_changes ORDER BY id")]


def add_milk(turn):
    return say(turn, "add milk to my grocery list", [block("list_add", {"item": "milk", "list_name": "grocery"})])


# ── Batches that run ──

def test_two_tasks_in_one_request_are_added_as_one_change(turn, db):
    result = say(turn, "add call alex and water the plants",
                 intent=several("task_add", "call alex", "water the plants"))
    assert result.text == "Added two tasks: Call alex and Water the plants."
    assert titles(db) == ["Call alex", "Water the plants"]
    rows = changes(db)
    assert len(rows) == 1 and rows[0]["kind"] == "batch" and rows[0]["undoable"] == 1
    assert turn.offered == []            # no model round on a batch turn


@pytest.mark.parametrize("said", ["add milk, eggs and bread to my grocery list",
                                  "add milk eggs and bread to my grocery list"])
def test_three_things_go_on_the_list_with_or_without_commas(turn, db, said):
    result = say(turn, said, intent=several("list_add", "milk", "eggs", "bread"))
    assert result.text == "Added Milk, Eggs and Bread to the grocery list."
    assert items(db) == ["Milk", "Eggs", "Bread"]
    assert [row["kind"] for row in changes(db)] == ["batch"]


def test_two_completions(turn, db):
    reading, stretching = db.add_task("Reading", "daily"), db.add_task("Stretching", "daily")
    result = say(turn, "i did reading and stretching", intent=several("task_complete", "reading", "stretching"))
    assert result.text == "Marked Reading and Stretching done."
    assert db.task_completed_on(reading, db.task_day()) and db.task_completed_on(stretching, db.task_day())


def test_two_archives_with_for_good_said_once(turn, db):
    db.add_task("Run B", "daily")
    db.add_task("Rope D", "daily")
    result = say(turn, "remove run b and rope d for good", intent=several("task_archive", "run b", "rope d"))
    assert result.text == "Stopped tracking: Run B and Rope D."
    assert titles(db) == []


def test_one_item_from_the_model_is_an_ordinary_request(turn, db):
    result = say(turn, "add mac and cheese to my grocery list",
                 [block("list_add", {"item": "mac and cheese", "list_name": "grocery"})],
                 intent=Intent("list_add", "mac and cheese"))
    assert items(db) == ["Mac and cheese"] and "Mac and cheese" in result.text


def test_a_split_the_model_made_is_named_item_by_item(turn, db):
    result = say(turn, "add mac and cheese to my grocery list", intent=several("list_add", "mac", "cheese"))
    assert result.text == "Added Mac and Cheese to the grocery list."
    assert items(db) == ["Mac", "Cheese"]


# ── What is refused whole ──

@pytest.mark.parametrize("said, targets", [
    ("add milk and eggs to my grocery list", ("eggs", "milk")),                 # out of order
    ("add milk chocolate to my grocery list", ("milk chocolate", "chocolate")),  # overlapping
    ("add milk for alex and eggs to my grocery list", ("milk", "eggs")),        # other words between
    ("add milk to my grocery list", ("milk", "butter")),                         # one he never said
])
def test_items_that_are_not_plain_runs_of_his_words_are_refused(turn, db, said, targets):
    result = say(turn, said, intent=several("list_add", *targets))
    assert result.text == "Nothing was changed. Please ask for one change at a time."
    assert items(db) == [] and changes(db) == []


def test_seven_items_are_too_many(turn, db):
    names = ["milk", "eggs", "bread", "rice", "salt", "tea", "jam"]
    result = say(turn, "add milk eggs bread rice salt tea and jam to my grocery list",
                 intent=several("list_add", *names))
    assert result.text == "Nothing was changed. That's more than six at once. Give me up to six."
    assert items(db) == []


def test_six_items_are_fine(turn, db):
    names = ["milk", "eggs", "bread", "rice", "salt", "tea"]
    say(turn, "add milk eggs bread rice salt and tea to my grocery list", intent=several("list_add", *names))
    assert len(items(db)) == 6


def test_mixed_actions_stay_one_at_a_time(turn, db):
    db.add_task("Reading", "daily")
    before = changes(db)
    result = say(turn, "add milk to my grocery list and mark reading done",
                 intent=Intent("list_add", "milk", "", True))
    assert result.text == "Nothing was changed. Please ask for one change at a time."
    assert items(db) == [] and changes(db) == before


def test_an_action_outside_the_set_is_not_batched(turn, db):
    db.add_task("Call Alex", scheduled_for=db.task_day())
    db.add_task("Call Jordan", scheduled_for=db.task_day())
    moved = Intent("task_move", "", "", False, "tomorrow", (), (("call alex", "", ""), ("call jordan", "", "")))
    before = changes(db)
    result = say(turn, "move call alex and call jordan to tomorrow", intent=moved)
    assert result.text == "Nothing was changed. Please ask for one change at a time."
    assert changes(db) == before


def test_a_batch_of_pauses_says_one_at_a_time(turn, db):
    db.add_task("Run B", "daily")
    db.add_task("Hard C", "daily")
    before = changes(db)
    result = say(turn, "pause run b and hard c for a week", intent=several("pause_set", "run b", "hard c"))
    assert result.text == "Nothing was changed. I can pause one thing at a time. Which one first?"
    assert changes(db) == before


def test_a_tool_call_the_model_makes_on_a_batch_turn_never_runs(turn, db, monkeypatch):
    ran = []
    real = brain.registry.call
    monkeypatch.setattr(brain.registry, "call", lambda name, args: ran.append(name) or real(name, args))
    say(turn, "add milk and eggs to my grocery list",
        [block("set_timer", {"amount": 5, "unit": "minutes"}), block("archive_task", {"task": "reading"})],
        intent=several("list_add", "milk", "eggs"))
    assert ran == ["list_add", "list_add"]


# ── Each item is validated on its own ──

def test_an_item_already_there_is_said_and_the_rest_run(turn, db):
    add_milk(turn)
    result = say(turn, "add milk eggs and bread to my grocery list", intent=several("list_add", "milk", "eggs", "bread"))
    assert result.text == "Added Eggs and Bread to the grocery list. Milk is already on the grocery list."
    assert items(db) == ["Milk", "Eggs", "Bread"]


def test_an_item_said_twice_is_added_once(turn, db):
    result = say(turn, "add milk and milk to my grocery list", intent=several("list_add", "milk", "milk"))
    assert items(db) == ["Milk"] and "twice" in result.text


def test_a_partial_batch_says_what_ran_first_and_claims_nothing_about_the_rest(turn, db):
    db.add_task("Reading", "daily")
    result = say(turn, "remove reading and jogging for good", intent=several("task_archive", "reading", "jogging"))
    assert result.text.startswith("Stopped tracking: Reading.")
    assert "No task matches 'jogging'" in result.text
    assert not result.text.startswith("Nothing was changed") and "Stopped tracking: Reading and" not in result.text
    assert titles(db) == []


def test_a_batch_where_every_item_is_refused_writes_nothing(turn, db):
    db.add_task("Reading", "daily")
    before = changes(db)
    result = say(turn, "remove jogging and rowing for good", intent=several("task_archive", "jogging", "rowing"))
    assert result.text.startswith("Nothing was changed.") and "jogging" in result.text and "rowing" in result.text
    assert changes(db) == before and titles(db) == ["Reading"]


def test_a_question_for_one_item_comes_after_the_results_and_stages_only_that_item(turn, db):
    db.add_task("Reading", "daily")
    db.add_task("Call Alex", scheduled_for=db.task_day())
    result = say(turn, "cancel call alex and reading", intent=several("task_archive", "call alex", "reading"))
    assert result.text == ("Stopped tracking: Call Alex. Reading is a daily task. "
                           "Skip today or stop it for good?")
    assert titles(db) == ["Reading"]
    answered = say(turn, "skip today", intent=Intent("task_skip_today", "Reading", "today"),
                   blocks=[block("task_skip_today", {"task": "reading"})])
    assert answered.text == "Skipped Reading for today."


def test_a_metric_or_paused_item_is_the_refused_one_and_the_rest_run(turn, db):
    import pauses
    paused = db.add_task("Skill A", "daily")
    reading = db.add_task("Reading", "daily")
    pauses.start("task", paused)
    result = say(turn, "i did reading and skill a", intent=several("task_complete", "reading", "skill a"))
    # One item ran, so its own tool sentence opens the reply; the paused one is named as not done.
    assert result.text == "Marked done: Reading. Skill A is paused. Say 'resume Skill A' first."
    assert db.task_completed_on(reading, db.task_day()) and not db.task_completed_on(paused, db.task_day())


# ── One change, one undo ──

def test_one_undo_takes_back_the_whole_batch(turn, db):
    say(turn, "add milk eggs and bread to my grocery list", intent=several("list_add", "milk", "eggs", "bread"))
    result = say(turn, "undo that")
    assert result.text == "Undid adding Milk, Eggs and Bread to the grocery list."
    assert items(db) == []


def test_cancel_that_takes_back_the_whole_batch_too(turn, db):
    say(turn, "add call alex and water the plants", intent=several("task_add", "call alex", "water the plants"))
    result = say(turn, "cancel that", intent=Intent("no_change"))
    assert result.text == "Undid adding Call alex and Water the plants." and titles(db) == []


def test_a_row_that_changed_since_blocks_the_whole_undo(turn, db):
    say(turn, "add milk eggs and bread to my grocery list", intent=several("list_add", "milk", "eggs", "bread"))
    db.check_list_item(2)
    result = say(turn, "undo that")
    assert result.text.startswith("Nothing was changed. That can't be undone because")
    assert items(db) == ["Milk", "Bread"] and items(db, checked=1) == ["Eggs"]


def test_a_failed_write_takes_the_others_back_and_says_nothing_was_changed(turn, db, monkeypatch):
    real = brain.registry.call

    def call(name, args):
        if args.get("item") == "eggs":
            raise RuntimeError("disk full")
        return real(name, args)

    monkeypatch.setattr(brain.registry, "call", call)
    result = say(turn, "add milk eggs and bread to my grocery list", intent=several("list_add", "milk", "eggs", "bread"))
    assert result.text == "Nothing was changed. I couldn't save that. Please try again."
    assert items(db) == []


def test_a_batch_reply_never_names_an_item_whose_result_is_missing():
    gate = brain.task_intent.IntentGate("list_add", "list_add", clean_call={"item": "x", "list_name": "grocery"})
    batch = looser.Batch("list_add", [("Milk", gate), ("Eggs", gate)], [], [])
    text = looser.finish_batch(batch, [{"output": "Added Milk to the grocery list.", "is_error": False}], [])
    assert text == "Added Milk to the grocery list. Eggs was not changed."
    nothing = looser.finish_batch(batch, [{"output": None, "is_error": False}], [])
    assert nothing.startswith("Nothing was changed.") and "Added" not in nothing


# ── Timing on a batch of adds ──

def test_trailing_timing_asks_once_and_both_runs_both(turn, db):
    asked = say(turn, "add reading and stretching every day",
                intent=several("task_add", "reading", "stretching", timing="every day"))
    assert asked.text == "Both every day, or just Stretching?" and titles(db) == []
    result = say(turn, "both")
    assert result.text == "Added two daily tasks: Reading and Stretching."
    assert [(row[1], row[2]) for row in db.active_tasks_matching("")] == [("Reading", "daily"), ("Stretching", "daily")]


def test_just_the_last_one_gets_the_timing(turn, db):
    say(turn, "add reading and stretching every day",
        intent=several("task_add", "reading", "stretching", timing="every day"))
    say(turn, "just stretching")
    assert [(row[1], row[2]) for row in db.active_tasks_matching("")] == [("Reading", None), ("Stretching", "daily")]


def test_timing_that_says_both_covers_all(turn, db):
    say(turn, "add reading and stretching both every day",
        intent=several("task_add", "reading", "stretching", timing="every day"))
    assert [row[2] for row in db.active_tasks_matching("")] == ["daily", "daily"]


def test_timing_code_cannot_store_refuses_every_item(turn, db):
    result = say(turn, "add water the plants and call alex in four days",
                 intent=several("task_add", "water the plants", "call alex"))
    assert result.text.startswith("Nothing was changed.") and "in four days" in result.text
    assert titles(db) == []


# ── "Both" as an answer ──

def test_both_as_an_answer_to_a_question_code_asked(turn, db):
    db.add_task("Call Alex", scheduled_for=db.task_day())
    db.add_task("Call Jordan", scheduled_for=db.task_day())
    say(turn, "can you cancel that actually")
    result = say(turn, "both")
    assert result.text == "Stopped tracking: Call Alex and Call Jordan." and titles(db) == []


def test_both_of_three_she_listed_runs_nothing(turn, db):
    for title in ("Call Alex", "Call Jordan", "Water the plants"):
        db.add_task(title, scheduled_for=db.task_day())
    say(turn, "can you cancel that actually")
    result = say(turn, "both")
    assert result.text == "Nothing was changed. I named three, not two." and len(titles(db)) == 3


# ── Continuations ──

def test_also_add_is_one_request_and_follows_the_list(turn, db):
    add_milk(turn)
    result = say(turn, "can you also add eggs", intent=Intent("list_add", "eggs"))
    assert result.text == "Added Eggs to the grocery list." and items(db) == ["Milk", "Eggs"]


def test_as_well_at_the_end_follows_the_list(turn, db):
    add_milk(turn)
    say(turn, "add eggs as well", intent=Intent("task_add", "eggs"))
    assert items(db) == ["Milk", "Eggs"] and titles(db) == []


def test_also_add_several_follows_the_list(turn, db):
    add_milk(turn)
    result = say(turn, "can you also add eggs and bread", intent=several("list_add", "eggs", "bread"))
    assert result.text == "Added Eggs and Bread to the grocery list."


def test_the_list_carries_for_five_minutes_and_not_after(turn, db, monkeypatch):
    add_milk(turn)
    now = looser._clock()
    monkeypatch.setattr(looser, "_clock", lambda: now + looser.NAMED_WINDOW_S + 1)
    say(turn, "can you also add eggs", intent=Intent("task_add", "eggs"))
    assert items(db) == ["Milk"] and titles(db) == ["Eggs"]


def test_to_the_list_follows_it_and_to_my_list_stays_a_task(turn, db):
    add_milk(turn)
    say(turn, "add bread to the list", intent=Intent("list_add", "bread"))
    assert items(db) == ["Milk", "Bread"]
    say(turn, "add call alex to my list", intent=Intent("list_add", "call alex"))
    assert titles(db) == ["Call alex"] and items(db) == ["Milk", "Bread"]


def test_a_second_command_later_in_the_sentence_is_still_two_changes(turn, db):
    db.add_task("Reading", "daily")
    result = say(turn, "add eggs to my grocery list and also mark reading done", intent=Intent("list_add", "eggs"))
    assert result.text == "Nothing was changed. Please ask for one change at a time."
    assert items(db) == []


# ── A bare "add X" right after a list add ──

def test_a_bare_add_that_fits_the_list_goes_to_it_and_says_so(turn, db):
    add_milk(turn)
    result = say(turn, "add bread", intent=Intent("task_add", "bread", place="list"))
    assert result.text == "Added Bread to the grocery list."
    assert items(db) == ["Milk", "Bread"] and titles(db) == []


def test_a_bare_add_that_reads_as_a_chore_is_a_task_and_says_so(turn, db):
    add_milk(turn)
    result = say(turn, "add laundry", intent=Intent("task_add", "laundry", place="tasks"))
    assert result.text == "Added the task: Laundry."
    assert titles(db) == ["Laundry"] and items(db) == ["Milk"]


@pytest.mark.parametrize("place", ["unclear", ""])
def test_an_unclear_place_asks_once_and_writes_nothing(turn, db, place):
    add_milk(turn)
    before = len(changes(db))
    result = say(turn, "add batteries", intent=Intent("task_add", "batteries", place=place))
    assert result.text == "To the grocery list or your tasks?"
    assert len(changes(db)) == before and items(db) == ["Milk"] and titles(db) == []


@pytest.mark.parametrize("answer, on_list", [
    ("the list", True), ("grocery", True), ("the grocery list", True), ("the first one", True),
    ("tasks", False), ("my tasks", False), ("a task", False), ("the second one", False)])
def test_the_answer_runs_that_one_add(turn, db, answer, on_list):
    add_milk(turn)
    say(turn, "add batteries", intent=Intent("task_add", "batteries"))
    result = say(turn, answer)
    if on_list:
        assert result.text == "Added Batteries to the grocery list." and items(db) == ["Milk", "Batteries"]
    else:
        assert result.text == "Added the task: Batteries." and titles(db) == ["Batteries"]


@pytest.mark.parametrize("answer", ["never mind", "what's the weather like"])
def test_any_other_answer_writes_nothing(turn, db, answer):
    add_milk(turn)
    say(turn, "add batteries", intent=Intent("task_add", "batteries"))
    before = len(changes(db))
    say(turn, answer, draft="Sunny.", intent=Intent("no_change"))
    assert len(changes(db)) == before and items(db) == ["Milk"] and titles(db) == []
    assert not looser.has_staged(KEY)


def test_code_overrides_a_list_pick_for_something_to_do(turn, db):
    add_milk(turn)
    result = say(turn, "add call alex", intent=Intent("task_add", "call alex", place="list"))
    assert result.text == "Added the task: Call alex." and items(db) == ["Milk"]


def test_code_overrides_a_list_pick_for_anything_with_timing(turn, db):
    add_milk(turn)
    result = say(turn, "add bread every day", intent=Intent("task_add", "bread", "every day", place="list"))
    assert result.text == "Added the daily task: Bread." and items(db) == ["Milk"]


def test_a_bare_add_never_creates_a_list_or_names_another(turn, db):
    add_milk(turn)
    say(turn, "add bread", intent=Intent("list_add", "bread", place="list"))
    assert lists(db) == ["grocery"]


def test_undo_fixes_a_wrong_guess_either_way(turn, db):
    add_milk(turn)
    say(turn, "add bread", intent=Intent("task_add", "bread", place="list"))
    assert say(turn, "undo that").text == "Undid adding bread to the grocery list."
    assert items(db) == ["Milk"]
    add_milk_again = say(turn, "add laundry", intent=Intent("task_add", "laundry", place="tasks"))
    assert add_milk_again.text == "Added the task: Laundry."
    assert say(turn, "undo that").text == "Undid adding Laundry." and titles(db) == []


def test_outside_the_window_a_bare_add_is_a_task_whatever_the_model_says(turn, db, monkeypatch):
    add_milk(turn)
    now = looser._clock()
    monkeypatch.setattr(looser, "_clock", lambda: now + looser.NAMED_WINDOW_S + 1)
    result = say(turn, "add bread", intent=Intent("task_add", "bread", place="list"))
    assert result.text == "Added the task: Bread." and items(db) == ["Milk"]


def test_after_a_restart_a_bare_add_is_a_task(turn, db):
    add_milk(turn)
    looser.forget()
    say(turn, "add bread", intent=Intent("task_add", "bread", place="list"))
    assert titles(db) == ["Bread"] and items(db) == ["Milk"]


def test_after_a_turn_that_was_not_a_list_turn_a_bare_add_is_a_task(turn, db):
    add_milk(turn)
    say(turn, "add call jordan")
    say(turn, "add bread", intent=Intent("task_add", "bread", place="list"))
    assert titles(db) == ["Call jordan", "Bread"] and items(db) == ["Milk"]


def test_a_bare_batch_with_one_place_for_all_runs(turn, db):
    add_milk(turn)
    result = say(turn, "add eggs and bread", intent=several("task_add", "eggs", "bread", place="list"))
    assert result.text == "Added Eggs and Bread to the grocery list." and titles(db) == []


def test_a_bare_batch_with_two_places_is_refused_as_mixed(turn, db):
    add_milk(turn)
    mixed = Intent("task_add", "", "", False, "", (), (("bread", "", "list"), ("laundry", "", "tasks")))
    result = say(turn, "add bread and laundry", intent=mixed)
    assert result.text == "Nothing was changed. Please ask for one change at a time."
    assert items(db) == ["Milk"] and titles(db) == []


def test_a_bare_batch_with_one_unclear_item_runs_the_rest_and_asks_about_it(turn, db):
    add_milk(turn)
    some = Intent("task_add", "", "", False, "", (), (("eggs", "", "list"), ("batteries", "", "unclear")))
    result = say(turn, "add eggs and batteries", intent=some)
    assert result.text == "Added Eggs to the grocery list. Batteries: to the grocery list or your tasks?"
    assert items(db) == ["Milk", "Eggs"]
    assert say(turn, "tasks").text == "Added the task: Batteries."
