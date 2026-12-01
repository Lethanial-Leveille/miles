""""schedule X" and "unschedule X" by voice and chat (piece B of
docs/work/pause-schedules-coach-contract.md). Offline, with a fake model, a fake
calendar and made up items only (Run B, Course E, Rope D)."""

import asyncio
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest

import database
import looser
import placement
import placement_intent
import task_intent
from fake_google import install
from task_intent import Intent
from test_task_intent import block, turn  # noqa: F401  (turn is a fixture)

# Wednesday Nov 25 2026, 07:00 in New York.
SEVEN_UTC = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc)
TODAY = "2026-11-25"


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(database, "_utc_now", lambda: SEVEN_UTC)
    monkeypatch.setattr(placement.config, "PLACEMENT_BEDTIME", "00:00")
    monkeypatch.setattr(placement.config, "PLACEMENT_WAKE", "09:00")
    placement_intent.forget(True)
    yield
    placement_intent.forget(True)


@pytest.fixture
def cal(monkeypatch, db):
    return install(monkeypatch)


def say(turn, words, intent=None):
    return asyncio.run(turn.run(words, [], intent=intent))


def rows(sql, *args):
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


def settings(task):
    return rows("SELECT placed, duration_min, window_start, window_end FROM tasks WHERE id = ?", task)[0]


def active():
    return rows("SELECT * FROM placements WHERE state = 'active' ORDER BY id")


def test_the_looser_table_has_a_row_for_each_placement_action():
    for action in placement_intent.ACTIONS:
        assert action in task_intent.ACTIONS and looser.ACTION_RULES[action] == ("task", False, "place")
    assert looser.TAKES_REFERENCE >= set(placement_intent.ACTIONS)


def test_schedule_asks_how_long_then_places_it(turn, db, cal):
    task = db.add_task("Run B", "daily", category="workout")
    asked = say(turn, "schedule Run B", Intent("place_set", "Run B"))
    assert asked.text == "Nothing was changed. How long does it take?"
    assert settings(task)["placed"] == 0 and active() == []
    done = say(turn, "45 minutes")
    assert done.text == ("Okay. I'll keep forty five minutes for Run B on your calendar, between seven AM and "
                         "nine PM, on the days it's due.")
    assert settings(task) == {"placed": 1, "duration_min": 45, "window_start": None, "window_end": None}
    # The run after the write put today's block on the MILES calendar.
    assert [r["day"] for r in active()] == ["2026-11-25", "2026-11-26", "2026-11-27"]


def test_an_answer_in_one_conversation_never_schedules_anothers_item(db, cal):
    # Review, Nov 30 2026: the waiting plan is kept per conversation.
    import threading
    from types import SimpleNamespace

    import pending_action
    from datetime import date
    run_b = db.add_task("Run B", "daily", category="workout")
    rope = db.add_task("Rope D", "daily", category="workout")
    today = date.fromisoformat(TODAY)

    def in_conversation(scope, fn):
        with pending_action.committed_turn(scope, "hokage", "x", threading.Event()):
            return fn()

    first, second = ("app", "text", "fake-actor", "c1"), ("app", "text", "fake-actor", "c2")
    asked = in_conversation(first, lambda: placement_intent._schedule(Intent("place_set", "Run B"),
                                                                        "schedule Run B", today))
    assert asked.kind == "ask"
    in_conversation(second, lambda: placement_intent._schedule(Intent("place_set", "Rope D"),
                                                               "schedule Rope D", today))
    answer = SimpleNamespace(question="How long does it take?", answer="45 minutes", earlier="")
    verdict = in_conversation(first, lambda: placement_intent.answer(answer, today))
    assert verdict.kind == "act" and verdict.gate.plan["target_id"] == run_b
    verdict = in_conversation(second, lambda: placement_intent.answer(answer, today))
    assert verdict.kind == "act" and verdict.gate.plan["target_id"] == rope


def test_an_item_with_no_default_window_is_asked_for_one(turn, db, cal):
    task = db.add_task("Course E", "daily", category="reading")
    assert say(turn, "schedule Course E", Intent("place_set", "Course E")).text == \
        "Nothing was changed. How long does it take?"
    assert say(turn, "half an hour").text == "Nothing was changed. Between what times?"
    assert settings(task)["placed"] == 0
    done = say(turn, "6 to 8 pm")
    assert done.text.startswith("Okay. I'll keep thirty minutes for Course E on your calendar, between six PM")
    assert settings(task) == {"placed": 1, "duration_min": 30, "window_start": "18:00", "window_end": "20:00"}


def test_one_sentence_with_everything_places_at_once(turn, db, cal):
    task = db.add_task("Course E", "daily", category="reading")
    done = say(turn, "schedule Course E for 30 minutes between 6 and 8", Intent("place_set", "Course E"))
    assert done.text.startswith("Okay.")
    # No AM or PM: the reading while he is awake (six to eight in the evening).
    assert settings(task)["window_start"] == "18:00"


def test_an_ambiguous_window_asks_and_writes_nothing(turn, db, cal):
    task = db.add_task("Course E", "daily", category="reading")
    asked = say(turn, "schedule Course E for 30 minutes between 10 and 11", Intent("place_set", "Course E"))
    assert asked.text.endswith("Between what times?") and settings(task)["placed"] == 0
    done = say(turn, "10 to 11 am")
    assert done.text.startswith("Okay.") and settings(task)["window_start"] == "10:00"


def test_never_mind_to_the_question_writes_nothing(turn, db, cal):
    task = db.add_task("Run B", "daily", category="workout")
    say(turn, "schedule Run B", Intent("place_set", "Run B"))
    said = say(turn, "never mind")
    assert "Nothing was changed" in said.text and settings(task)["placed"] == 0


def test_unschedule_removes_the_blocks_and_undo_brings_them_back(turn, db, cal):
    task = db.add_task("Run B", "daily", category="workout")
    say(turn, "schedule Run B for 45 minutes", Intent("place_set", "Run B"))
    assert len(active()) == 3
    done = say(turn, "unschedule Run B", Intent("place_clear", "Run B"))
    assert done.text == "Okay. Run B is off your calendar from now on."
    assert settings(task)["placed"] == 0 and active() == [] and cal.events[placement_calendar()] == {}
    undone = say(turn, "undo", Intent("task_undo"))
    assert undone.text.startswith("Undid unscheduling Run B")
    assert settings(task)["placed"] == 1 and len(active()) == 3


def test_done_by_voice_takes_todays_block_off(turn, db, cal):
    task = db.add_task("Run B", "daily", category="workout")
    say(turn, "schedule Run B for 45 minutes", Intent("place_set", "Run B"))
    asyncio.run(turn.run("I did Run B", [block("task_complete", {"task": "Run B"})],
                         intent=Intent("task_complete", "Run B")))
    assert db.task_completed_on(task, TODAY)
    assert [r["day"] for r in active()] == ["2026-11-26", "2026-11-27"]


def test_undo_of_schedule_takes_the_blocks_off(turn, db, cal):
    task = db.add_task("Run B", "daily", category="workout")
    say(turn, "schedule Run B for an hour", Intent("place_set", "Run B"))
    assert settings(task)["duration_min"] == 60 and active()
    say(turn, "undo", Intent("task_undo"))
    assert settings(task)["placed"] == 0 and active() == []


def test_unschedule_of_something_not_scheduled_changes_nothing(turn, db, cal):
    db.add_task("Run B", "daily", category="workout")
    said = say(turn, "unschedule Run B", Intent("place_clear", "Run B"))
    assert said.text == "Nothing was changed. Run B isn't on your calendar."


def test_already_scheduled_the_same_way_changes_nothing(turn, db, cal):
    db.add_task("Run B", "daily", category="workout")
    say(turn, "schedule Run B for 45 minutes", Intent("place_set", "Run B"))
    said = say(turn, "schedule Run B", Intent("place_set", "Run B"))
    assert said.text == "Nothing was changed. Run B is already on your calendar."


def test_a_new_length_on_a_scheduled_item_is_a_change(turn, db, cal):
    task = db.add_task("Run B", "daily", category="workout")
    say(turn, "schedule Run B for 45 minutes", Intent("place_set", "Run B"))
    said = say(turn, "schedule Run B for an hour and a half", Intent("place_set", "Run B"))
    assert said.text.startswith("Okay. I'll keep an hour and a half for Run B") and settings(task)["duration_min"] == 90


def test_a_length_and_a_window_the_model_also_recorded_places_it(turn, db, cal):
    # Dec 1 2026, live: the model's timing plus the two clauses read in code
    # were joined into one string, which never appears in what he said, so
    # "10 AM" looked uncaptured and the request was refused.
    task = db.add_task("Conditioning", "daily", category="cardio")
    done = say(turn, "Schedule conditioning for an hour between 10 AM and 9 PM",
               Intent("place_set", "Conditioning", "an hour between 10 AM and 9 PM"))
    assert done.text.startswith("Okay."), done.text
    assert settings(task) == {"placed": 1, "duration_min": 60, "window_start": "10:00", "window_end": "21:00"}


def test_a_time_the_intent_did_not_capture_writes_nothing(turn, db, cal):
    task = db.add_task("Run B", "daily", category="workout")
    said = say(turn, "schedule Run B for 45 minutes at 5pm", Intent("place_set", "Run B", "for 45 minutes"))
    assert said.text.startswith("Nothing was changed.") and settings(task)["placed"] == 0


def test_a_misread_action_is_routed_by_his_words(turn, db, cal):
    task = db.add_task("Run B", "daily", category="workout")
    said = say(turn, "schedule Run B for 45 minutes", Intent("reminder", "Run B", "for 45 minutes"))
    assert said.text.startswith("Okay.") and settings(task)["placed"] == 1


def test_schedule_with_a_new_event_name_is_not_a_placement():
    assert placement_intent.precedence("schedule a dentist visit Friday at 3") is None


def test_unschedule_is_always_a_placement():
    assert placement_intent.precedence("unschedule Run B") == "place_clear"


@pytest.mark.parametrize("words,minutes", [
    ("45 minutes", 45), ("an hour", 60), ("1 hour", 60), ("half an hour", 30), ("an hour and a half", 90),
    ("1.5 hours", 90), ("2 hours and 15 minutes", 135), ("forty five minutes", 45), ("90 min", 90)])
def test_durations_are_read_in_code(words, minutes):
    assert placement_intent.duration_minutes(words) == minutes


@pytest.mark.parametrize("words,window", [
    ("between 6 and 8 pm", ("18:00", "20:00")), ("from 6 to 8 pm", ("18:00", "20:00")),
    ("between 6 and 8", ("18:00", "20:00")), ("between 11 and 1 pm", ("11:00", "13:00")),
    ("between 7 am and noon", ("07:00", "12:00")), ("between 18:00 and 20:30", ("18:00", "20:30")),
    ("between 8 and 6 pm", ("08:00", "18:00")), ("between 10 and 11", None), ("between 8 pm and 6 pm", None)])
def test_windows_are_read_in_code(words, window):
    found, _problem = placement_intent.window_of(placement_intent._WINDOW.search(words))
    assert found == window


def placement_calendar():
    from fake_calendar import MILES
    return MILES
