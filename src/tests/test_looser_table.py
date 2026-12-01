"""Looser wording, step one: the referent table, the new intent fields and the
wider flag (docs/work/looser-wording-contract.md 3.1 and 3.2). Offline, made up names."""

import asyncio
from types import SimpleNamespace

import pytest

import brain
import looser
import task_changes
import task_intent
from task_intent import Intent
from test_task_intent import REAL_REQUEST, Stream, block, turn  # noqa: F401  (turn is a fixture)

KEY = ("pi", None)
COVERED = {"task_add", "task_complete", "archive_task", "task_skip_today", "list_add", "list_check",
           "set_timer", "set_reminder"}


@pytest.fixture
def clock(monkeypatch):
    now = {"t": 1000.0}
    monkeypatch.setattr(looser, "_clock", lambda: now["t"])
    return now


def _message(payload):
    return SimpleNamespace(content=[SimpleNamespace(type="tool_use", name="record_intent", input=payload)])


BASE = {"action": "task_archive", "target": "", "timing": "", "more_than_one_change": False}


# ── The new intent fields ──

def test_the_parser_reads_the_optional_fields():
    intent = task_intent.parse_intent(_message({
        **BASE, "refers_to": ["n1"], "place": "list",
        "items": [{"target": "milk"}, {"target": "eggs", "timing": "every day", "place": "tasks"}]}))
    assert intent.refers == ("n1",) and intent.place == "list"
    assert intent.items == (("milk", "", ""), ("eggs", "every day", "tasks"))


def test_an_intent_without_them_reads_as_before():
    intent = task_intent.parse_intent(_message(BASE))
    assert intent.refers == () and intent.items == () and intent.place == ""


@pytest.mark.parametrize("extra", [
    {"refers_to": "n1"}, {"refers_to": [1]}, {"items": "milk"}, {"items": [{"timing": "x"}]},
    {"items": [{"target": 3}]}, {"place": 7}])
def test_a_field_of_the_wrong_shape_is_a_reply_that_cannot_be_trusted(extra):
    assert task_intent.parse_intent(_message({**BASE, **extra})) is None


@pytest.mark.parametrize("place", ["hardware", "grocery list", "LIST "])
def test_a_place_that_is_not_one_of_the_three_reads_as_unclear(place):
    assert task_intent.parse_intent(_message({**BASE, "place": place})).place == "unclear"


def test_the_intent_call_is_given_the_table_after_the_message(db):
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        return _message(BASE)

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    token = task_intent.INTENT_CONTEXT.set("About the conversation so far:\nn1: task 'Call Alex'")
    try:
        asyncio.run(REAL_REQUEST(client, "cancel that"))
    finally:
        task_intent.INTENT_CONTEXT.reset(token)
    content = seen["messages"][0]["content"]
    assert content.startswith("cancel that") and "n1: task 'Call Alex'" in content
    assert "refers_to" in seen["system"]


def test_without_a_table_the_call_is_what_it_was(db):
    seen = {}
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: seen.update(kw) or _message(BASE)))
    asyncio.run(REAL_REQUEST(client, "cancel reading"))
    assert seen["messages"][0]["content"] == "cancel reading"


# ── The table ──

def test_lines_come_in_order_pending_change_then_named_newest_first(db, clock):
    alex = db.add_task("Call Alex")
    jordan = db.add_task("Call Jordan")
    token = looser.begin_turn()
    try:
        db.add_task("Stretching", "daily")
        looser.remember(KEY, "add stretching every day", "Added the daily task: Stretching.", "hokage")
    finally:
        looser.end_turn(token)
    clock["t"] += 20
    looser.remember(KEY, "is call alex on my list", "Do you mean Call Alex or Call Jordan?", "hokage")
    lines = looser.table(KEY, "hokage")
    assert [line.key for line in lines] == ["p", "c", "n1", "n2", "n3"]
    assert lines[1].title == "adding Stretching"
    assert [(line.kind, line.id) for line in lines[2:4]] == [("task", alex), ("task", jordan)]
    assert lines[4].title == "Stretching"


def test_named_things_age_out_at_five_minutes_and_the_change_at_ten(db, clock):
    token = looser.begin_turn()
    try:
        db.add_task("Call Alex")
        looser.remember(KEY, "add call alex", "Added the task: Call Alex.", "hokage")
    finally:
        looser.end_turn(token)
    clock["t"] += 301
    assert [line.key for line in looser.table(KEY, "hokage")] == ["c"]
    clock["t"] += 300
    assert looser.table(KEY, "hokage") == []


def test_the_table_is_capped_at_twelve_lines(db, clock):
    titles = [f"Errand number {word}" for word in
              "one two three four five six seven eight nine ten eleven twelve thirteen fourteen".split()]
    for title in titles:
        db.add_task(title)
    looser.remember(KEY, "what is on my list", "Still to do today: " + ", ".join(titles) + ".", "hokage")
    lines = looser.table(KEY, "hokage")
    assert len(lines) == looser.MAX_LINES
    assert len(looser.context_text(lines)) <= looser.MAX_CHARS


def test_another_conversation_or_speaker_never_sees_the_lines(db, clock):
    db.add_task("Call Alex")
    looser.remember(KEY, "add call alex", "Added the task: Call Alex.", "hokage")
    assert looser.table(("app", "someone"), "hokage") == []
    assert looser.table(KEY, "chunin") == []


def test_a_tap_in_the_app_is_never_the_change(db, clock):
    token = looser.begin_turn()
    try:
        with task_changes.origin("app"):
            db.add_task("Call Alex")
        looser.remember(KEY, "hello", "Hi.", "hokage")
    finally:
        looser.end_turn(token)
    assert all(line.kind != "change" for line in looser.table(KEY, "hokage"))


def test_an_undone_change_is_no_longer_the_change(db, clock):
    token = looser.begin_turn()
    try:
        db.add_task("Call Alex")
        looser.remember(KEY, "add call alex", "Added the task: Call Alex.", "hokage")
    finally:
        looser.end_turn(token)
    assert looser.newest_change(KEY, "hokage") is not None
    task_changes.undo()
    assert looser.newest_change(KEY, "hokage") is None


def test_a_longer_title_wins_over_the_shorter_one_inside_it(db):
    db.add_task("Call the bank")
    back = db.add_task("Call the bank back")
    assert [(ref.kind, ref.id) for ref in looser.named_in("did I call the bank back")] == [("task", back)]


# ── Keys the model returns ──

LINES = [looser.Ref("c", "change", 4, "adding Stretching"), looser.Ref("n1", "task", 7, "Call Alex")]


def test_a_key_code_did_not_offer_is_refused():
    verdict = looser.check_keys(Intent("task_archive", refers=("n9",)), LINES)
    assert verdict.kind == "refuse" and verdict.text == looser.UNREADABLE


def test_a_key_with_a_different_named_target_is_refused():
    verdict = looser.check_keys(Intent("task_archive", "Call Jordan", refers=("n1",)), LINES)
    assert verdict.kind == "refuse" and verdict.text.startswith("Nothing was changed.")


def test_a_key_with_a_pronoun_or_its_own_title_is_accepted():
    assert looser.check_keys(Intent("task_archive", "it", refers=("n1",)), LINES) is None
    assert looser.check_keys(Intent("task_archive", "call alex", refers=("n1",)), LINES) is None
    assert looser.check_keys(Intent("task_archive", "Call Alex"), LINES) is None


def test_an_unknown_key_ends_the_turn_with_nothing_written(turn, db):
    db.add_task("Call Alex")
    result = asyncio.run(turn.run("cancel that", intent=Intent("task_archive", refers=("n4",))))
    assert result.text == looser.UNREADABLE
    assert len(db.active_tasks_matching("")) == 1


# ── Which turns get the intent step ──

@pytest.mark.parametrize("text", [
    "take off stretching", "take stretching off the list", "get rid of the bank one", "never mind",
    "scratch that", "nix it", "toss that one", "knock off stretching", "postpone it", "unschedule it"])
def test_the_new_verbs_flag_the_turn(db, text):
    assert looser.flags(text, KEY, "hokage")


def test_a_one_word_title_flags_only_a_short_message(db):
    db.add_task("Reading", "daily")
    assert looser.flags("reading again", KEY, "hokage")
    assert not looser.flags("I was thinking that reading more history would be good for me", KEY, "hokage")


def test_a_longer_title_flags_wherever_it_is_said(db):
    db.add_task("Call Alex")
    assert looser.flags("so about that thing where I have to call alex before the weekend", KEY, "hokage")


def test_a_short_message_right_after_a_change_turn_is_flagged(db, clock):
    assert not looser.flags("the blue one", KEY, "hokage")
    looser.remember(KEY, "add call alex", "Added the task: Call Alex.", "hokage", flagged=True)
    assert looser.flags("the blue one", KEY, "hokage")
    assert looser.flags("well I was thinking about it and I am not so sure that was right", KEY, "hokage")
    assert not looser.flags("well I was thinking about the weather and whether to go for a long walk", KEY, "hokage")
    clock["t"] += 301
    assert not looser.flags("the blue one", KEY, "hokage")


def test_a_turn_nothing_flags_is_still_offered_no_mutating_tool(turn, db):
    asyncio.run(turn.run("that sounds like a fine afternoon to me", draft="It does."))
    assert turn.intent_calls == []
    assert not {schema["name"] for schema in turn.offered[0]} & COVERED


def test_a_loosely_flagged_turn_the_model_calls_no_change_is_an_ordinary_turn(turn, db):
    db.add_task("Call Alex")
    result = asyncio.run(turn.run("I guess call alex can wait a bit", draft="It can.",
                                  intent=Intent("no_change")))
    assert turn.intent_calls == ["I guess call alex can wait a bit"]
    offered = {schema["name"] for schema in turn.offered[0]}
    assert not offered & COVERED and "remember" not in offered
    assert result.text == "It can."


def test_a_question_that_names_a_task_is_not_loosely_flagged(turn, db):
    db.add_task("Stretching", "daily")
    asyncio.run(turn.run("how long is stretching", draft="About ten minutes."))
    assert turn.intent_calls == []


# ── The journal ──

def test_the_journal_line_carries_keys_and_a_count_never_the_table(capsys):
    intent = Intent("task_archive", "", refers=("n1",), items=(("milk", "", ""), ("eggs", "", "")),
                    place="list")
    brain._log_app_turn("text", intent, SimpleNamespace(kind="act", text=""), 12.0)
    line = capsys.readouterr().out
    assert 'refers="n1"' in line and "items=2" in line and 'place="list"' in line
    assert "Call Alex" not in line and "conversation so far" not in line
