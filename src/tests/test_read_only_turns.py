"""A question or a lookup is a read only turn. Offline, fake names only.

On Nov 28 2026 "What's on my list for today" was answered "I could not confirm the
result of that action": the model fetched the list, then called cancel_reminder
for a task name it saw in it, the call failed, and its failure text was spoken in
place of the list. A read gets no tool above the READ tier, and when a mutating
call is refused anyway the answer is what the reads already fetched."""

import asyncio

import pytest

import brain
import task_intent
from task_intent import Intent
from test_task_intent import Stream, block, turn  # noqa: F401  (turn is a fixture)
from tools import Permission, registry
from voice_action_safety import NOT_ASKED

LIST_TEXT = "Still to do today: Reading, Water the cactus, Stretching."


# ── What counts as a read ──

@pytest.mark.parametrize("text", [
    "What's on my list for today", "what is on my calendar", "Did I add eggs?", "What reminders do I have",
    "Is the dentist on Friday", "How's my workout today", "tell me what is on my list",
    "Tell me about my day", "show me my calendar", "Show me my tasks", "read me my list",
    "give me my schedule", "give me the weather", "list my tasks", "please show me my list",
    "can you tell me what's on my list", "could you show me my calendar", "Please tell me what is on my list",
    "do you remember my locker code",
])
def test_a_question_or_a_lookup_is_a_read(text):
    assert task_intent.is_read_request(text)


@pytest.mark.parametrize("text", [
    "Add dentist Friday at 3 to my calendar", "put lunch on my calendar tomorrow", "Remember that my locker code changed",
    "delete the dentist event", "move my meeting to Thursday", "text mom I'm running late",
    "Can you cancel that actually", "tell me at five to call the bank", "remind me at five to call the bank",
    "set a timer for ten minutes", "add eggs to my grocery list", "could you add eggs to my list",
    # A change worded as a question keeps the tools it always had.
    "Is there a way to put lunch on my calendar", "Any chance you can remember my locker code",
    "Do you think you could text Alex I'm late", "would you mind adding eggs to my list",
    "would it be possible to move my meeting to Thursday", "How about you set a timer for five minutes",
    # A read with a change added to it is not a read.
    "what's on my list and add milk", "what is on my calendar then remind me at five",
])
def test_a_request_to_change_something_is_not(text):
    assert not task_intent.is_read_request(text)


# ── The gate ──

def test_a_read_gate_offers_nothing_at_all():
    gate = task_intent.no_change_gate(question=True, read_only=True)
    assert gate.read_only and not gate.others
    for name in ("remember", "cancel_reminder", "set_timer", "set_reminder", "delete_calendar_event",
                 "task_add", "list_add", "confirm_pending_action", "send_imessage"):
        assert not gate.offers(name) and not gate.permits(name, {})


def test_a_gate_that_is_not_a_read_is_as_it_was():
    gate = task_intent.no_change_gate(question=False)
    assert gate.others and not gate.read_only
    assert gate.offers("remember") and gate.offers("delete_calendar_event")
    assert not gate.offers("task_add")                       # the covered tools stay hidden


def _offered_names(turn):
    return {schema["name"] for schema in turn.offered[0]}


def _above_read(names):
    return {n for n in names if n in registry and registry.get(n).permission is not Permission.READ}


@pytest.mark.parametrize("text", [
    "what do I have left to do today", "what's on my calendar today", "did I add eggs", "what reminders do I have",
    "tell me what is on my list", "show me my calendar"])
@pytest.mark.parametrize("device,channel", [("app", "voice"), ("app", "text"), ("pi", "voice")])
def test_a_read_is_offered_no_tool_above_read_including_timers(turn, text, device, channel):
    asyncio.run(turn.run(text, [], intent=Intent("no_change"), device=device, channel=channel))
    names = _offered_names(turn)
    assert names, "the read tools are still offered"
    assert _above_read(names) <= {"dismiss", "ignore", "stop"}, sorted(_above_read(names))
    assert not names & {"set_timer", "set_reminder", "cancel_reminder", "remember", "list_add", "task_add"}


@pytest.mark.parametrize("text", [
    "Is there a way to put lunch on my calendar", "Any chance you can remember my locker code",
    "Do you think you could text Alex I'm late"])
def test_a_change_worded_as_a_question_keeps_its_tools(turn, text):
    asyncio.run(turn.run(text, [], intent=Intent("no_change")))
    names = _offered_names(turn)
    assert {"create_calendar_event", "delete_calendar_event"} <= names
    assert not gate_hides_everything(turn)


def gate_hides_everything(turn):
    return not _above_read(_offered_names(turn))


def test_the_read_tools_are_still_there(turn):
    asyncio.run(turn.run("what do I have left to do today", [], intent=Intent("no_change")))
    assert {"tasks_today", "get_weather"} <= _offered_names(turn)


@pytest.mark.parametrize("text", [
    "remember that my cat is Sam", "put a meeting on my calendar tomorrow", "delete the dentist appointment on monday"])
def test_a_change_that_is_not_a_task_keeps_its_tools(turn, text):
    asyncio.run(turn.run(text, [], intent=Intent("no_change")))
    names = _offered_names(turn)
    assert {"remember", "delete_calendar_event"} <= names
    assert not names & {"task_add", "task_complete", "archive_task", "task_skip_today", "set_timer", "set_reminder",
                        "list_add", "list_check"}


# ── A call to a tool that was not offered, in any round ──

def _patch_registry(monkeypatch, ran):
    outputs = {"tasks_today": LIST_TEXT}

    def call(name, args):
        ran.append((name, args))
        return outputs.get(name, False)           # a mutating call that finds nothing returns falsy

    monkeypatch.setattr(brain.registry, "call", call)


def test_the_incident_the_list_is_the_answer_not_the_refusal(turn, monkeypatch):
    ran = []
    _patch_registry(monkeypatch, ran)
    result = asyncio.run(turn.run(
        "What's on my list for today", [block("tasks_today")], intent=Intent("no_change"),
        more=[Stream([block("cancel_reminder", {"content": "Stretching"})]), Stream([], draft="unused")],
        device="app", channel="voice"))
    assert [name for name, _ in ran] == ["tasks_today"], "the mutating call never ran"
    assert result.text == LIST_TEXT
    assert "could not confirm" not in result.text and "Nothing was changed" not in result.text


def test_a_mutating_call_in_the_first_round_beside_a_read_gives_the_read(turn, monkeypatch):
    ran = []
    _patch_registry(monkeypatch, ran)
    result = asyncio.run(turn.run(
        "what do I have left to do today",
        [block("tasks_today"), block("cancel_reminder", {"content": "Stretching"}, id="b")],
        intent=Intent("no_change"), device="app", channel="text"))
    assert [name for name, _ in ran] == ["tasks_today"]
    assert result.text == LIST_TEXT


@pytest.mark.parametrize("tool,args", [
    ("set_timer", {"amount": 5, "unit": "minutes"}), ("remember", {"content": "x"}),
    ("delete_calendar_event", {"title": "dentist", "day": "monday"}), ("set_reminder", {"content": "x", "when": "5pm"})])
def test_every_kind_of_tool_above_read_is_refused_on_a_read(turn, monkeypatch, tool, args):
    ran = []
    _patch_registry(monkeypatch, ran)
    result = asyncio.run(turn.run("what do I have left to do today", [block("tasks_today"), block(tool, args, id="b")],
                                  intent=Intent("no_change")))
    assert tool not in [name for name, _ in ran]
    assert result.text == LIST_TEXT


def test_with_nothing_fetched_the_refusal_is_still_spoken(turn, monkeypatch):
    ran = []
    _patch_registry(monkeypatch, ran)
    result = asyncio.run(turn.run("what do I have left to do today", [block("cancel_reminder", {"content": "x"})],
                                  intent=Intent("no_change")))
    assert ran == [] and NOT_ASKED in result.text


def test_a_change_that_is_asked_for_still_speaks_its_refusal(turn, monkeypatch):
    # Not a read: the answer to a refused change is the refusal, never an unrelated read.
    ran = []
    _patch_registry(monkeypatch, ran)
    result = asyncio.run(turn.run("delete the dentist appointment on monday",
                                  [block("tasks_today"), block("task_add", {"title": "x"}, id="b")],
                                  intent=Intent("no_change")))
    assert "task_add" not in [name for name, _ in ran]
    assert result.text != LIST_TEXT and "Nothing was changed" in result.text


# ── The helpers ──

def _result(name, output, error=False, args=None):
    return {"block": block(name, args or {}), "output": output, "is_error": error}


def test_read_outputs_are_the_successful_speakable_read_results_in_order():
    results = [_result("tasks_today", "A."), _result("cancel_reminder", "x", True), _result("get_weather", "B."),
               _result("tasks_today", "", False), _result("list_show", "oops", True), _result("list_show", "C.")]
    # get_weather is a read but its text is for the model, so it is not spoken as it stands.
    assert brain._read_outputs(results) == ["A.", "C."]
    assert brain.SPEAKABLE_READS == {"tasks_today", "list_show", "pauses_read", "week_read", "steps_read"}


def test_the_answer_is_the_reads_only_for_a_read_gate_with_every_change_refused():
    gate = task_intent.no_change_gate(question=True, read_only=True)
    refused = [_result("cancel_reminder", "I could not confirm the result of that action.", True)]
    assert brain._answer_from_reads(gate, refused, ["A.", "A.", "B."]) == "A. B."
    assert brain._answer_from_reads(gate, refused, []) is None
    assert brain._answer_from_reads(task_intent.no_change_gate(), refused, ["A."]) is None
    assert brain._answer_from_reads(None, refused, ["A."]) is None
    assert brain._answer_from_reads(gate, [_result("cancel_reminder", "done", False)], ["A."]) is None
    assert brain._answer_from_reads(gate, refused, []) is None


def test_a_long_answer_is_cut_at_a_sentence_end_not_in_a_word():
    sentence = "Still to do today is the reading of the long book. "
    text = sentence * 30
    cut = brain._cut_at_sentence(text, 700)
    assert len(cut) <= 700 and cut.endswith("book.") and cut == text[:len(cut)]
    assert brain._cut_at_sentence("short.", 700) == "short."
    # No sentence end to use: a word end, never half a word.
    assert brain._cut_at_sentence("word " * 300, 700).endswith("word.")
    assert len(brain._cut_at_sentence("word " * 300, 700)) <= 701
