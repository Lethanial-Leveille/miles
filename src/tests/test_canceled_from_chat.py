"""A chat or voice request to mark a tutoring session Canceled gets one fixed
refusal from code, on both channels, with no intent step and no model call.
Offline, fake names only."""

import asyncio

import pytest

import evallo_tools
from test_task_intent import block, turn  # noqa: F401  (turn is a fixture)
from tools import ToolNotice
from voice_action_safety import claims_action

FIRES = [
    "Mark Alex's 4:15 session from yesterday as canceled in Evallo",
    # The same request as speech arrives: lower case, the time in words, British spelling.
    "mark alex's four fifteen session from yesterday as cancelled in evallo",
]

DOES_NOT_FIRE = [
    "cancel reading",
    "cancel my tutoring prep task",
    "cancel that",
    "cancel the reminder",
    "did Alex's session get canceled?",
    "cancel Jordan's Thursday session",
]


@pytest.mark.parametrize("text", FIRES)
def test_marking_a_session_canceled_is_caught(text):
    assert evallo_tools.asks_to_cancel_session(text)


@pytest.mark.parametrize("text", DOES_NOT_FIRE)
def test_other_cancels_and_a_status_question_are_not_caught(text):
    assert not evallo_tools.asks_to_cancel_session(text)


def test_the_refusal_points_to_the_follow_up_and_reads_as_no_claim():
    text = evallo_tools.CANCELED_FROM_CHAT
    assert "follow up question" in text and "Nothing was changed." in text
    assert not claims_action(text)
    assert "?" not in text


@pytest.mark.parametrize("channel, device", [("voice", "pi"), ("text", "app")])
@pytest.mark.parametrize("text", FIRES)
def test_both_channels_answer_with_the_fixed_refusal_and_no_model_call(turn, db, channel, device, text):
    # The round would stage a Canceled if the model were ever asked.
    staged = block("set_session_status", {"student_first_name": "Alex", "start": "2026-11-28T16:15",
                                          "status": "Canceled", "dry_run": False})
    result = asyncio.run(turn.run(text, [staged], channel=channel, device=device))
    assert result.text == evallo_tools.CANCELED_FROM_CHAT
    assert turn.intent_calls == []       # no intent step
    assert turn.offered == []            # no model call, so no tool was ever offered
    if channel == "voice":
        assert "".join(turn.audio) == evallo_tools.CANCELED_FROM_CHAT


def test_a_cancel_that_is_not_caught_keeps_its_normal_turn(turn, db):
    result = asyncio.run(turn.run("cancel Jordan's Thursday session", [], draft="Which one?"))
    assert turn.intent_calls == ["cancel Jordan's Thursday session"]   # its normal intent step
    assert result.text != evallo_tools.CANCELED_FROM_CHAT


def test_the_tool_refuses_canceled_with_the_same_words():
    with pytest.raises(ToolNotice) as exc:
        evallo_tools.set_session_status("Alex", "2026-11-28T16:15", "Canceled", dry_run=False)
    notice = str(exc.value)
    assert notice == evallo_tools.CANCELED_TOOL_NOTICE
    assert "Nothing was changed" not in notice and "nothing else" not in notice
    assert "Canceled was not changed" in notice
    assert not claims_action(notice)


def test_the_refusal_cancels_a_speculative_call_already_started(turn, db):
    class Spec:
        cancelled = 0

        def cancel(self):
            self.cancelled += 1

    import brain
    spec = Spec()
    text = FIRES[1]
    # turn.run does not take a speculation, so call the entry point the same way it does.
    result = asyncio.run(brain.ask_nova_async(text, tier="hokage", channel="voice", device="pi",
                                              speculation=spec))
    assert result.text == evallo_tools.CANCELED_FROM_CHAT
    assert spec.cancelled == 1
