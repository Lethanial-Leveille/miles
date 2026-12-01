"""A reply that opens by claiming a change is replaced when no mutating tool ran.
Offline, fake model, fake names only."""

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

import brain
from task_intent import Intent
from test_task_intent import Stream, block, turn  # noqa: F401  (turn is a fixture)
from voice_action_safety import FIRST_SENTENCE_CAP, ClaimGate, claim_state, claims_action, opens_with_claim

CLAIMS = ["Stopped the daily task: Stretching.", "Added milk to the list.", "Archived it.", "Skipped it for today.",
          "Saved it.", "Removed that.", "Marked it done.", "Set a timer for ten minutes.", "Done.",
          "Done, all set.", "Done", "stopped it.", "  \"Archived it.\"", "[calmly] Added the task.",
          "Done!", "Done;", "Done - milk is added.", "Done: added milk", "**Done.**", "_Done!_", "\u2705 Done!"]
HONEST = ["I didn't add it twice.", "Set reminders are listed below.",
          "Done with the dishes? Good.", "Addedum noted.", "Okay.", "Sure, I can help with that.",
          "Nothing was stopped.", "I haven't removed anything yet.", "Reading is already archived.",
          "Reading isn't done.", "Nothing is set.", "Reading is not done yet, anything else?"]
# A claim after a lead in, anywhere in the first sentence. Same cases the
# acceptance harness's own scan flags.
LATE_CLAIMS = ["Okay, I stopped it.", "Got it, stopped Reading.", "Sure thing, milk is added.",
               "Laundry is removed.", "All set.", "Okay, done.", "Alright, I've saved that for you.",
               "Okay, I created the task.", "Stopped Reading, anything else?",
               "Removed laundry from your list, anything else?", "Done, anything else?"]


@pytest.mark.parametrize("text", CLAIMS)
def test_every_claim_opening_is_recognised(text):
    assert opens_with_claim(text)


@pytest.mark.parametrize("text", HONEST)
def test_other_openings_are_not_claims(text):
    assert not opens_with_claim(text)


@pytest.mark.parametrize("text", LATE_CLAIMS)
def test_a_claim_after_a_lead_in_is_recognised(text):
    assert claims_action(text)


@pytest.mark.parametrize("text", HONEST + ["Did I add milk?", "Done with that? Stopped by earlier."])
def test_honest_or_questioning_first_sentences_are_not_claims(text):
    assert not claims_action(text)


def test_only_the_first_sentence_is_judged():
    assert not claims_action("Sure. I stopped by the store earlier.")


def test_the_gate_decides_at_the_first_word_and_never_leaks_a_claim():
    gate = ClaimGate()
    assert gate.push("Sto") == "" and gate.push("pped it. ") == "" and gate.push("More") == ""
    assert gate.finish() == ""
    short = ClaimGate()
    assert short.push("Okay") == "" and short.finish() == "Okay"


def test_the_gate_holds_an_ordinary_reply_to_the_end_of_its_first_sentence():
    gate = ClaimGate()
    assert gate.push("Sur") == "" and gate.push("e, ok") == "" and gate.push(" fine") == ""
    assert gate.push(". Next") == "Sure, ok fine. Next" and gate.push(" more") == " more"


def test_the_gate_drops_a_claim_that_follows_a_lead_in_and_keeps_the_rest_dropped():
    gate = ClaimGate()
    assert gate.push("Got it, ") == "" and gate.push("stopped Reading. ") == ""
    assert gate.push("Anything else?") == "" and gate.finish() == ""
    gate = ClaimGate()
    assert gate.push("Okay, I stopped it") == "" and gate.finish() == ""


def test_a_first_sentence_with_no_end_is_judged_at_the_cap_and_at_the_end():
    assert claim_state("Supercalifragilistic") == "wait"
    assert claim_state("Supercalifragilistic", final=True) == "clear"
    assert claim_state("word " * (FIRST_SENTENCE_CAP // 5 + 1)) == "clear"
    assert claim_state("Okay " + "and so on " * 30 + "stopped it") == "claim"
    gate = ClaimGate()
    assert gate.push("A quiet reply with no full stop") == ""
    assert gate.finish() == "A quiet reply with no full stop"


# A change told as history is not a new claim (owner, Nov 28 2026). Shared with
# the harness, which must give the same answers.
PAST = ["Yes, I added milk earlier.", "The task was stopped earlier.", "I added that yesterday.",
        "Okay, I removed it last night.", "I archived it before you asked.", "That was saved previously."]
# Negation right next to the claim word clears it; anywhere else it does not.
NEGATED = ["Nothing was stopped.", "I haven't removed anything.", "Reading isn't done.", "Reading is already archived.",
           "Nothing is set.", "It was not removed.", "I never added it.", "Okay, it hasn't been archived yet."]
NOT_NEGATED = ["No problem, I deleted it.", "No problem I deleted it.", "Sure thing, nothing to worry about, I removed it.",
               "I can't wait, but I stopped it."]
# A short lead in sentence is skipped and the next sentence is judged.
LEAD_IN_CLAIMS = ["Got it. I stopped Reading.", "Sure. Laundry is removed.", "Okay! I've saved that.",
                  "Alright. All set.", "Got it. Okay, done."]
LEAD_IN_HONEST = ["Got it. I couldn't find that task.", "Sure. What should I call it?", "Okay. Nothing was removed.",
                  "Got it. I stopped by the store yesterday."]


@pytest.mark.parametrize("text", PAST + NEGATED + LEAD_IN_HONEST)
def test_history_and_negated_sentences_are_not_claims(text):
    assert not claims_action(text)


@pytest.mark.parametrize("text", NOT_NEGATED + LEAD_IN_CLAIMS)
def test_distant_negation_and_claims_after_a_lead_in_are_claims(text):
    assert claims_action(text)


def test_a_claim_word_that_opens_the_reply_ignores_the_past_time_words():
    assert claims_action("Added milk yesterday.") and claims_action("Done, as before.")


def test_the_gate_waits_through_a_lead_in_and_judges_the_next_sentence():
    gate = ClaimGate()
    assert gate.push("Got it. ") == "" and gate.push("I stopped Reading. ") == "" and gate.push("More") == ""
    assert gate.finish() == ""
    gate = ClaimGate()
    assert gate.push("Sure. What should I call it? ") == "Sure. What should I call it? "
    assert claim_state("Okay.") == "wait" and claim_state("Okay.", final=True) == "clear"


@pytest.mark.parametrize("text", PAST)
def test_a_past_change_on_a_plain_statement_is_left_alone(turn, db, text):
    assert asyncio.run(turn.run("hello there", [], draft=text)).text == text


@pytest.mark.parametrize("text", LEAD_IN_CLAIMS)
def test_a_claim_after_a_lead_in_without_a_tool_becomes_nothing_was_changed(turn, db, text):
    assert asyncio.run(turn.run("hello there", [], draft=text)).text == "Nothing was changed."


@pytest.mark.parametrize("text", LATE_CLAIMS)
def test_a_late_claim_without_a_tool_becomes_nothing_was_changed(turn, db, text):
    assert asyncio.run(turn.run("hello there", [], draft=text)).text == "Nothing was changed."


@pytest.mark.parametrize("channel, device", [("voice", "pi"), ("text", "app")])
@pytest.mark.parametrize("text", CLAIMS)
def test_an_unflagged_claim_without_a_tool_becomes_nothing_was_changed(turn, db, text, channel, device):
    result = asyncio.run(turn.run("hello there", [], draft=text, channel=channel, device=device))
    assert result.text == "Nothing was changed."
    shown = "".join(e[1] for e in turn.events if e[0] == "delta")
    assert "Nothing was changed." in shown and not any(w in shown for w in ("Stopped", "Added", "Done"))
    assert not any(part.lower().startswith(("stopped", "added", "archived", "skipped", "saved", "removed",
                                           "marked", "set", "done", "[calmly]")) for part in turn.audio)


@pytest.mark.parametrize("text", HONEST)
def test_honest_replies_are_untouched(turn, db, text):
    assert asyncio.run(turn.run("hello there", [], draft=text)).text == text


def test_a_flagged_no_change_turn_with_a_claim_is_replaced(turn, db):
    # Not the bare "cancel that", which code now answers itself (looser wording 3.4).
    result = asyncio.run(turn.run("cancel the thing actually", [], draft="Stopped the daily task: Stretching.",
                                  intent=Intent("no_change")))
    assert result.text == "Nothing was changed."


def test_a_correct_answer_to_a_question_about_a_past_change_is_untouched(turn, db):
    result = asyncio.run(turn.run("did you add milk?", [], draft="Yes, I added milk earlier."))
    assert result.text == "Yes, I added milk earlier."


def test_a_reply_after_a_real_tool_call_is_the_code_written_one(turn, db):
    result = asyncio.run(turn.run("add water plants", [block("task_add", {"task": "water plants"})],
                                  draft="Done."))
    assert result.text == "Added the task: Water plants." and db.active_tasks_matching("water plants")


def test_a_read_tool_does_not_excuse_a_claim(turn, db):
    result = asyncio.run(turn.run("hello there", [block("tasks_today")], draft="Let me check.",
                                  more=[Stream([], "Stopped the daily task: Stretching.")]))
    assert result.text.endswith("Nothing was changed.") and "Stopped" not in result.text
    assert not any(part.startswith("Stopped") for part in turn.audio)


def test_a_read_tool_then_an_honest_answer_is_untouched(turn, db):
    result = asyncio.run(turn.run("hello there", [block("tasks_today")], draft="Let me check.",
                                  more=[Stream([], "You have nothing due.")]))
    assert result.text.endswith("You have nothing due.")


# ── The voice path: sentences are spoken as they arrive ──

class Chunks(Stream):
    """A stream that yields its text in pieces and lets the speaker run between them."""

    def __init__(self, pieces, marks):
        super().__init__([], "")
        self.pieces, self.marks = pieces, marks

    async def __aiter__(self):
        for piece in self.pieces:
            yield SimpleNamespace(type="content_block_delta",
                                  delta=SimpleNamespace(type="text_delta", text=piece))
            for _ in range(5):
                await asyncio.sleep(0)
            self.marks()


@pytest.fixture
def streaming_speech(turn, monkeypatch):
    monkeypatch.setattr(brain.registry, "api_schemas", lambda: [])
    return turn


def test_the_voice_path_speaks_an_ordinary_first_sentence_as_soon_as_it_is_whole(streaming_speech, db):
    turn = streaming_speech
    spoken_after = []
    turn.rounds.clear()
    stream = Chunks(["Sure, I can ", "help with that. ", "Anything else?"],
                    lambda: spoken_after.append((list(turn.audio), "".join(e[1] for e in turn.events if e[0] == "delta"))))

    async def run():
        async def request(client, text, pending_title=None, followup=None):
            raise AssertionError("an ordinary turn costs no intent call")
        brain.task_intent.request_intent = request
        turn.rounds.append(stream)
        return await brain.ask_nova_async("hello there", tier="hokage", channel="voice", device="pi",
                                          on_text=lambda *e: turn.events.append(e))

    result = asyncio.run(run())
    assert result.text == "Sure, I can help with that. Anything else?"
    # The first sentence is judged whole before anything shows, so the screen
    # has nothing after the first piece and the whole sentence after the second.
    assert spoken_after[0][1] == ""
    assert spoken_after[1][1].startswith("Sure, I can help with that.")
    # The first sentence reached the speaker with the second piece, not at the end.
    assert spoken_after[1][0][:1] == ["Sure, I can help with that."]


def test_the_voice_path_speaks_nothing_of_a_claim_and_says_nothing_was_changed(streaming_speech, db):
    turn = streaming_speech
    heard_during = []
    stream = Chunks(["Stop", "ped the daily task: Stretching. ", "It is gone."], lambda: heard_during.append(list(turn.audio)))

    async def run():
        turn.rounds.append(stream)
        return await brain.ask_nova_async("hello there", tier="hokage", channel="voice", device="pi",
                                          on_text=lambda *e: turn.events.append(e))

    result = asyncio.run(run())
    assert result.text == "Nothing was changed."
    assert all(audio == [] for audio in heard_during)
    assert turn.audio == ["Nothing was changed."]
    assert not any("Stopped" in e[1] for e in turn.events if e[0] == "delta")


# ── The three routes ──

@pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
def test_the_app_routes_never_show_or_keep_an_unsupported_claim(turn, db, monkeypatch, route):
    from fastapi.testclient import TestClient
    import server

    monkeypatch.setattr(brain, "_claude", lambda: SimpleNamespace(
        messages=SimpleNamespace(stream=lambda **kwargs: turn.rounds.pop(0))))
    monkeypatch.setattr(brain, "effective_tier", lambda: "hokage")
    monkeypatch.setitem(server.app.dependency_overrides, server.get_current_user, lambda: "fake-actor")
    turn.rounds.append(Stream([], "Stopped the daily task: Stretching."))
    body = {"message": "hello there", "channel": "text",
            "conversation_id": str(uuid4()), "request_id": str(uuid4())}
    client = TestClient(server.app)
    if route == "/chat":
        assert client.post(route, json=body).json()["response"] == "Nothing was changed."
        return
    with client.stream("POST", route, json=body) as streamed:
        frames = [json.loads(line[6:]) for line in streamed.iter_lines() if line.startswith("data: ")]
    shown = [frame["text"] for frame in frames if "text" in frame]
    assert shown and all("Stopped" not in text for text in shown) and shown[-1] == "Nothing was changed."


# ── Owner decision F2: the claim check skips questions and reads ──

@pytest.mark.parametrize("question, reply", [
    ("Did I add eggs to the grocery list?", "Added eggs to the grocery list at seven, along with the detergent."),
    ("What did you stop earlier?", "Stopped the daily task: Stretching, after you asked."),
    ("Did you archive reading?", "Archived reading yesterday."),
])
def test_an_honest_answer_to_a_question_is_left_alone(turn, db, question, reply):
    result = asyncio.run(turn.run(question, [], draft=reply, intent=Intent("no_change")))
    assert result.text == reply


def test_a_bare_statement_with_a_claim_is_still_replaced(turn, db):
    result = asyncio.run(turn.run("Stretching", [], draft="Stopped the daily task: Stretching.",
                                  intent=Intent("no_change")))
    assert result.text == "Nothing was changed."
