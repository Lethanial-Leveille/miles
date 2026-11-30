"""A typed turn is read on a screen and never played through the room speaker.

Sep 14 2026: every message typed in the app was spoken aloud by miles-server,
and /chat returned only after playback, so the app showed Nova thinking while
she was already talking. Nothing here reaches Claude, ElevenLabs or the speaker.

Sep 23 2026: two questions that had been one. channel says how the reply is
written, device says who asked, and only the Pi is in the room. The app asks for
voice formatting when it means to speak the reply itself through /speak, and
that must not come out of the speaker here."""

import asyncio
import inspect
from types import SimpleNamespace

import pytest

import brain
from tools import registry


class _FakeStream:
    """Stands in for claude.messages.stream: yields the text it was given, then
    a final message holding whatever tool calls it was given."""

    def __init__(self, texts, tool_uses=()):
        self._texts = texts
        self._final = SimpleNamespace(
            content=list(tool_uses),
            usage=SimpleNamespace(cache_read_input_tokens=0,
                                  cache_creation_input_tokens=0))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        return self._events()

    async def _events(self):
        for text in self._texts:
            yield SimpleNamespace(type="content_block_delta",
                                  delta=SimpleNamespace(type="text_delta", text=text))
        for block in self._final.content:
            yield SimpleNamespace(type="content_block_start", content_block=block)

    async def get_final_message(self):
        return self._final


@pytest.fixture
def turn(monkeypatch, db):
    """Runs one whole turn against fakes and records everything played. A
    migrated throwaway database holds the change record every write needs
    before it runs."""
    played = []
    monkeypatch.setattr(brain, "speak", lambda text, *a, **k: played.append(text))
    monkeypatch.setattr(brain.phrasebank, "play",
                        lambda key, **k: played.append(f"bridge:{key}") or key)
    monkeypatch.setattr(brain, "start_synthesis", lambda text, *a, **k: text)
    monkeypatch.setattr(brain, "_play_with_barge_in",
                        lambda synthesis: (played.append(synthesis), (False, 0.0))[1])
    monkeypatch.setattr(brain, "save_message", lambda *a, **k: 7)
    monkeypatch.setattr(brain, "last_reply_at", lambda: None)
    monkeypatch.setattr(brain, "delete_message", lambda message_id: played.append(f"deleted:{message_id}"))
    monkeypatch.setattr(brain, "get_recent_messages",
                        lambda limit=20: [{"role": "user", "content": "hi"}])
    monkeypatch.setattr(brain, "get_seed_memories", lambda: [])
    monkeypatch.setattr(brain, "get_episodic_memories", lambda: [])
    monkeypatch.setattr(brain, "memory_manifest", lambda: [])
    monkeypatch.setattr(brain, "build_enhanced_prompt", lambda *a, **k: "prompt")
    monkeypatch.setattr(brain, "search_memories", lambda *a, **k: [])
    monkeypatch.setattr(brain, "log_tool_call", lambda *a, **k: None)
    monkeypatch.setattr(brain.alerts, "take_for_fold", lambda: [])
    monkeypatch.setattr(registry, "call", lambda name, args: "ran")
    # The background memory pass would call Claude; these tests are about the turn.
    monkeypatch.setattr(brain.memory_pass, "notice_later", lambda *a, **k: None)

    # device defaults to the Pi because most of these tests ask what the room
    # speaker does, and the room is where the Pi is. A test about the app says
    # so, and then nothing should ever be played whatever the channel.
    def run(channel, *streams, on_text=None, device="pi", said="hi"):
        remaining = list(streams)
        monkeypatch.setattr(brain, "claude", SimpleNamespace(
            messages=SimpleNamespace(
                stream=lambda **kwargs: (run.calls.append(kwargs), remaining.pop(0))[1])))
        result = asyncio.run(brain.ask_nova_async(said, device=device, channel=channel,
                                                  on_text=on_text))
        return result, played
    run.calls = []
    return run


def test_a_typed_reply_is_returned_and_never_played(turn):
    result, played = turn("text", _FakeStream(["Twelve credits", " is full time."]))
    # A typed reply is read, so a spelled out number she wrote anyway becomes
    # digits; the voice turn below keeps the words it will speak.
    assert result.text == "12 credits is full time."
    assert played == []


def test_the_same_reply_on_voice_is_played(turn):
    """The control. Without it the test above would pass just as well if the
    fakes had stopped seeing speech at all."""
    result, played = turn("voice", _FakeStream(["Twelve credits", " is full time."]))
    assert result.text == "Twelve credits is full time."
    assert played == ["Twelve credits is full time."]


def test_a_silent_tool_turn_shows_the_tool_result_without_saying_it(turn):
    timer = SimpleNamespace(type="tool_use", name="set_timer", id="toolu_1",
                            input={"amount": 5, "unit": "minutes"})
    result, played = turn("text", _FakeStream([], [timer]), said="set a timer for five minutes")
    # The stored timer is reported from its own result, never from a model sentence.
    assert result.text == "ran"
    assert played == []


def test_code_written_lines_all_go_through_the_channel_check():
    """A later direct speak call in the turn would bring the bug straight back."""
    source = inspect.getsource(brain._committed_turn)
    assert "run_in_executor(None, speak" not in source
    assert "_tts_consumer(" not in source


def test_a_typed_turn_is_told_to_write_numerals_after_the_clock():
    """The history is mostly spoken replies with numbers in words, and it beat
    the numerals rule in the system prompt."""
    from prompts import TEXT_TURN_NOTE
    messages = [{"role": "user", "content": "how was my sleep"}]
    noted = brain._with_text_note(brain._with_current_time(messages), "text")
    assert noted[-1]["content"].endswith(TEXT_TURN_NOTE)
    assert "[Current date and time:" in noted[-1]["content"]
    assert messages[-1]["content"] == "how was my sleep", "the stored message stays raw"


def test_a_voice_turn_gets_no_note():
    messages = [{"role": "user", "content": "how was my sleep"}]
    assert brain._with_text_note(messages, "voice") == messages


def test_the_note_is_used_in_the_turn():
    assert "_with_text_note(recent, channel)" in inspect.getsource(brain.build_request)
    assert "build_request(" in inspect.getsource(brain._committed_turn)


def test_the_reply_is_streamed_as_it_is_written(turn):
    events = []
    result, _ = turn("text", _FakeStream(["Twelve credits", " is full time."]),
                     on_text=lambda kind, text: events.append((kind, text)))
    # The first sentence is judged whole before it shows (the claim gate), so a
    # one sentence reply arrives as one delta, not word by word.
    assert events == [("delta", "Twelve credits is full time.")]
    # The deltas are what she wrote; the reply returned (and sent as done, which
    # replaces them on screen) is that text tidied by screen_text.
    assert result.text == "12 credits is full time."


def test_a_tool_turn_tells_the_reader_to_drop_the_bridge_sentence(turn):
    """The bridge sentence is not part of the answer the tool result produces,
    and it is not what gets saved either."""
    weather = SimpleNamespace(type="tool_use", name="get_weather", id="toolu_1", input={})
    events = []
    result, _ = turn("text",
                     _FakeStream(["Let me check."], [weather]),
                     _FakeStream(["It's 75 degrees."]),
                     on_text=lambda kind, text: events.append((kind, text)))
    assert ("reset", "") in events
    assert events.index(("reset", "")) < events.index(("delta", "It's 75 degrees."))
    assert result.text == "It's 75 degrees."


def test_a_voice_turn_streams_nothing_and_still_speaks(turn):
    """The voice loop passes no callback, so nothing here changes for it."""
    result, played = turn("voice", _FakeStream(["Twelve credits."]))
    assert played == ["Twelve credits."]
    assert result.text == "Twelve credits."


def test_a_turn_that_only_stores_something_still_answers(turn):
    """Sep 15 2026: "my last day is September 25" was answered "Done.", because
    Nova called remember and wrote nothing alongside it."""
    stored = SimpleNamespace(type="tool_use", name="remember", id="toolu_1",
                             input={"content": "Last day is September 25."})
    result, played = turn("text",
                          _FakeStream([], [stored]),
                          _FakeStream(["So you have nine shifts left."]),
                          said="remember my last day is September 25")
    assert result.text == "So you have nine shifts left."
    assert played == []
    assert "tools" not in turn.calls[1], "nothing left to look up, so no tools"


def test_a_follow_up_after_a_lookup_still_offers_tools(turn):
    weather = SimpleNamespace(type="tool_use", name="get_weather", id="toolu_1", input={})
    turn("text", _FakeStream([], [weather]), _FakeStream(["It's 75 degrees."]))
    assert "tools" in turn.calls[1]


def test_an_addition_is_read_back_by_code_with_no_second_call(turn, monkeypatch):
    """create_calendar_event declares returns_to_model, but its announcement is
    what gets said, and a second call would only reword it: a second of latency
    spent risking the Sep 14 2026 defect, where what he heard was not what ran."""
    said = "Added study block tomorrow from 2 PM to 3 PM."

    def add(name, args):
        brain.pending_action.announce(said)
        return f"{said} This was read back to him word for word; he can say undo."

    monkeypatch.setattr(registry, "call", add)
    create = SimpleNamespace(type="tool_use", name="create_calendar_event", id="toolu_1",
                             input={"summary": "study block", "start_time": "tomorrow at 2pm",
                                    "duration_minutes": 60})
    result, played = turn("voice", _FakeStream([], [create]),
                          said="add a study block to my calendar tomorrow at two")
    assert len(turn.calls) == 1
    assert played[-1] == said
    assert result.text == said


def test_a_failed_addition_has_a_code_written_outcome(turn, monkeypatch):
    """A failed write gets a code outcome rather than an unverified second reply."""
    def fail(name, args):
        raise ValueError("'tomorrow' names a day but not a time; ask him what time")

    monkeypatch.setattr(registry, "call", fail)
    create = SimpleNamespace(type="tool_use", name="create_calendar_event", id="toolu_1",
                             input={"summary": "study block", "start_time": "tomorrow",
                                    "duration_minutes": 60})
    result, _ = turn("voice", _FakeStream([], [create]), _FakeStream(["What time tomorrow?"]),
                     said="add a study block to my calendar tomorrow")
    assert len(turn.calls) == 1
    assert "could not confirm" in result.text


def test_every_tool_says_what_it_is_doing():
    """A tool added without an entry would leave the app showing nothing."""
    assert set(brain._STAGE_WORDS) == set(registry.names())


def test_a_tool_call_is_announced_before_the_answer(turn):
    weather = SimpleNamespace(type="tool_use", name="get_weather", id="toolu_1", input={})
    events = []
    turn("text", _FakeStream([], [weather]), _FakeStream(["It's 75 degrees."]),
         on_text=lambda kind, text: events.append((kind, text)))
    assert events[0] == ("stage", "Checking the weather")
    assert events.index(("stage", "Checking the weather")) < events.index(("delta", "It's 75 degrees."))


def test_dismissing_shows_no_stage(turn):
    goodbye = SimpleNamespace(type="tool_use", name="dismiss", id="toolu_1", input={})
    events = []
    turn("text", _FakeStream(["Talk later."], [goodbye]),
         on_text=lambda kind, text: events.append((kind, text)))
    assert [kind for kind, _ in events] == ["delta"]


# ── the spoken bridge on slow tool turns (Sep 16 2026) ──

def _tool_taking(monkeypatch, seconds):
    """A tool that runs this long. The delay is shrunk so the test stays fast;
    what matters is which side of it the tool lands on."""
    import time
    monkeypatch.setattr(brain, "BRIDGE_DELAY_MS", 20)
    monkeypatch.setattr(registry, "call",
                        lambda name, args: (time.sleep(seconds), "ran")[1])


def test_a_slow_tool_on_voice_is_bridged_before_the_answer(turn, monkeypatch):
    _tool_taking(monkeypatch, 0.2)
    weather = SimpleNamespace(type="tool_use", name="get_weather", id="toolu_1", input={})
    result, played = turn("voice", _FakeStream([], [weather]), _FakeStream(["It's 75 degrees."]))
    assert played == ["bridge:bridge_weather", "It's 75 degrees."]
    assert result.text == "It's 75 degrees.", "the bridge is filler, not part of the answer"


def test_a_fast_tool_with_a_bridge_plays_none(turn, monkeypatch):
    """Sep 25 2026: a 5ms calendar addition said "Let me look at your calendar."
    before its read back, which only made the read back wait."""
    _tool_taking(monkeypatch, 0)
    weather = SimpleNamespace(type="tool_use", name="get_weather", id="toolu_1", input={})
    result, played = turn("voice", _FakeStream([], [weather]), _FakeStream(["It's 75 degrees."]))
    assert played == ["It's 75 degrees."]



def test_no_bridge_when_nova_wrote_her_own_lead_in(turn):
    weather = SimpleNamespace(type="tool_use", name="get_weather", id="toolu_1", input={})
    _, played = turn("voice", _FakeStream(["Let me see."], [weather]), _FakeStream(["It's 75."]))
    assert not any(p.startswith("bridge:") for p in played)


def test_no_bridge_on_a_typed_turn(turn):
    weather = SimpleNamespace(type="tool_use", name="get_weather", id="toolu_1", input={})
    _, played = turn("text", _FakeStream([], [weather]), _FakeStream(["It's 75."]))
    assert played == []


def test_no_bridge_for_a_quick_tool(turn):
    timer = SimpleNamespace(type="tool_use", name="set_timer", id="toolu_1", input={})
    _, played = turn("voice", _FakeStream(["Timer set."], [timer]))
    assert not any(p.startswith("bridge:") for p in played)


def test_every_bridge_is_a_real_tool_with_rendered_words():
    assert set(brain._BRIDGES) <= set(registry.names())
    assert all(key in brain.phrasebank.PHRASES for key in brain._BRIDGES.values())


def test_speech_not_meant_for_nova_leaves_no_trace(turn):
    """Kept, it merged with his next request and she answered the fragment."""
    ignore = SimpleNamespace(type="tool_use", name="ignore", id="toolu_1", input={})
    result, played = turn("voice", _FakeStream([], [ignore]))
    assert result.ignored and result.text == ""
    assert played == ["deleted:7"]


def test_an_answered_turn_is_kept(turn):
    _, played = turn("text", _FakeStream(["Sure."]))
    assert not any(p.startswith("deleted:") for p in played)


# ── the app can ask for spoken formatting without the room hearing it (Sep 23 2026) ──

def test_the_app_on_the_voice_channel_is_still_silent_here(turn):
    """Talk Mode asks for voice formatting so the reply has no markdown to read
    aloud, then synthesizes it on the phone. Before the device split, asking for
    that formatting played the reply through the speaker in his room."""
    result, played = turn("voice", _FakeStream(["Twelve credits", " is full time."]),
                          device="app")
    assert result.text == "Twelve credits is full time."
    assert played == []


def test_the_app_gets_no_spoken_bridge_either(turn):
    """The bridge exists so the room is not silent while a tool runs. The app
    shows a stage event instead, and has no room to keep quiet."""
    weather = SimpleNamespace(type="tool_use", name="get_weather", id="toolu_1", input={})
    result, played = turn("voice", _FakeStream([], [weather]),
                          _FakeStream(["It's 75 degrees."]), device="app")
    assert played == []
    assert result.text == "It's 75 degrees."


def _remember():
    return SimpleNamespace(type="tool_use", name="remember", id="toolu_1",
                           input={"content": "Ring finger injury.", "certainty": "asked"})


def test_a_spoken_lead_in_is_saved_when_the_follow_up_says_nothing(turn):
    """Regression for Sep 28 2026. She asked "How's the toe feeling now?"
    alongside remember, the follow up said nothing, and the turn saved nothing,
    so her next turn never saw the question he was answering."""
    result, played = turn("voice",
                          _FakeStream(["Got it. How's the toe feeling now?"], [_remember()]),
                          _FakeStream([]), said="remember my toe is sore")
    assert played == ["Got it.", "How's the toe feeling now?"]
    assert result.text == "Got it. How's the toe feeling now?"


def test_history_holds_the_lead_in_and_the_follow_up_as_heard(turn):
    result, played = turn("voice",
                          _FakeStream(["Got it."], [_remember()]),
                          _FakeStream(["That explains the pull ups."]), said="remember my toe is sore")
    assert played == ["Got it.", "That explains the pull ups."]
    assert result.text == "Got it. That explains the pull ups."


def test_on_the_app_an_empty_follow_up_brings_the_lead_in_back(turn):
    """The app cleared the lead in on reset; a blank reply is worse than it."""
    events = []
    result, played = turn("text",
                          _FakeStream(["Got it. How's the toe feeling now?"], [_remember()]),
                          _FakeStream([]), said="remember my toe is sore",
                          on_text=lambda kind, text: events.append((kind, text)))
    assert played == []
    assert result.text == "Got it. How's the toe feeling now?"
    assert events[-1] == ("delta", "Got it. How's the toe feeling now?")
    # A turn that could change something shows no provisional text, so there is
    # nothing to reset: the lead in arrives once, with the final reply.
    assert ("reset", "") not in events
    assert [e for e in events if e[0] == "delta"] == [("delta", "Got it. How's the toe feeling now?")]
