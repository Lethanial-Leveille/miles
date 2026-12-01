import asyncio
import hashlib
import json
import re
import threading
import time
from datetime import datetime
from types import SimpleNamespace
from typing import NamedTuple

from dev_providers import Claude
from runtime_profile import headless

import anthropic
import httpx
import timing
from tts import join_for_speech, play, speak, start_synthesis
from prompts import build_enhanced_prompt, TEXT_TURN_NOTE
from database import (save_message, delete_message, extend_message, last_reply_at, get_seed_memories, get_episodic_memories,
                      get_recent_messages, get_messages_after, search_memories, memory_manifest,
                      get_shareable_memories, effective_tier)
from parsing import extract_memories, strip_leading_bracket_cue
import screen_text
from stream_router import StreamRouter
import interrupt_speech
from tools import (AUTHORIZED_DAY, AUTHORIZED_ITEM, AUTHORIZED_PLAN, AUTHORIZED_TASK, registry, Permission,
                   ToolNotice, permits)
from database import log_tool_call
import alerts
import memory_pass
import phrasebank
import resume
import spoken_archive
import looser
import task_changes
import task_intent
import turn_location
from voice_action_safety import (CONFIRM, NO_ACTION, NOTHING_CHANGED, PARALLEL_READS, ClaimGate, TurnSafety,
                                 claims_action)

# Imported for its side effect: registering the tools. Without it the registry
# is empty, the capability block is blank, and Nova silently has no
# capabilities. Kept explicit, with this comment, because an unused looking
# import is exactly what a later cleanup deletes.
import actions        # noqa: F401
import memory_tool    # noqa: F401
import system_state   # noqa: F401
import tier_tool      # noqa: F401
import calendar_tools # noqa: F401
import oura_tools     # noqa: F401
import hevy_tools     # noqa: F401
import health_tools   # noqa: F401
import prowl_tools    # noqa: F401
import pending_action # noqa: F401
import web_search     # noqa: F401
import lists_tasks    # noqa: F401
import tracks_tools   # noqa: F401
import pause_tools    # noqa: F401
import placement_tools  # noqa: F401
import steps_tools  # noqa: F401
import hevy_edit     # noqa: F401
import evallo_tools   # noqa: F401
import imessage_tools # noqa: F401

from config import (MODEL_AB_TEST, MODEL_A, MODEL_B, PROMPT_CACHING,
                    HISTORY_ASSISTANT_WORDS, RECALL_LIMIT, BARGE_IN,
                    BRIDGE_DELAY_MS, HISTORY_GAP_NOTE_MINUTES)

claude = Claude(asynchronous=True) if headless() else anthropic.AsyncAnthropic()

# One event loop per thread, kept for the life of the process, with its own
# client. ask_nova used to call asyncio.run, which builds a loop and throws it
# away, while the module client kept its pooled connection from the loop before.
# Reusing it raised "Event loop is closed", and the SDK retried after a backoff
# of 0.4 to 0.5s, on every turn and silently, since nothing configures logging.
# Measured Sep 25 2026 with count_tokens: about 590ms per call that way against
# 75ms on a kept loop; first turns after a restart, which had no stale
# connection, ran 300 to 390ms faster to first token. Per thread rather than one
# shared loop because the server runs turns on worker threads concurrently with
# the voice loop, and a turn's synchronous work would stall the other's stream.
_thread_state = threading.local()

# How long an idle connection is kept for the next turn. httpx drops it after
# 5s by default, and turns are a median 37s apart, so every turn reconnected
# (about 140ms against 75ms warm). Anthropic kept one open through 300s idle and
# had closed it by 420s, measured Sep 25 2026; this stays under that with
# margin, because a reuse that races the server's own close costs a retry.
_KEEPALIVE_S = 240


def _new_client():
    """A client for one long lived loop, keeping idle connections _KEEPALIVE_S."""
    if headless():
        return Claude(asynchronous=True)
    return anthropic.AsyncAnthropic(
        http_client=anthropic.DefaultAsyncHttpxClient(limits=_client_limits()))


def _client_limits():
    return httpx.Limits(max_connections=100, max_keepalive_connections=20,
                        keepalive_expiry=_KEEPALIVE_S)


def _thread_loop():
    if getattr(_thread_state, "loop", None) is None:
        _thread_state.loop   = asyncio.new_event_loop()
        _thread_state.claude = _new_client()
    return _thread_state.loop


def _claude():
    """The persistent client when running on this thread's own loop, else the
    module one. The module client is what the tests replace, and what anyone
    driving ask_nova_async from a loop of their own must get, because this
    thread's client holds connections that only its own loop can use."""
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is not None and running is getattr(_thread_state, "loop", None):
        return _thread_state.claude
    return claude


def _cancel_leftovers(loop):
    """What asyncio.run does on the way out, without closing the loop.

    A turn that raised can leave a consumer task waiting on its queue forever.
    asyncio.run used to cancel those; a loop that outlives the turn has to do
    it itself, or they would wake inside the next turn."""
    leftovers = [t for t in asyncio.all_tasks(loop) if not t.done()]
    for task in leftovers:
        task.cancel()
    if leftovers:
        loop.run_until_complete(asyncio.gather(*leftovers, return_exceptions=True))


class TurnResult(NamedTuple):
    """What one turn produced.

    `dismissed` is set when Nova recognized an intent to end the conversation
    and emitted [ACTION: dismiss]. Returning it here rather than stashing it in
    module state keeps the signal explicit at the call site, which matters
    because two different callers drive this: the voice loop, which acts on it,
    and the HTTP server, which does not."""
    text: str
    dismissed: bool = False
    # Set when Nova judged the speech was not addressed to her at all. Distinct
    # from dismissed: dismissed ends a conversation he ended, this ends one he
    # was never having with her, and the difference is whether she says anything.
    ignored: bool = False
    proposal_receipt: str | None = None
    # A recommendation's verified link ({"url", "kind", "label"}), for the app
    # to show as a button under the reply. Never typed by the model.
    link: dict | None = None

# Turn counter for the A/B alternation. Resets on service restart, which is
# harmless: alternation stays balanced from whatever point it resumes.
_turn_index = 0


def _select_model():
    """Pick the model for this turn, alternating strictly when the A/B is on.

    Chosen once per turn and reused for an action turn's second call, so a
    single turn is never split across two models."""
    global _turn_index
    if not MODEL_AB_TEST:
        return MODEL_A
    model = MODEL_A if _turn_index % 2 == 0 else MODEL_B
    _turn_index += 1
    return model


# The sentence playing and the one after it. Enough that the next sentence is
# ready the moment the current one ends; few enough that a long reply never
# opens more ElevenLabs requests at once than the smallest plan allows. His API
# key cannot read the plan's real limit, so this assumes the floor.
_SYNTHESIS_AHEAD = 2


def _play_with_barge_in(synthesis):
    """Play one synthesized sentence, listening for him while it plays: the
    wake word, or any speech loud enough (BARGE_IN_SPEECH).

    Returns (interrupted, waited_ms).

    The watcher owns the microphone for exactly the span aplay is draining,
    which is the only window where the main loop is not reading it. Two readers
    on one stream do not raise, they interleave frames, so the exclusivity here
    is load bearing rather than tidy.

    interrupted is read before the watcher is released, not after. The watcher
    signals a heard wake word by setting the same event this function sets to
    stop it, so reading it afterwards returned True for every sentence: the day
    barge in was switched on, every reply would have stopped after its first
    sentence.

    Falls back to plain playback when barge in is off, which is the default."""
    if not BARGE_IN:
        return False, play(synthesis)

    import audio
    interrupt = threading.Event()
    her = interrupt_speech.HerAudio()
    watcher = threading.Thread(target=audio.watch_for_interrupt,
                               args=(interrupt, her), daemon=True)
    watcher.start()
    try:
        waited_ms = play(synthesis, interrupt=interrupt, her=her)
        interrupted = interrupt.is_set()
    finally:
        interrupt.set()          # release the watcher whether or not it fired
        watcher.join(timeout=1.0)
    return interrupted, waited_ms


CUT_OFF_MARK = "[You were cut off here.]"


class _Heard:
    """What of this turn's reply reached the room, for her history.

    On Oct 2 2026 her history held whole replies he had stopped a few words
    in, so the next turn's Claude believed he had heard all of it, and "no, I
    said push ups" arrived with no sign of where he cut in. One per turn,
    shared by both of a tool turn's players."""

    def __init__(self):
        self.parts = []
        self.confirmable_audio = False
        self.cut = False
        # Sentences given to the speaker, whether they played whole or were cut.
        # Counted rather than matched by text: the router's record is indexed by
        # it to find the sentences that never reached the room.
        self.handed = 0
        # The unplayed words of the sentence he cut in on.
        self.tail = ""

    def played(self, sentences):
        self.parts.append(" ".join(sentences))
        self.handed += len(sentences)

    def cut_during(self, sentences, synthesis):
        text = " ".join(sentences)
        heard_s = getattr(synthesis, "heard_s", None)
        audio_s = getattr(synthesis, "audio_s", None)
        self.parts.append(text if heard_s is None else
                          interrupt_speech.words_heard(text, heard_s, audio_s))
        self.tail = ("" if heard_s is None else
                     interrupt_speech.words_unheard(text, heard_s, audio_s))
        self.handed += len(sentences)
        self.cut = True

    def said(self):
        return " ".join(p for p in self.parts if p)

    def text(self):
        return f"{self.said()} {CUT_OFF_MARK}".strip()

    def remainder(self, written, leaks_seen=None):
        """What she still had to say when he cut in, or "" if he did not.

        The rest of the sentence he cut, then every sentence after it, whether
        or not it was ever synthesized or even written when he spoke. written
        is the router's record of the whole reply in order. Cues are stripped
        here as the consumer strips them, since the record is what Claude wrote
        and not what was sent to the speaker."""
        if not self.cut:
            return ""
        later = [strip_leading_bracket_cue(s, leaks_seen) for s in written[self.handed:]]
        return " ".join(p for p in [self.tail, *later] if p.strip()).strip()


def _note_what_was_left(heard, written, leaks_seen, in_the_room, ignored,
                        message_id=None):
    """Hold what he cut her off from, or let go of it once the talk has moved on.

    Only a reply that played in the room can be resumed or can end the chance: a
    turn typed in the app says nothing about the one he interrupted. An ignored
    turn is not a reply to it either. It was room talk she stayed out of, and it
    may well be what cut her."""
    if not in_the_room:
        return
    if heard.cut:
        left = heard.remainder(written, leaks_seen)
        resume.keep(left, said=heard.said(), message_id=message_id)
        if left:
            print(f"  barge in: {len(left.split())} words left unsaid, kept for a go on",
                  flush=True)
    elif not ignored:
        resume.clear()


def speak_what_was_left(amend_history=False):
    """Finish the reply he cut off, if one is held. What she said of it, or ""
    when nothing was held or nothing played.

    That is her history's wording: what reached the room, and the cut off mark
    when he cut in again.

    For a stop that came to nothing: a tap, a cough, a dropped fork. She goes
    through the same consumer as any reply, so the first sentence starts at once
    and he can cut in again, in which case what is still unsaid is held afresh
    from what this attempt got through. No Claude call: these are her own words.

    amend_history is for a stop that came to nothing, which has no turn of his to
    hang the continuation on: the cut reply's own row is extended instead, so the
    next turn reads one reply he heard, or one he cut again. A caller answering a
    spoken "go on" leaves it off and saves its own two rows with what this returns."""
    message_id = resume.message_id()
    planned = resume.plan()
    if planned is None:
        return ""
    line = planned.spoken
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    heard = _Heard()

    async def speak():
        queue = asyncio.Queue()
        for sentence in sentences:
            queue.put_nowait(sentence)
        queue.put_nowait(None)
        await _tts_consumer(queue, [], set(), heard)

    print(f"  resuming: {len(line.split())} words", flush=True)
    asyncio.run(speak())

    # History's wording: the written words, as many as he heard past the lead in.
    heard_words = max(0, len(heard.said().split()) - planned.lead_words)
    written = " ".join(planned.written.split()[:heard_words])
    if heard.cut:
        # Held from the written wording, not the spoken one, so the next resume
        # counts the same words the row holds. A go on's reply is not saved yet,
        # so its row is attached by the caller; a stop to nothing amends this one.
        left = heard.remainder(sentences, None)
        resume.keep(left, said=written or " ".join(planned.written.split()[:planned.replayed]),
                    message_id=message_id if amend_history else None)
        if left:
            print(f"  barge in: {len(left.split())} words left unsaid, kept for a go on",
                  flush=True)
    said = f"{written} {CUT_OFF_MARK}".strip() if heard.cut else written
    if amend_history and message_id and written:
        # After the speech, and never allowed to end the voice loop: history is
        # worth keeping true, not worth a restart.
        try:
            extend_message(message_id, said, drop_suffix=CUT_OFF_MARK,
                           drop_words=planned.replayed)
        except Exception as exc:
            print(f"  could not amend history after resuming: {exc}", flush=True)
    return said


async def _tts_consumer(queue: asyncio.Queue, text_parts: list, leaks_seen: set,
                        heard: _Heard = None) -> None:
    """Speak a reply: the first sentence at once, the rest as one piece.

    Two workers. The feeder starts the first sentence the moment Claude writes
    it, so first audio is as early as it can be. Every later sentence is held
    until Claude finishes, then all of them are synthesized together, joined by
    join_for_speech. The player plays the pieces in order.

    Together, because on eleven_v3 each request is voiced on its own, and
    sentences voiced separately came out as a string of slightly different
    deliveries, heard as "different cadences, like a different person". One
    request for the rest is one delivery, and it lets an ellipsis give a pause
    between sentences, which a separate request per sentence cannot.

    The rest normally finishes streaming while the first sentence is still
    playing. When the first sentence is very short it may not, and the wait is
    logged."""
    loop = asyncio.get_running_loop()
    ready = asyncio.Queue()
    slots = asyncio.Semaphore(_SYNTHESIS_AHEAD)

    async def start(sentences):
        await slots.acquire()
        # start_synthesis reads the pronunciation table, so it runs off the
        # event loop like everything else that touches the disk.
        synthesis = await loop.run_in_executor(
            None, start_synthesis, join_for_speech(sentences))
        await ready.put((sentences, synthesis))

    async def feed():
        try:
            rest = []
            while True:
                sentence = await queue.get()
                if sentence is None:
                    break
                sentence = strip_leading_bracket_cue(sentence, leaks_seen)
                if played_first_request[0]:
                    rest.append(sentence)
                    continue
                played_first_request[0] = True
                await start([sentence])
            if rest:
                await start(rest)
        except Exception as exc:
            print(f"Could not start speech synthesis: {exc}", flush=True)
        finally:
            # Always, including on failure or cancellation. Without it a failure
            # in here would leave the player waiting forever, and the turn would
            # hang with nothing in the log.
            ready.put_nowait(None)

    played_first_request = [False]
    feeder = asyncio.create_task(feed())
    played = 0
    spoken = []   # (text sent, audio, silence before it), for spoken_archive
    try:
        while True:
            item = await ready.get()
            if item is None:
                break
            sentences, synthesis = item
            text_parts.extend(sentences)
            try:
                interrupted, waited_ms = await loop.run_in_executor(
                    None, _play_with_barge_in, synthesis)
            finally:
                slots.release()
            played += 1
            audio = getattr(synthesis, "audio", None)
            if audio:
                spoken.append((synthesis.text, bytes(audio), waited_ms))
            # For the rest of the reply, the silence heard before it. The first
            # sentence's wait is already logged as tts_ttfb_ms.
            if played > 1 and waited_ms is not None:
                print(f"  rest of reply ({len(sentences)} sentences) waited "
                      f"{waited_ms:.0f}ms for audio", flush=True)
            if heard is not None:
                if interrupted:
                    heard.cut_during(sentences, synthesis)
                else:
                    heard.played(sentences)
                    heard.confirmable_audio = bool(getattr(synthesis, "playback_complete", False))
            if interrupted:
                # He said the wake word, or spoke, over her. Drop the rest rather than
                # finishing the thought he interrupted, which is the entire
                # point of being able to interrupt.
                break
    finally:
        feeder.cancel()
        if spoken:
            # A thread, not the executor: this also runs when the turn is
            # cancelled, and nothing about saving a copy should wait on that.
            threading.Thread(target=spoken_archive.save_reply,
                             args=(spoken,), daemon=True).start()


async def _collect_text(queue: asyncio.Queue, text_parts: list, leaks_seen: set,
                        heard: _Heard = None) -> None:
    """Stand in for _tts_consumer on a text turn: gather the sentences, play nothing.

    Same arguments and the same cue stripping, so everything that reads
    text_parts afterwards, the fire and forget branch included, behaves the same
    on both channels. Before this, a typed message was spoken through the room
    speaker by miles-server, and /chat did not return until playback ended, so
    the app showed Nova thinking while she was already talking."""
    while True:
        sentence = await queue.get()
        if sentence is None:
            return
        text_parts.append(strip_leading_bracket_cue(sentence, leaks_seen))


def _plays_in_the_room(channel, device):
    """Whether this turn should come out of the speaker in his room.

    Two conditions, and they answer different questions. channel is the same
    test build_enhanced_prompt makes, so the prompt and the speaker can never
    disagree about whether a reply was written to be spoken. device is who
    asked, and only the Pi is in the room: a turn from the phone has no business
    playing out loud there, however it was formatted.

    Splitting them is what lets the app ask for spoken formatting and then
    synthesize the reply itself through /speak. Until Sep 23 2026 channel
    decided both, so an app turn asking to be spoken was spoken here instead,
    and the app's only silent option was text formatted with markdown."""
    return channel != "text" and device == "pi"


def _consumer_for(channel, device):
    return _tts_consumer if _plays_in_the_room(channel, device) else _collect_text


async def _say(text, channel, device):
    """Speak a line code wrote rather than the model: a staged question, or the
    fallback. When it is not played it still reaches the reply."""
    if not _plays_in_the_room(channel, device):
        return
    await asyncio.get_running_loop().run_in_executor(None, speak, text)


# What the app shows while a tool works, in place of a flat "thinking". Keyed
# by tool name, and a test requires an entry for every registered tool, so a new
# tool cannot silently show nothing. None means no stage: dismiss and ignore are
# state changes, not work.
_STAGE_WORDS = {
    "archive_task":            "Retiring the task",
    "task_skip_today":         "Skipping the task for today",
    "task_rename":             "Renaming the task",
    "task_move":               "Moving the task",
    "task_repeat_edit":        "Changing when the task repeats",
    "task_undo":               "Undoing the last change",
    "track_edit":              "Changing the track",
    "book_edit":               "Updating your books",
    "category_edit":           "Changing your categories",
    "recommend":               "Finding a recommendation",
    "recommend_accept":        "Adding the recommendation",
    "tracks_read":             "Checking your reading",
    "cancel_reminder":         "Cancelling a reminder",
    "check_calendar_freebusy": "Checking when you're free",
    "confirm_pending_action":  "Checking the confirmation",
    "create_calendar_event":   "Adding it to your calendar",
    "delete_calendar_event":   "Deleting the event",
    "edit_routine":            "Reading your routine",
    "set_session_status":      "Opening Evallo",
    "send_imessage":           "Drafting the text",
    "dismiss":                 None,
    "distance_from_here":      "Checking the distance",
    "find_schedule_conflicts": "Looking for conflicts",
    "get_health_summary":      "Checking your Health data",
    "get_job_application":     "Opening that application",
    "get_job_search_summary":  "Checking your job search",
    "get_lift_history":        "Looking at that lift",
    "get_oura_activity":       "Reading your activity",
    "get_oura_heartrate":      "Reading your heart rate",
    "get_oura_readiness":      "Reading your readiness",
    "get_oura_sleep":          "Reading your sleep",
    "get_recent_workouts":     "Checking your workouts",
    "get_routines":            "Reading your routines",
    "get_session_plan":        "Planning your session",
    "get_system_state":        "Checking on the Pi",
    "get_upcoming_events":     "Checking your calendar",
    "get_weather":             "Checking the weather",
    "ignore":                  None,
    "list_add":                "Adding it to your list",
    "list_check":              "Checking it off",
    "list_job_applications":   "Looking through your applications",
    "list_pending_memories":   "Looking at what's waiting for review",
    "list_show":               "Reading your list",
    "lower_access":            "Changing access",
    "pause_item":              "Pausing it",
    "pauses_read":             "Checking what's paused",
    "resume_item":             "Resuming it",
    "schedule_item":           "Putting it on your calendar",
    "unschedule_item":         "Taking it off your calendar",
    "week_read":               "Checking your week",
    "steps_goal":              "Changing your step goal",
    "steps_read":              "Checking your steps",
    "plan_sessions":           "Planning around your week",
    "remember":                "Remembering that",
    "rename_calendar_events":  "Finding the events",
    "review_pending_memory":   "Updating your memories",
    "set_reminder":            "Setting a reminder",
    "set_timer":               "Setting a timer",
    "task_add":                "Adding the task",
    "task_complete":           "Marking it done",
    "tasks_today":             "Checking today's tasks",
    "undo_last_change":        "Undoing that",
    "update_calendar_event":   "Changing the event",
}


# Tools Anthropic runs (web_search.py). Apart from _STAGE_WORDS because that
# map must match the local registry exactly.
_SERVER_STAGE_WORDS = {
    "web_search": "Searching the web",
}


# The pre rendered line said when one of these tools starts on a voice turn.
# Not every tool: remember and the control tools finish at once, and a timer
# answers itself. A test requires every entry to be a registered tool and every
# key to be in the phrase bank.
_BRIDGES = {
    "get_upcoming_events":     "bridge_calendar",
    "check_calendar_freebusy": "bridge_calendar",
    "find_schedule_conflicts": "bridge_calendar",
    "plan_sessions":           "bridge_calendar",
    "create_calendar_event":   "bridge_calendar",
    "update_calendar_event":   "bridge_calendar",
    "delete_calendar_event":   "bridge_calendar",
    "rename_calendar_events":  "bridge_calendar",
    "get_oura_sleep":          "bridge_health",
    "get_oura_readiness":      "bridge_health",
    "get_oura_activity":       "bridge_health",
    "get_oura_heartrate":      "bridge_health",
    "get_weather":             "bridge_weather",
    "get_job_search_summary":  "bridge_jobs",
    "list_job_applications":   "bridge_jobs",
    "get_job_application":     "bridge_jobs",
}


async def _bridge_if_slow(tool_future, key):
    """Play the bridge only if the tool is still running after BRIDGE_DELAY_MS.

    It used to start when the call began streaming, before the tool had run at
    all, so a calendar addition that takes 5ms still said "Let me look at your
    calendar." for a second and a half, and the read back waited behind it. A
    fast tool now answers in silence and only a slow one is covered. Returns the
    playback future, or None when nothing played. It plays under speak_lock, so
    the answer waits for it to finish."""
    if key is None:
        return None
    done, _ = await asyncio.wait({tool_future}, timeout=BRIDGE_DELAY_MS / 1000.0)
    if done:
        return None
    return asyncio.get_running_loop().run_in_executor(
        None, lambda: phrasebank.play(key, bridge=True))


def _bridge_for(event):
    """The bridge key for a tool call starting, or None."""
    if event.type != "content_block_start" or event.content_block.type != "tool_use":
        return None
    return _BRIDGES.get(event.content_block.name)


def _stage_for(event):
    """The words for a tool call starting, or None for any other stream event.

    Read from content_block_start, which arrives before the tool's arguments
    are written, so the app can say what is happening as early as possible."""
    if event.type != "content_block_start":
        return None
    block = event.content_block
    if block.type == "tool_use":
        return _STAGE_WORDS.get(block.name)
    if block.type == "server_tool_use":
        return _SERVER_STAGE_WORDS.get(block.name)
    return None


def _block_gap(event, so_far):
    """A space to feed when a new text block starts, or "".

    A search splits the reply into text blocks: a lead in, the search, then the
    answer. The deltas carry no space across that boundary, so "Let me check."
    ran into "The Gators" and the sentence splitter, which needs whitespace
    after the full stop, held both as one sentence."""
    if event.type != "content_block_start" or event.content_block.type != "text":
        return ""
    if not so_far or so_far[-1].isspace():
        return ""
    return " "


async def _release(piece, on_text, router, speak):
    """Send a piece of the reply the claim gate let through to the screen and,
    when the turn speaks as it writes, to the sentence router."""
    if piece:
        _emit(on_text, "delta", piece)
        if speak:
            await router.feed(piece)


def _emit(on_text, kind, text):
    """Hand one piece of the reply to a caller streaming it, if there is one.

    kind is "delta" for text as Nova writes it, "stage" for what she is doing
    while a tool works, or "reset" to say that what was streamed so far is being
    discarded: the bridge sentence said alongside a tool call is not part of the
    answer that replaces it.

    A failure in the callback is logged and swallowed. The speaker, the tools
    and the database do not care that an HTTP client went away, and a turn that
    already ran must still finish."""
    if on_text is None or (kind != "reset" and not text):
        return
    try:
        on_text(kind, text)
    except Exception as exc:
        print(f"Streaming callback failed: {exc}", flush=True)


class _HeldText:
    """Wraps a streaming callback for a turn that could change something.

    Model text on such a turn is provisional: it can say "Done" before any
    action ran, and a stream that drops would leave that on the screen. So
    deltas and resets are swallowed while the turn works, and the one final
    reply, built after the actions finish, is sent by flush. Stage updates are
    not text and pass through."""

    def __init__(self, on_text):
        self.on_text = on_text

    def __call__(self, kind, text):
        if kind not in ("delta", "reset"):
            self.on_text(kind, text)

    def flush(self, final_text):
        _emit(self.on_text, "delta", final_text)


def _trim_history(messages: list) -> list:
    """Shorten past assistant turns before sending them as context.

    Nova's own transcript is a stronger length signal than any instruction in
    the system prompt, so full history teaches her to keep answering at the
    length she last answered at. Trimming keeps the substance of what was
    discussed and drops the demonstration of how long to take saying it.

    User turns are left intact: they are the actual context, and they are
    short anyway."""
    trimmed = []
    for message in messages:
        if message["role"] != "assistant":
            trimmed.append(message)
            continue
        # Where he cut her off survives the trim; it is the part that says
        # why the next message reads the way it does.
        content = message["content"]
        cut = content.endswith(CUT_OFF_MARK)
        words = (content[:-len(CUT_OFF_MARK)] if cut else content).split()
        if len(words) <= HISTORY_ASSISTANT_WORDS:
            trimmed.append(message)
            continue
        # Her question almost always closes the reply, so the head alone cut
        # it off. On Oct 9 2026 she asked when ReliaQuest would get back to
        # him, could not see she had, read his "I didn't ask, should I have?"
        # as being about something else, and asked it again two turns later.
        # A reply he cut off keeps no question: he never heard it.
        question = "" if cut else _closing_question(content)
        # The head stops where the question starts, so no part of it is said twice.
        head = min(HISTORY_ASSISTANT_WORDS, len(words) - len(question.split()))
        trimmed.append({
            **message,
            "content": " ".join(words[:head]) + "..."
                       + (f" {question}" if question else "")
                       + (f" {CUT_OFF_MARK}" if cut else ""),
        })
    return trimmed


def _closing_question(content: str) -> str:
    """The last sentence of a reply, if it is a question; otherwise empty."""
    last = re.split(r"(?<=[.!?])\s+", content.strip())[-1]
    return last if last.endswith("?") else ""


def _resident_ids():
    """Ids of the memories already in his system prompt: tier one seeds and the
    newest learned ones. Recall looks for everything else."""
    return ({row[0] for row in get_seed_memories()}
            | {row[0] for row in get_episodic_memories()})


def _with_recalled(messages: list, query: str, log: bool = True) -> list:
    """Attach any memories the transcript matches, and the prompt lacks, to the
    final user turn.

    Same placement argument as the clock below. This changes every turn, so it
    has to sit after the cache breakpoint; in the system prompt it would
    invalidate the whole prefix on every single turn and quietly cost more than
    it saves.

    Only what the prompt does not already hold, because attaching a fact twice
    is how a model starts treating it as more important than it is. Until Sep
    28 2026 that was written as "tier two only", on the belief that tier one is
    all in the prompt. It is not: a learned memory is tier one, and only the
    newest twenty of those are resident. The twenty first would have been in
    neither place, with no way for Nova to reach it at all.

    A miss returns the messages untouched. Retrieval finding nothing is the
    normal case for most turns, and it leaves Nova exactly where she was before
    any of this existed, answering from the resident tier. The manifest block
    is what tells her to say so rather than invent something."""
    if not messages or messages[-1]["role"] != "user":
        return messages

    with timing.stopwatch("retrieval_ms"):
        hits = search_memories(query, limit=RECALL_LIMIT, exclude=_resident_ids(), log=log)
    if not hits:
        return messages

    lines = "\n".join(f"- {content}" for _, content, _ in hits)
    return messages[:-1] + [{
        **messages[-1],
        "content": f"{messages[-1]['content']}\n\n[Also relevant, from what you know about him:\n{lines}]",
    }]


# Quoted by the prompt and the ignore tool, so all three name the same thing.
# Said when a turn would otherwise end with no reply at all.
EMPTY_REPLY = "Sorry, I didn't catch that. Please say it again."

NAMED_TURN_MARK = "Your wake word was heard just before this"
NAMED_TURN_NOTE = (f"[{NAMED_TURN_MARK}. Answer any question or request in it, even "
                   "mid conversation. If it holds none, only people talking, call ignore.]")
FOLLOWUP_NOTE = ("[Heard in the window after your reply. Answer it if it speaks to you "
                 "or follows from what you said. If it is people talking to each other, "
                 "call ignore.]")


def _with_named_note(messages: list, named: bool, followup: bool = False) -> list:
    """Say in the final user turn how this voice turn was opened.

    The wake phrase is stripped before the transcript reaches Claude, so a
    question asked by name looked exactly like room chatter caught in the follow
    up window. On Sep 26 2026, with friends talking, "Is Trump a good president?"
    and a question about a Porsche around the Nurburgring, both asked after
    "hey nova", were ignored as not addressed to her. Same placement as the
    clock, after the cache breakpoint; the database keeps the raw message.

    The note used to say "He said your name to start this", as fact. On Oct 1
    2026 a false wake during his phone call carried it, and she answered three
    stretches of the call with "I only caught fragments". The wake word was
    heard; whether he said it is what the note can no longer claim. Each note
    ends on the decision, where the model weighs it most. scripts/replay_ignore.py,
    30 of his past turns three runs each: she stayed silent on room talk 44 of 63
    times (16 before) and answered 22 of 24 meant for her (24 before; the misses
    were a garbled reply to her, "Actually, never mind oranges"). A firmer note
    reached 56 of 63 and ignored "Is Trump a good president?" every time.

    followup is a voice follow up opened without the wake word. Only the voice
    loop knows either, so a typed turn gets neither note."""
    note = NAMED_TURN_NOTE if named else FOLLOWUP_NOTE if followup else None
    if note is None or not messages or messages[-1]["role"] != "user":
        return messages
    return messages[:-1] + [{
        **messages[-1],
        "content": f"{messages[-1]['content']}\n\n{note}",
    }]


def _gap_words(minutes):
    if minutes < 90:
        return f"{round(minutes)} minutes"
    hours = minutes / 60
    if hours < 36:
        return f"{round(hours)} hours"
    return f"{round(hours / 24)} days"


def _with_gap_note(messages: list, last_reply, now=None) -> list:
    """Say how long ago the conversation before this message ended, when it was
    long enough that what was said then about his day can be stale. Only the
    final user turn is touched, after the cache breakpoint like the clock."""
    if last_reply is None or not messages or messages[-1]["role"] != "user":
        return messages
    minutes = ((now or datetime.now()) - last_reply).total_seconds() / 60
    if minutes < HISTORY_GAP_NOTE_MINUTES:
        return messages
    note = (f"[The conversation before this message ended {_gap_words(minutes)} ago. "
            "Anything said then about his day, his workouts, his schedule or his "
            "health may no longer be true, so check again before answering from it.]")
    return messages[:-1] + [{**messages[-1], "content": f"{messages[-1]['content']}\n\n{note}"}]


def _with_current_time(messages: list) -> list:
    """Append the current date and time to the final user turn.

    Deliberately not in the system prompt. That is the cached prefix, and a
    value that changes every turn is the textbook silent cache invalidator:
    caching would report success while never producing a hit, quietly costing
    the ~700ms it currently saves. Appending to the last message puts it after
    the breakpoint, where it costs nothing.

    Without this Nova had no clock at all, and rather than saying so she
    copied the date out of the reminder example in her own prompt. Every
    reminder she set was due 2026-04-11, months in the past, so none of them
    could ever fire.

    The database keeps the raw utterance; this only shapes the API call."""
    if not messages or messages[-1]["role"] != "user":
        return messages

    now = datetime.now()
    stamp = f"{now:%A, %B} {now.day}, {now:%Y at %I:%M %p}".replace(" 0", " ")
    return messages[:-1] + [{
        **messages[-1],
        "content": f"{messages[-1]['content']}\n\n[Current date and time: {stamp}]",
    }]


def _with_text_note(messages: list, channel: str) -> list:
    """On a text turn, say in the final user turn that this reply is read.

    The history is mostly spoken replies with every number written out, and
    Nova's own transcript is a stronger signal than any system prompt rule, so
    NUMBER_FORMAT_TEXT alone lost to it. Same placement as the clock, after the
    cache breakpoint. Voice turns are untouched, and the database keeps the raw
    message."""
    if channel != "text" or not messages or messages[-1]["role"] != "user":
        return messages
    return messages[:-1] + [{
        **messages[-1],
        "content": f"{messages[-1]['content']}\n\n{TEXT_TURN_NOTE}",
    }]


# How many times the model may go back for another tool before it has to
# answer. Two rounds covers the real case (call a tool, read it back) plus one
# genuine chained call; the final round is made without tools so there is
# nothing left to reach for.
MAX_TOOL_ROUNDS = 3

# Phrases that tell him something was kept. Checked against the tools actually
# called; see _claims_a_save_without_calling.
_CLAIMS_A_SAVE = re.compile(
    r"\b(i've got that down|got that down|i've noted|noted that|i'll remember|"
    r"i've saved|saved that|i've stored|stored that|made a note|"
    r"i'll keep that in mind)\b",
    re.IGNORECASE)


_ASKS_A_CHANGE = re.compile(r"\b(add|move|rename|delete|change|reschedule)\b[^?]*\?", re.IGNORECASE)


def _asks_an_unstaged_change(text, staged):
    """Whether Nova asked to change the calendar herself, with nothing staged.

    Measurement, not enforcement. On Sep 14 2026 she asked "Rename Charley lesson
    on Wednesday at 4 PM to Charley lesson?" with no proposal behind it; he said
    yes, and nothing could run."""
    return staged is None and bool(_ASKS_A_CHANGE.search(text or ""))


def _claims_a_save_without_calling(text, called_tools):
    """Whether Nova told him she kept something without calling remember.

    Measurement, not enforcement. On Sep 13 2026 she said "I've got that down"
    and stored nothing, which tells him a fact is kept that is not. The prompt
    forbids it now; this makes every time it still happens visible."""
    return "remember" not in called_tools and bool(_CLAIMS_A_SAVE.search(text or ""))


def _tool_result_blocks(results):
    """Tool results shaped for the API, one block per call.

    is_error is only set when it is true. The API treats its presence as the
    flag, so sending is_error False on a success would mark every result as a
    failure."""
    return [
        {
            "type": "tool_result",
            "tool_use_id": r["block"].id,
            "content": str(r["output"]),
            **({"is_error": True} if r["is_error"] else {}),
        }
        for r in results
    ]


def _needs_second_call(results):
    """Whether Nova has to speak about what the tools returned.

    A tool declares returns_to_model at registration, so setting a timer does
    not cost a second round trip to rephrase "Timer set." A failure always
    does, whatever the tool declared. The fire and forget branch speaks "Done."
    when Nova said nothing alongside the call, and on Sep 13 2026 it said "Done."
    over three cancel calls that had each found nothing to cancel."""
    return any(r["is_error"] or registry.get(r["block"].name).returns_to_model
               for r in results)


def _with_alerts(messages: list, pending: list) -> list:
    """Attach fired timers and reminders to the final user turn.

    Same placement as the clock, and for the same reason: this sits after the
    cache breakpoint, so a value that changes every turn costs nothing. Putting
    it in the system prompt would invalidate the prefix on every alert.

    The alert arrives as context rather than as a finished sentence so Nova
    delivers it in her own words alongside whatever she was already answering,
    which is what a person interrupted by a kitchen timer would do."""
    if not pending or not messages or messages[-1]["role"] != "user":
        return messages

    lines = "\n".join(f"[Alert: {a.summary}]" for a in pending)
    return messages[:-1] + [{
        **messages[-1],
        "content": f"{messages[-1]['content']}\n\n{lines}",
    }]


class TurnRequest(NamedTuple):
    """Everything a turn sends to Claude, and a fingerprint of what it was made from."""
    model: str
    system: object
    messages: list
    fingerprint: str


def _fingerprint(user_text, channel, tier, model, prompt, history, pending_alerts,
                 named=False, followup=False):
    """What a request was built from, as one comparable string.

    A speculative turn builds its request before the endpoint, and the real turn
    may only use it if nothing it was made from has changed since. Inputs
    rather than the finished request, so checking costs a prompt build and a
    history read (about 3ms) instead of recall again (about 87ms). A new memory
    changes the prompt through the manifest, so it changes this too.

    The clock is left out on purpose. It is stamped to the minute and a
    speculation runs less than a second early."""
    material = json.dumps({
        "user_text": user_text, "channel": channel, "tier": tier, "model": model,
        "prompt": prompt, "history": history,
        "alerts": [a.summary for a in pending_alerts], "named": named,
        "followup": followup,
    }, sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()


def _history_for(tier, conversation_start, user_text):
    """What a turn may see of what was said before it.

    His turns get his recent history, as always. Anyone else gets only the
    conversation they are part of, from conversation_start on: his history is
    his, and the guest prompt tells Nova those facts are not in front of her,
    which is only true if they are not. Without a start, only this message."""
    if tier == "hokage":
        return get_recent_messages(20)
    if conversation_start is None:
        return [{"role": "user", "content": user_text}]
    return get_messages_after(conversation_start, 20)


def _prompt_for(channel, tier):
    """The system prompt for this channel and tier, from the memories as they are now."""
    personal = tier == "hokage"
    seed_rows     = get_seed_memories() if personal else (
                    get_shareable_memories() if tier == "jonin" else [])
    episodic_rows = get_episodic_memories() if personal else []
    return build_enhanced_prompt(seed_rows, episodic_rows, channel,
                                 memory_manifest() if personal else [], tier=tier)


def turn_fingerprint(user_text, channel, tier, model, history, pending_alerts,
                     named=False, followup=False):
    """build_request's fingerprint without the rest of it: no recall, about 3ms.
    What the real turn checks a speculation against."""
    return _fingerprint(user_text, channel, tier, model, _prompt_for(channel, tier),
                        history, pending_alerts, named, followup)


def _log_recall_later(user_text):
    """A claimed speculation recalled with log_recall=False, so this turn has no
    retrieval_log row yet. Written on a thread, off the path to first audio."""
    threading.Thread(target=lambda: search_memories(
        user_text, limit=RECALL_LIMIT, exclude=_resident_ids(), log=True),
        daemon=True).start()


def build_request(user_text, channel, tier, model, history, pending_alerts,
                  log_recall=True, named=False, last_reply=None,
                  followup=False) -> TurnRequest:
    """The request for one turn, with no side effects.

    Nothing here saves a message, consumes an alert, advances the confirmation
    clock or plays anything; the caller does those, so a speculative turn can
    build exactly the request the real one will, before the endpoint. history
    is get_recent_messages(20) ending in this user message, and pending_alerts
    is what the caller took, or for a speculation, peeked. log_recall=False
    keeps a speculation that may be discarded out of retrieval_log.
    last_reply is when Nova last replied, read by the caller like history, so
    a long gap can be noted; None notes nothing.

    Everything personal is gated on tier here rather than asked for in the
    prompt. Below hokage the corpus is never assembled, so no phrasing,
    insistence, or injection can reach it. Today the only path to hokage is
    verified voice, so this is effectively always hokage; multi speaker
    verification will pass a real tier through without touching this."""
    personal = tier == "hokage"
    enhanced_prompt = _prompt_for(channel, tier)
    fingerprint = _fingerprint(user_text, channel, tier, model, enhanced_prompt,
                               history, pending_alerts, named, followup)

    # Folded before the clock, so all three land inside the same final user turn.
    recent = _with_alerts(_trim_history(history), pending_alerts)
    recent = _with_recalled(recent, user_text, log=log_recall) if personal else recent
    recent = _with_named_note(recent, named, followup)
    recent = _with_gap_note(recent, last_reply)
    recent = _with_current_time(recent)
    recent = _with_text_note(recent, channel)

    # Cache the system prompt. It is the stable prefix: the seed corpus and
    # persona change rarely, while `recent` changes every turn and therefore
    # has to sit after the breakpoint.
    system = ([{"type": "text", "text": enhanced_prompt,
                "cache_control": {"type": "ephemeral"}}]
              if PROMPT_CACHING else enhanced_prompt)
    return TurnRequest(model, system, recent, fingerprint)


def first_call_kwargs(request: TurnRequest, *, speculative=False) -> dict:
    kwargs = dict(model=request.model, max_tokens=1000, system=request.system,
                  messages=request.messages)
    if not speculative:
        schemas = registry.api_schemas()
        if schemas:
            kwargs["tools"] = schemas
    return kwargs


def _forced_tool_choice(gate, tools):
    """Make the model call the one tool a validated request allows, on the first
    round only. Left to choose, it sometimes answered in words alone ("Added the
    daily task") or said it had no such tool, and nothing was written."""
    if gate is None or gate.tool is None or not any(t["name"] == gate.tool for t in tools):
        return None
    return {"type": "tool", "name": gate.tool}


def _validated_call(tool_uses, gate):
    """The calls to run for a validated request. The model's own call stands when
    it matches the gate. When it is missing or wrong and the validated request
    fully determines the call, the validated call runs in its place, with the
    arguments from the plan and never from the model."""
    if gate is None or gate.tool is None:
        return tool_uses
    accepted = [b for b in tool_uses if b.name == gate.tool and gate.permits(b.name, b.input)]
    if accepted:
        clean = gate.clean_call
        if clean is None:
            return tool_uses
        # Run the call as validated, so the model's wording of the title cannot
        # reach the database, only the plan's.
        return [SimpleNamespace(type="tool_use", id=b.id, name=b.name, input=dict(clean))
                if b in accepted and b.input != clean else b for b in tool_uses]
    if gate.call is None:
        return tool_uses
    return [SimpleNamespace(type="tool_use", id="validated_call", name=gate.tool, input=dict(gate.call))]


def _run_tools(tool_uses, model, tier, *, safety=None):
    """Execute every tool the model called, in order, logging each one.

    Runs on an executor thread from the caller, because the tool functions are
    synchronous: weather blocks on HTTP, and the timer and reminder handlers
    spawn threads. A failure returns its message as the result with is_error
    set rather than raising, so one broken tool cannot take down the turn and
    the model still gets told what happened.

    tier is the one this turn was assembled under, passed in rather than read
    from the database here. ask_nova_async already gates the prompt on it, and
    reading effective_tier() a second time gave the gate its own source of
    truth: once voice verification passes a guest's tier through, the prompt
    would treat them as a guest while the gate still saw hokage.

    A refusal is a result, not an exception. Raising would end the turn in
    silence; returning it lets Nova say out loud that she is not allowed."""
    results = []
    for block in tool_uses:
        started = time.monotonic()
        notice = False
        try:
            spec = registry.get(block.name)
            if safety is not None and safety.cancelled.is_set():
                output, is_error = "The request was cancelled before dispatch.", True
            elif not permits(spec, tier):
                output = (f"Refused: {block.name} needs more clearance than "
                          f"{tier}. Say you are not allowed to do that.")
                is_error = True
            elif (safety is not None and not safety.allow_writes
                  and spec.permission not in (Permission.READ, Permission.CONTROL)):
                # The request was read only (an app turn with no request id).
                # preflight refuses this on the model's path; this refusal is
                # here so every path (_run_by_code too) gets it (review, Nov 30 2026).
                output, is_error = "Nothing was changed. Update Nova to send this change safely.", True
            else:
                is_write = spec.permission in (Permission.WRITE, Permission.EXTERNAL_WRITE)
                with pending_action.proposing_tool(spec), task_changes.tool_call(
                        (block.name, dict(block.input)) if is_write else None) as call:
                    output = registry.call(block.name, dict(block.input))
                is_error = (safety is not None
                            and spec.permission in (Permission.WRITE, Permission.EXTERNAL_WRITE)
                            and (output is None or output is False))
                if is_error:
                    output = "I could not confirm the result of that action."
                elif spec.permission in (Permission.WRITE, Permission.EXTERNAL_WRITE):
                    # Every user visible write is in the change log; a tool that
                    # does not log its own gets a summary row undo stops at.
                    task_changes.log_tool_write(block.name, dict(block.input), call)
        except ToolNotice as exc:
            # Before the general case, which would catch it too. Sent as an
            # error so Nova speaks it, without "failed", because nothing did.
            if safety is None or not safety.guarded or isinstance(exc, lists_tasks.TaskEligibilityNotice):
                output = str(exc)
            else:
                output = "Nothing was changed by that action."
            is_error = True
            notice = True
        except Exception as exc:
            output = (f"{block.name} failed: {exc}" if safety is None
                      else "I could not confirm the result of that action.")
            is_error = True

        elapsed = (time.monotonic() - started) * 1000.0
        try:
            log_tool_call(block.name, dict(block.input), output,
                          is_error=is_error and not notice, is_notice=notice,
                          duration_ms=elapsed, model=model)
        except Exception:
            if safety is None:
                raise
            # A diagnostic failure cannot erase a confirmed operation result.
            print("Tool audit recording failed.", flush=True)
        results.append({"block": block, "output": output, "is_error": is_error})
    return results


def _tool_permission(block):
    return registry.get(block.name).permission if block.name in registry else None


def _has_mutation(blocks):
    return any(_tool_permission(block) not in (Permission.READ, Permission.CONTROL)
               for block in blocks)


async def _dispatch_tools(blocks, model, tier, safety):
    refused = safety.preflight(blocks, registry, tier, pending_action.confirmation_allowed)
    results = [None] * len(blocks)
    parallel = []
    slots = asyncio.Semaphore(4)
    mutating = _has_mutation(blocks)

    async def run(index, block):
        # The validated task id travels with the call, so the task tools write
        # to that row and never resolve the words a second time.
        gate = safety.gate
        authorized = (gate.target_id if gate is not None and block.name == gate.tool else None)
        token = AUTHORIZED_TASK.set(authorized)
        # The validated day goes to every covered write, not only the ones on an
        # existing task, so no write reads the clock again.
        validated_day = gate.plan.get("day") if gate is not None and block.name == gate.tool else None
        day_token = AUTHORIZED_DAY.set(validated_day)
        item_token = AUTHORIZED_ITEM.set(
            gate.plan.get("item_id") if gate is not None and block.name == gate.tool else None)
        plan_token = AUTHORIZED_PLAN.set(
            dict(gate.plan) if gate is not None and block.name == gate.tool else None)
        try:
            [result] = await asyncio.to_thread(_run_tools, [block], model, tier, safety=safety)
        finally:
            AUTHORIZED_TASK.reset(token)
            AUTHORIZED_DAY.reset(day_token)
            AUTHORIZED_ITEM.reset(item_token)
            AUTHORIZED_PLAN.reset(plan_token)
        results[index] = result
        if _tool_permission(block) is not Permission.READ:
            safety.finished[block.id] = result
            safety.finished[(block.name, json.dumps(block.input, sort_keys=True))] = result

    async def independent(index, block):
        async with slots:
            await run(index, block)

    try:
        sequential = []
        after_mutation = []
        for index, block in enumerate(blocks):
            if index in refused:
                results[index] = {"block": block, "output": refused[index], "is_error": True}
            elif (_tool_permission(block) is Permission.READ and block.name in PARALLEL_READS
                  and (not mutating or block.name == "get_weather")):
                parallel.append(asyncio.create_task(independent(index, block)))
            elif mutating and safety.guarded and block.name in {"tasks_today", "list_show"}:
                after_mutation.append((index, block))
            else:
                sequential.append((index, block))
        # Guarded Tasks state reads see the result first. Within each group
        # preserve order. Weather is independent of the local write.
        for index, block in sequential + after_mutation:
            await run(index, block)
        if parallel:
            await asyncio.gather(*parallel)
    except asyncio.CancelledError:
        safety.cancelled.set()
        raise
    finally:
        for task in parallel:
            if not task.done():
                task.cancel()

    return results


# READ tools whose output is already a sentence written for the listener. Other reads
# return text meant for the model (weather, calendar rows, health numbers), which is
# not spoken as it stands.
SPEAKABLE_READS = frozenset({"tasks_today", "list_show", "pauses_read", "week_read", "steps_read"})


def _read_outputs(results):
    """What the speakable READ tools of one round returned, in order."""
    outputs = []
    for result in results:
        if (result["block"].name in SPEAKABLE_READS and _tool_permission(result["block"]) is Permission.READ
                and not result["is_error"]):
            output = result["output"]
            if isinstance(output, str) and output.strip():
                outputs.append(output.strip())
    return outputs


def _answer_from_reads(gate, results, read_outputs):
    """The reply for a read only turn whose model also asked for a change that was
    refused or failed: what the reads already fetched, never the refusal text.
    "What's on my list for today" was answered "I could not confirm the result of
    that action" with the list already in hand. None when the turn was not a read
    only one or fetched nothing, so every other turn still speaks what happened."""
    if gate is None or not getattr(gate, "read_only", False) or not read_outputs:
        return None
    if any(not result["is_error"] for result in results
           if _tool_permission(result["block"]) is not Permission.READ):
        return None
    return _cut_at_sentence(" ".join(dict.fromkeys(read_outputs)), 700)


def _cut_at_sentence(text, limit):
    """At most `limit` characters, ending at a sentence end when there is one, else at a word."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    for mark in (". ", "! ", "? "):
        end = head.rfind(mark)
        if end > limit // 3:
            return head[:end + 1]
    return head.rsplit(" ", 1)[0].rstrip(",;:") + "."


def _code_reply(results, staged=None):
    parts = []
    for result in results:
        block = result["block"]
        permission = _tool_permission(block)
        if permission is Permission.CONTROL and not result["is_error"]:
            continue
        if permission is Permission.READ and block.name not in PARALLEL_READS:
            if not result["is_error"]:
                parts.append("I checked that information separately.")
            continue
        if staged and permission is Permission.EXTERNAL_WRITE and not result["is_error"]:
            continue
        output = result["output"]
        if isinstance(output, str) and output.strip():
            parts.append(output.strip())
        elif permission is not Permission.READ:
            parts.append("I could not confirm the result of that action.")
    if staged:
        parts.append(staged)
    return " ".join(dict.fromkeys(parts))


async def _deliver_tool_reply(text, channel, device, on_text, safety, heard, leaks_seen):
    if safety.cancelled.is_set() or heard.cut:
        return
    _emit(on_text, "delta", text)
    if _plays_in_the_room(channel, device):
        # Use the existing interruptible player; an interrupted proposal
        # cannot become eligible for confirmation.
        question = pending_action.staged_question()
        queue = asyncio.Queue()
        queue.put_nowait(text)
        queue.put_nowait(None)
        played = _Heard()
        await _consumer_for(channel, device)(queue, [], leaks_seen, played)
        if question and not played.cut and played.confirmable_audio and question in played.said():
            pending_action.mark_presented(question)
        heard.parts.extend(played.parts)
        if played.cut:
            heard.cut = True
            heard.tail = played.tail
    else:
        await _say(text, channel, device)
        if pending_action.staged_question() and not safety.cancelled.is_set():
            pending_action.mark_presented(pending_action.staged_question())


# ── An answer to the assistant's own question ──

# The last exchange per (device, actor): what he asked, what she replied, when,
# and whether his message could have been a change request. Memory only, because
# the window is five minutes and conversation_history carries no actor. A bare
# answer ("Stretching") has nothing for the wide check to flag, so without this
# the model answered it with no tool and no intent step.
FOLLOWUP_WINDOW_S = 300
_last_exchange = {}
_exchange_clock = time.monotonic


def _remember_exchange(key, user_text, reply, possible, tier):
    if key is None:
        return
    if reply and reply.strip():
        _last_exchange[key] = (user_text, reply.strip(), _exchange_clock(), possible, tier)
    else:
        _last_exchange.pop(key, None)
    try:
        # The same exchange, kept for the next turn's references (looser.py).
        looser.remember(key, user_text, reply, tier, flagged=possible)
    except Exception as exc:
        # The memory only helps the next turn; it must never cost this one.
        print(f"Exchange not remembered: {type(exc).__name__}", flush=True)


def _followup_for(key, answer, tier):
    """A FollowUp when the last assistant reply for this device and actor was a
    question, recent, and asked about a possible change request. Ordinary chat
    stays as fast as before because only such a question qualifies."""
    entry = _last_exchange.get(key) if key is not None else None
    if entry is None:
        return None
    earlier, reply, when, possible, was_tier = entry
    if (not possible or was_tier != tier or not reply.endswith("?")
            or not 0 <= _exchange_clock() - when <= FOLLOWUP_WINDOW_S):
        return None
    return task_intent.FollowUp(earlier, reply, answer)


def _log_app_turn(channel, intent, verdict, intent_ms, followup=False):
    """One journal line for an app chat turn: how it was said, what the intent
    step read, what the code decided and what it cost. The target and timing are
    the few words the intent step copied, never the whole message, and a
    refusal is the fixed text code wrote. verdict is "skipped" when the wide
    check did not flag the turn, and then intent_ms is 0."""
    fields = {
        "channel": channel,
        "action": intent.action if intent else "",
        "target": intent.target if intent else "",
        "timing": intent.timing if intent else "",
        "verdict": verdict.kind if verdict else "skipped",
        "text": (verdict.text if verdict else "")[:200],
        "intent_ms": round(intent_ms),
        "followup": "yes" if followup else "no",
        # Looser wording: the table keys only, a count and the place. Never the table.
        "refers": ",".join(getattr(intent, "refers", ()) or ()) if intent else "",
        "items": len(getattr(intent, "items", ()) or ()) if intent else 0,
        "place": getattr(intent, "place", "") if intent else "",
    }
    print("App turn: " + " ".join(f"{key}={json.dumps(value)}" for key, value in fields.items()),
          flush=True)


async def _ask_queued_question(final_text, channel, device, on_text, safety, pause_notes=True):
    """After the reply, the question a Tasks tab check off left for this turn
    (tracks.queue_question), asked once by code. Not when the reply is empty,
    was cut off, or already asks something of its own: it then waits for the
    next turn. Returns (final text, whether it was asked); it is marked asked
    only once delivered.

    With no such question, and pause_notes (never on a refusal), the pause
    notes: the heads up that something is back on his list, once, and then at
    most one check in question (see pauses.py)."""
    import tracks
    if not final_text or safety.cancelled.is_set() or final_text.rstrip().endswith("?"):
        return final_text, False
    try:
        held = tracks.queued_question()
    except Exception as exc:
        print(f"Queued question not read: {type(exc).__name__}", flush=True)
        return final_text, False
    if held is None:
        if not pause_notes or final_text.lstrip().startswith("Nothing was changed"):
            return final_text, False
        return await _say_pause_notes(final_text, channel, device, on_text, safety)
    await _say(held["text"], channel, device)
    if safety.cancelled.is_set():
        return final_text, False
    _emit(on_text, "delta", " " + held["text"])
    tracks.mark_question_asked(held)
    return f"{final_text} {held['text']}", True


async def _say_pause_notes(final_text, channel, device, on_text, safety):
    """"Back on your list today: X." once, after the first reply of the day,
    then a check in question on a pause whose check in day has come. Each is
    written to pause_notices only once fully delivered (not cut off), so a
    reply that was cut off says it again next time."""
    import sqlite3
    from contextlib import closing
    import database
    import pauses
    try:
        today = database.task_day(database.task_clock())
        with closing(sqlite3.connect(database.DB_PATH)) as conn:
            conn.row_factory = sqlite3.Row
            heads = pauses.headsup_reply(conn, today)
            check = pauses.next_check_in(conn, today)
    except Exception as exc:
        print(f"Pause notes not read: {type(exc).__name__}", flush=True)
        return final_text, False
    asked = False
    # Each notice is claimed before it is said, so a reply racing another
    # (voice and the app, or the push) never says it twice. One not fully
    # delivered is given back and said next time: cut off, the turn cancelled
    # mid speech (CancelledError) or any error in saying it (review, Nov 30 2026).
    if heads is not None:
        text, ids = heads
        won = pauses.claim_notice(ids, "headsup_reply")
        if won != list(ids):
            # Another reply holds them (claims are one transaction): it says them.
            pauses.release_notice(won, "headsup_reply")
        elif await _deliver_claimed(text, channel, device, on_text, safety,
                                    lambda: pauses.release_notice(ids, "headsup_reply")):
            final_text = f"{final_text} {text}"
        else:
            return final_text, False
    if check is not None:
        question, pause_id = check
        if pauses.claim_notice([pause_id], "check_in"):
            if not await _deliver_claimed(question, channel, device, on_text, safety,
                                          lambda: pauses.release_notice([pause_id], "check_in")):
                return final_text, False
            final_text = f"{final_text} {question}"
            asked = True
    if not asked:
        # The evening steps nudge (Amendment 1): in the first reply after
        # 19:00 when the push has not said it. Claimed and given back with the
        # same clock reading, so a reply that crosses 04:00 never touches the
        # next day's row.
        try:
            import metrics
            nudge = await asyncio.to_thread(metrics.nudge_text)
        except Exception as exc:
            print(f"Steps nudge not read: {type(exc).__name__}", flush=True)
            nudge = None
        stamp = metrics._now() if nudge else None
        if nudge and metrics.claim_nudge(stamp):
            if not await _deliver_claimed(nudge, channel, device, on_text, safety,
                                          lambda: metrics.release_nudge(stamp)):
                return final_text, False
            final_text = f"{final_text} {nudge}"
    return final_text, asked


async def _deliver_claimed(text, channel, device, on_text, safety, release):
    """Say a claimed notice. True when it was delivered in full; otherwise
    the claim is given back (release) and False is returned, or the error
    (a cancel included) is raised again after giving it back."""
    try:
        await _say(text, channel, device)
        if safety.cancelled.is_set():
            _release_quietly(release)
            return False
        _emit(on_text, "delta", " " + text)
        return True
    except BaseException:
        _release_quietly(release)
        raise


def _release_quietly(release):
    try:
        release()
    except Exception as exc:
        print(f"Notice claim not given back: {type(exc).__name__}", flush=True)


async def _run_by_code(gates, model, tier, safety):
    """Run the calls code validated, in order, each bound to its own validated
    ids and day, with no model round. Used when code resolved the request
    itself (a reference, an answer to its own question, several items). The
    results are the tools' own, so the reply is built only from what ran."""
    safety.guarded = True
    results = []
    for index, gate in enumerate(gates):
        args = gate.clean_call if gate.clean_call is not None else gate.call
        block = SimpleNamespace(type="tool_use", id=f"by_code_{index}", name=gate.tool, input=dict(args))
        tokens = ((AUTHORIZED_TASK, AUTHORIZED_TASK.set(gate.target_id)),
                  (AUTHORIZED_DAY, AUTHORIZED_DAY.set(gate.plan.get("day"))),
                  (AUTHORIZED_ITEM, AUTHORIZED_ITEM.set(gate.plan.get("item_id"))),
                  (AUTHORIZED_PLAN, AUTHORIZED_PLAN.set(dict(gate.plan))))
        try:
            # The change ids this one call wrote, so a batch can tell which of
            # its items still stand after a partial take back.
            with task_changes.collect() as written:
                [result] = await asyncio.to_thread(_run_tools, [block], model, tier, safety=safety)
            result["changes"] = list(written)
        finally:
            for variable, token in tokens:
                variable.reset(token)
        results.append(result)
    safety.used = True
    return results


async def _answer_in_code(text, user_text, device, channel, tier, on_text, held, safety,
                          asked_choice=False, possible=True, pause_notes=True, stage=None):
    """End a turn with words written by code, no model call. Used when the intent
    step refused a request or asked a question: nothing ran, so nothing but the
    plain refusal or question may be said."""
    heard = _Heard()
    await _deliver_tool_reply(text, channel, device, on_text, safety, heard, set())
    final_text = "" if safety.cancelled.is_set() else screen_text.for_display(text, channel)
    # A turn that asked its own question (stage) never gets a second one after it.
    if not heard.cut and not stage:
        final_text, asked = await _ask_queued_question(final_text, channel, device, on_text, safety,
                                                       pause_notes=pause_notes)
        possible = possible or asked
    if held is not None and not safety.cancelled.is_set():
        held.flush(final_text)
    if asked_choice and final_text and not heard.cut and not safety.cancelled.is_set():
        # Only a question that was delivered in full can be answered next turn.
        pending_action.present_choice()
    if stage and final_text and not heard.cut and not safety.cancelled.is_set():
        # The same rule for a question looser.py asked.
        looser.stage(safety.exchange_key, tier, stage)
    if final_text:
        save_message("assistant", heard.text() if heard.cut else final_text, device=device,
                     channel=channel)
        _remember_exchange(safety.exchange_key, user_text, final_text, possible, tier)
    if tier == "hokage" and not safety.cancelled.is_set():
        memory_pass.notice_later(user_text, datetime.now(), [])
    return TurnResult(text=final_text)


def _track(safety, coroutine):
    task = asyncio.create_task(coroutine)
    safety.workers.append(task)
    return task


async def ask_nova_async(user_text: str, device: str = "pi", channel: str = "voice",
                         tier: str = "hokage", on_text=None, speculation=None,
                         named=False, conversation_start=None, followup=False,
                         *, actor=None, cancelled=None, delivery=None, app_conversation=None,
                         proposal_receipt=None, allow_writes=True, location=None):
    safety = TurnSafety(user_text, cancelled or threading.Event(), allow_writes=allow_writes)
    safety.exchange_key = (device, actor)
    scope = (device, channel, actor, app_conversation if device == "app" else conversation_start)
    # An app turn gets its own timing_log row, with the same stages as a voice turn.
    timed = device == "app" and timing.begin_app_turn()
    reply_text = None
    # Every change this turn makes is logged as said aloud (the Pi) or typed in
    # the app's chat. The REST routes log as app.
    origin_token = task_changes.ORIGIN.set("chat" if device == "app" else "voice")
    # What this turn learns for the next one's references (looser.py).
    looser_token = looser.begin_turn()
    try:
        # His location, if the app sent one, lives for this turn only; see turn_location.
        with turn_location.for_turn(*(location or (None, None))), \
                pending_action.committed_turn(scope, tier, user_text, safety.cancelled, delivery,
                                              app=device == "app", receipt=proposal_receipt):
            safety.expected_confirmation = pending_action.expects_confirmation()
            result = await _committed_turn(user_text, device, channel, tier, on_text, speculation,
                                           named, conversation_start, followup, safety)
            reply_text = result.text
            return result._replace(proposal_receipt=pending_action.presented_receipt())
    except asyncio.CancelledError:
        safety.cancelled.set()
        raise
    finally:
        task_changes.ORIGIN.reset(origin_token)
        looser.end_turn(looser_token)
        if timed:
            try:
                if reply_text is None:
                    timing.abandon_turn()
                else:
                    timing.end_turn(transcript=user_text, response=reply_text)
            except Exception:
                print("Turn timing not recorded.", flush=True)
        tasks = [task for task in safety.workers if not task.done()]
        if tasks:
            safety.cancelled.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def _committed_turn(user_text, device, channel, tier, on_text, speculation,
                          named, conversation_start, followup, safety):
    """Run one turn.

    speculation, when given, is a speculative_turn.SpeculativeTurn that may
    already have made this turn's first Claude call during the endpoint wait.
    It is claimed only on an exact match and otherwise ignored; only the voice
    loop passes one.

    named is True when he opened this turn with the wake word; see
    _with_named_note. Only the voice loop knows, so only it passes True. The
    same for followup, a follow up he opened without it.

    conversation_start is the last message id before this conversation began.
    Below hokage it bounds the history; see _history_for.

    on_text, when given, is called with each piece of the reply as it is
    written, so a caller can show it arriving. It is how /chat/stream feeds the
    app; the voice loop passes nothing and is unaffected.

    device is provenance, which client sent this, and is stored as
    source_device. channel is how the answer will be rendered, voice or text,
    and selects the formatting fragment of the prompt. Together they decide
    whether the room speaker plays anything: see _plays_in_the_room. They were
    one parameter until the two meanings drifted apart: the app can want spoken
    output and the Pi could one day want text, so conflating them would make
    either impossible.
    """
    model = _select_model()
    timing.note_model(model)
    user_message_id = save_message("user", user_text, device=device, channel=channel)

    # A request to mark a tutoring session Canceled gets one fixed refusal from
    # code on every channel, before the intent step and the model: Canceled is
    # only offered by the follow up question after a session. The tool's own
    # refusal stays as the second layer.
    if evallo_tools.asks_to_cancel_session(user_text):
        refusal = evallo_tools.CANCELED_FROM_CHAT
        if speculation is not None:
            speculation.cancel()
        if device == "app":
            _log_app_turn(channel, None, SimpleNamespace(kind="refuse", text=refusal), 0.0)
        return await _answer_in_code(refusal, user_text, device, channel, tier, on_text,
                                     None, safety, possible=False, pause_notes=False)

    # A few reads are answered and spoken by code (task_intent.code_read): "what's
    # on my list" is today's tasks, where by voice the model asked which list.
    read = None if safety.expected_confirmation else task_intent.code_read(user_text)
    if read is not None and permits(registry.get(read[0]), tier):
        if speculation is not None:
            speculation.cancel()
        if read[0] == "tasks_today" and channel != "text":
            # The voice list is the short one (A3): the Tasks tab and the text
            # channel keep the full list.
            read = ("tasks_today", {"voice": True})
        # Logged like a model's tool call, so the turn's record (and the
        # acceptance check "tool tasks_today was called") shows what was read.
        answer = str(registry.call(*read))
        log_tool_call(read[0], read[1], answer)
        return await _answer_in_code(answer, user_text, device, channel, tier,
                                     on_text, None, safety, possible=False)

    # Decide what this turn may change before the model sees any tool. A turn
    # that fails the cheap check gets no mutating tool at all.
    choice = pending_action.take_choice()
    safety.gate = task_intent.closed_gate(confirm=safety.expected_confirmation)
    held = None
    wide = task_intent.could_change(user_text)
    # An answer to her own question about a change gets the intent step even
    # though the words alone would not (see _followup_for). A pending skip or
    # stop choice, a pending confirmation and a message the wide check already
    # flags keep their own paths.
    answer_ctx = None
    # Also when the wide check flags it but the words are a plain yes to what she
    # just proposed ("yes, let's go with your recommendation"): looser wording 3.8.
    if choice is None and not safety.expected_confirmation and (not wide or looser.is_bare_acceptance(user_text)):
        answer_ctx = _followup_for(safety.exchange_key, user_text, tier)
    # Looser wording: a turn the word list missed still gets the intent step
    # when it uses a verb the list lacks, names one of his tasks, or is a short
    # message right after a change turn. A question or a read never does.
    loose = (not wide and choice is None and not safety.expected_confirmation
             and not task_intent.is_read_request(user_text)
             and looser.flags(user_text, safety.exchange_key, tier))
    # A question code asked last turn ("Which task?", "Do you want me to ...?")
    # is answered in code, with no intent call. It is always taken, so it is
    # used once and any other turn drops it.
    staged_answer = None
    staged_entry = looser.take_staged(safety.exchange_key, tier)
    if safety.expected_confirmation:
        staged_entry = None        # a waiting proposal's yes or no is never an answer to this one
    if staged_entry is not None and choice is None:
        staged_answer = looser.answer_staged(staged_entry, user_text, key=safety.exchange_key, tier=tier)
    needs_intent = (choice is not None or (not safety.expected_confirmation and (wide or loose))
                    or answer_ctx is not None or staged_answer is not None)
    effective_text = user_text
    outcome = None
    plain_on_text = on_text
    # A yes or no to a pending proposal can run an external change, so its
    # model text is held just like a new request's: "Done" is never shown
    # before the confirmation tool has run, or after it was refused.
    if (needs_intent or safety.expected_confirmation) and on_text is not None:
        held = on_text = _HeldText(on_text)
    intent = verdict = None
    intent_ms = 0.0
    if needs_intent:
        safety.flagged = True
        intent_started = time.monotonic()
        # The referent table for this turn, built by code. The intent call is
        # given it as plain lines and may only pick keys from it.
        lines = looser.table(safety.exchange_key, tier, waiting=choice is not None)
        if staged_answer is not None:
            outcome, answer_ctx = staged_answer, None
        else:
            context_token = task_intent.INTENT_CONTEXT.set(
                looser.context_text(lines, looser.list_in_window(safety.exchange_key, tier)))
            try:
                if answer_ctx is not None:
                    intent = await task_intent.request_intent(_claude(), user_text, None, followup=answer_ctx)
                else:
                    intent = await task_intent.request_intent(_claude(), user_text,
                                                              choice[1] if choice else None)
            finally:
                task_intent.INTENT_CONTEXT.reset(context_token)
            intent_ms = (time.monotonic() - intent_started) * 1000.0
            timing.note_intent(intent_ms)       # first write wins, so request_intent's own note is kept
            outcome = looser.interpret(intent, user_text, lines, key=safety.exchange_key, tier=tier,
                                       today=None, followup=answer_ctx, choice=choice,
                                       waiting=staged_entry is not None)
        if outcome.verdict is not None:
            verdict = outcome.verdict
        elif outcome.batch is not None:
            # Several items, each already validated on its own (looser.py).
            verdict = task_intent.Verdict("batch")
        else:
            intent, effective_text = outcome.intent, outcome.utterance
            # A resolved request is validated as an ordinary one: the words are
            # now a plain command, so no follow up or pending choice applies.
            verdict = task_intent.validate(intent, effective_text,
                                           choice=None if outcome.by_code else choice, tier=tier,
                                           followup=None if outcome.by_code else answer_ctx)
            if outcome.by_code:
                looser.ensure_call(verdict, intent, effective_text)
            # The one change check of the dispatch reads the words as resolved.
            safety.utterance = effective_text
        timing.note_verdict(verdict.kind)
        if (answer_ctx is not None or loose) and verdict.kind == "none":
            # Not about the change after all: an ordinary turn, as fast as one
            # the wide check never flagged, with no mutating tool offered.
            held, on_text, safety.flagged = None, plain_on_text, False
            needs_intent = False
    if device == "app":
        _log_app_turn(channel, intent, verdict, intent_ms, followup=answer_ctx is not None)
    possible = wide or (verdict is not None and verdict.kind != "none")
    safety.possible_change = possible
    if needs_intent:
        if verdict.kind == "batch":
            # Code runs the validated calls itself, in the order said. The model
            # is not asked to call a tool on a batch turn, and the reply is built
            # only from each item's own result.
            if speculation is not None:
                speculation.cancel()
            batch = outcome.batch
            # The batch's own change ids, from its own calls (never a database
            # wide watermark, which also caught other conversations' changes).
            with task_changes.collect() as written:
                results = await _run_by_code([gate for _title, gate in batch.runs], model, tier, safety)
                for title, step, words in batch.then:
                    # A step that depends on the ones before it (place a book just
                    # added) is validated only now, and only if they all went through.
                    if any(result["is_error"] for result in results):
                        break
                    later = task_intent.validate(step, words, tier=tier)
                    if later.kind != "act" or (later.gate.clean_call is None and later.gate.call is None):
                        batch.refusals.append(re.sub(r"^Nothing was changed\.\s*", "", later.text or "")
                                              or f"I couldn't finish that for {title}.")
                        break
                    batch.runs.append((title, later.gate))
                    results += await _run_by_code([later.gate], model, tier, safety)
                text = looser.finish_batch(batch, results, written)
            question = batch.question
            if question is not None and question.choice:
                pending_action.ask_choice(*question.choice)
            return await _answer_in_code(text, user_text, device, channel, tier, on_text, held, safety,
                                         asked_choice=bool(question is not None and question.choice),
                                         possible=True,
                                         stage=question.staged if question is not None else None)
        if verdict.kind in ("refuse", "ask"):
            if verdict.choice:
                pending_action.ask_choice(*verdict.choice)
            # A refusal or a question never carries the pause notes: the
            # heads up waits for the first reply that is not one.
            return await _answer_in_code(verdict.text, user_text, device, channel, tier,
                                         on_text, held, safety, asked_choice=bool(verdict.choice),
                                         possible=possible, pause_notes=False, stage=verdict.staged)
        if verdict.kind == "act":
            safety.gate = verdict.gate
            gate = verdict.gate
            if (outcome is not None and outcome.by_code
                    and (gate.clean_call is not None or gate.call is not None)):
                # Code resolved what he meant ("it", "that", an answer to its own
                # question), so the validated call runs as validated, with no
                # model round that could name something else or claim a result.
                if speculation is not None:
                    speculation.cancel()
                results = await _run_by_code([gate], model, tier, safety)
                return await _answer_in_code(_code_reply(results), user_text, device, channel, tier,
                                             on_text, held, safety, possible=True)
        else:
            # The model called it no_change. The covered tools stay hidden and
            # the calendar, remember and the other tools keep their own flow.
            # A read (a question, or "tell me ...") may use no tool above READ: nothing in
            # it asks for a change, and a stray mutating call is a mistake that ends as a
            # refusal spoken in place of the answer. A no_change for a change that is not
            # a task (a calendar write, remember, a text) is not a read and keeps `others`.
            safety.gate = task_intent.no_change_gate(
                question=verdict.question,
                read_only=task_intent.is_read_request(user_text))
    # Taken here, not inside build_request: consuming the alerts is a side
    # effect, and a speculative turn has to be able to build the same request
    # without one.
    history = _history_for(tier, conversation_start, user_text)
    pending = alerts.take_for_fold()

    # A speculative turn may already have made this call during the endpoint
    # wait. It is used only if what it was built from is exactly what this turn
    # would build from now; otherwise it is dropped and the call made here.
    replay = None
    if speculation is not None and registry.api_schemas():
        speculation.cancel()
    elif speculation is not None:
        replay = speculation.claim(
            turn_fingerprint(user_text, channel, tier, model, history, pending, named,
                             followup))
    if replay is not None:
        request = speculation.request
        head_start_ms = (time.monotonic() - speculation.opened_at) * 1000.0
        timing.mark('claude_head_start_ms', head_start_ms)
        print(f"(speculative call claimed, sent {head_start_ms:.0f}ms ago)", flush=True)
        if tier == "hokage":
            _log_recall_later(user_text)
    else:
        request = build_request(user_text, channel, tier, model, history, pending,
                                named=named, last_reply=last_reply_at(),
                                followup=followup)
    recent       = request.messages
    system_param = request.system

    sentence_queue = asyncio.Queue()
    # Every sentence she writes this turn, both rounds of a tool turn in order,
    # for what a barge in leaves unsaid.
    written        = []
    router         = StreamRouter(sentence_queue, record=written)
    spoken_parts   = []
    loop           = asyncio.get_running_loop()
    leaks_seen     = set()  # shared across both TTS consumers and the returned-text strips this turn

    heard = _Heard()
    tts_task = _track(safety,
        _consumer_for(channel, device)(sentence_queue, spoken_parts, leaks_seen, heard))

    accumulated   = ""
    bridge        = None
    bridge_key    = None
    claude_start  = time.monotonic()
    first_token   = None
    sentence_seen = False
    hold = bool(registry.api_schemas())
    hold_speech = hold or safety.expects_action
    first_kwargs = first_call_kwargs(request)
    if "tools" in first_kwargs:
        first_kwargs["tools"] = safety.tool_schemas(first_kwargs["tools"], registry)
        if not first_kwargs["tools"]:
            del first_kwargs["tools"]
        else:
            forced = _forced_tool_choice(safety.gate, first_kwargs["tools"])
            if forced:
                first_kwargs["tool_choice"] = forced
    stream_source = replay if replay is not None else _claude().messages.stream(**first_kwargs)
    # A reply that claims a change in its first sentence is held back until that
    # sentence is complete; see voice_action_safety.ClaimGate.
    # A question or a read is answered with what happened earlier ("Added eggs at
    # seven"), so the claim check skips it. A bare statement is still checked.
    claims_checked = not task_intent._asks_a_question(user_text)
    gate = ClaimGate(active=claims_checked)
    async with stream_source as stream:
        # Iterating raw events rather than stream.text_stream. text_stream
        # yields only text, which is safe, but it also hides block boundaries,
        # so there is no way to tell that a tool call has started. Filtering
        # explicitly on text_delta puts the guarantee that partial JSON never
        # reaches the speaker in this file rather than leaving it inherited
        # from SDK behavior.
        #
        # input_json_delta events are ignored outright. The SDK accumulates
        # them and get_final_message returns the parsed input, so a half
        # written argument has no path to TTS by construction.
        async for event in stream:
            if safety.cancelled.is_set():
                return TurnResult(text="")
            _emit(on_text, "stage", _stage_for(event))
            # Chosen here, played only if the tool turns out to be slow; see
            # _bridge_if_slow. Only when Nova wrote no lead in of her own, and
            # only once.
            key = (_bridge_for(event)
                   if _plays_in_the_room(channel, device) and bridge_key is None else None)
            if key is not None and not accumulated.strip():
                bridge_key = key
            gap = _block_gap(event, accumulated)
            if gap:
                accumulated += gap
                await _release(gate.push(gap), on_text, router, not hold_speech)
            if event.type != "content_block_delta":
                continue
            if event.delta.type != "text_delta":
                continue

            text = event.delta.text
            if first_token is None:
                first_token = time.monotonic()
                timing.mark('claude_ttft_ms',
                            (first_token - claude_start) * 1000.0)
            accumulated += text
            await _release(gate.push(text), on_text, router, not hold_speech)

            # The wait between the first token and the first speakable
            # sentence. Nothing reaches TTS until a sentence boundary lands,
            # so this sits squarely on the path to first audio and was the
            # bulk of the previously unaccounted time.
            if not sentence_seen and router.sentences_emitted:
                sentence_seen = True
                timing.mark('first_sentence_ms',
                            (time.monotonic() - first_token) * 1000.0)

        await _release(gate.finish(), on_text, router, not hold_speech)
        final_message = await stream.get_final_message()

    # A turn that called a tool without saying anything first produces no text
    # delta, so time to first token would otherwise never be recorded.
    if first_token is None:
        timing.mark('claude_ttft_ms', (time.monotonic() - claude_start) * 1000.0)

    timing.mark('claude_total_ms', (time.monotonic() - claude_start) * 1000.0)

    usage = final_message.usage
    timing.note_cache(getattr(usage, 'cache_read_input_tokens', None) or 0,
                      getattr(usage, 'cache_creation_input_tokens', None) or 0)
    # A search never reaches the executor, so tool_call_log cannot show it;
    # the journal is where a slow turn gets explained.
    searches = getattr(getattr(usage, 'server_tool_use', None),
                       'web_search_requests', 0) or 0
    if searches:
        print(f"  web search: {searches} request(s), "
              f"{usage.input_tokens} input tokens", flush=True)
    # The server stops its own search loop with pause_turn when it runs long.
    # Nothing resumes it yet: max_uses keeps it rare, and this line is how we
    # find out whether it is rare enough.
    if getattr(final_message, 'stop_reason', None) == "pause_turn":
        print("  web search paused the turn; the reply may be cut short", flush=True)

    # Tags are stripped and discarded rather than saved. The prompt teaches the
    # remember tool now, so a bracket tag reaching here is a leak, not an
    # instruction. Saving it as well would double write the fact the tool
    # already stored, which is the exact duplication the tool exists to prevent.
    accumulated, _, _ = extract_memories(accumulated)
    accumulated = strip_leading_bracket_cue(accumulated, leaks_seen)

    tool_uses = _validated_call([b for b in final_message.content if b.type == "tool_use"], safety.gate)
    if tool_uses and not hold:
        await router.finalize()
        await tts_task
        raise RuntimeError("Unexpected tool after tool dispatch closed")
    called_tools = {b.name for b in tool_uses}
    # What this turn's own remember calls wrote, so the memory pass after it
    # does not queue the same fact again in pieces.
    remembered = []

    if tool_uses:
        action_start = time.monotonic()
        mutating = _has_mutation(tool_uses)
        only_control_draft = all(_tool_permission(block) is Permission.CONTROL for block in tool_uses)
        # Permit only fixed, neutral lead-ins while a read may lead to another
        # tool round. A draft containing any outcome stays provisional.
        neutral = {"let me check.": "Let me check.", "let me see.": "Let me see."}
        safe_lead = neutral.get(accumulated.strip().casefold()) if not mutating else None
        if hold_speech and not safety.cancelled.is_set():
            if safe_lead and not only_control_draft:
                await router.feed(safe_lead)
        await router.finalize()

        # Run the tools and drain the bridge sentence at the same time, so the
        # text Nova already produced alongside the call plays while the work
        # happens rather than after it.
        # The tool is timed on its own, then the bridge is drained. Both still
        # overlap, because tts_task is already a scheduled task and the tool
        # runs on an executor thread, but the measurement now covers only the
        # tool.
        #
        # Previously this awaited asyncio.gather(tool, tts_task) inside the
        # stopwatch, so tool_ms reported whichever finished last. A weather call
        # that took 580ms logged 6006ms, because what it was really measuring
        # was the bridge sentence playing through the speaker.
        tool_future = _track(safety, _dispatch_tools(tool_uses, model, tier, safety))
        tool_start  = time.monotonic()
        bridge      = await _bridge_if_slow(tool_future, None if heard.cut or mutating else bridge_key)
        results     = await tool_future
        read_outputs = _read_outputs(results)
        remembered = [r["block"].input.get("content", "") for r in results
                      if r["block"].name == "remember" and not r["is_error"]]
        timing.note_tool((time.monotonic() - tool_start) * 1000.0)
        await tts_task

        # dismiss is a state change, not work. The tool executes nothing; the
        # transition happens here. Read before filtering so a turn that both
        # answers something and says goodbye still runs its real tools.
        dismissed = any(r["block"].name == "dismiss" and not r["is_error"] for r in results)
        ignored   = any(r["block"].name == "ignore" and not r["is_error"] for r in results)

        # This replaces the hardcoded `any(r["type"] == "weather")` whitelist.
        # Whether a second call happens is now a property of the tool, declared
        # once at registration, so adding a read shaped tool needs no edit here.
        # A proposed change is asked in code, word for word. On Sep 14 2026 the
        # staged event was dated the 21st while Nova said "September 14", and his
        # yes created the one he never heard. With the question spoken here,
        # nothing between what runs and what he hears can reword it, and a
        # confirmation no longer costs a second Claude call.
        staged = pending_action.words_for_turn()
        needs_second_call = _needs_second_call(results) and staged is None

        authoritative = (safety.guarded or staged is not None
                         or any(r["is_error"] and _tool_permission(r["block"]) is not Permission.READ
                                for r in results))
        if safety.cancelled.is_set():
            final_text = ""
        elif authoritative:
            _emit(on_text, "reset", "")
            final_text = (_answer_from_reads(safety.gate, results, read_outputs)
                          or _code_reply(results, staged))
            if safety.expects_action and not safety.used and not staged:
                # Only reads ran, so the change that was asked for did not happen.
                final_text = f"{final_text} {NO_ACTION}".strip()
            await _deliver_tool_reply(final_text, channel, device, on_text, safety, heard, leaks_seen)
        elif needs_second_call:
            if mutating and accumulated and not heard.cut:
                # Legacy lead-ins remain available only after a successful
                # noncovered operation, including a follow-up question.
                lead_queue = asyncio.Queue()
                lead_router = StreamRouter(lead_queue, record=written)
                lead_player = _track(safety, _consumer_for(channel, device)(
                    lead_queue, spoken_parts, leaks_seen, heard))
                await lead_router.feed(accumulated)
                await lead_router.finalize()
                await lead_player
            # Whatever Nova said alongside the call is not part of the answer
            # the tool result produces. A reader who was shown it has to be told
            # to drop it. A listener cannot be: see lead_in below.
            lead_in = " ".join(spoken_parts).strip()
            _emit(on_text, "reset", "")
            # Real tool_result blocks, not a synthetic user turn describing the
            # data in prose. The model gets the result attached to the call it
            # made, which is what lets it answer about the result rather than
            # about a message that happens to contain it.
            followup_messages = recent + [
                {"role": "assistant", "content": final_message.content},
                {"role": "user", "content": _tool_result_blocks(results)},
            ]

            sentence_queue2 = asyncio.Queue()
            router2         = StreamRouter(sentence_queue2, record=written)
            spoken_parts2   = []
            # Cut off already: the rest is collected, never played. A second
            # player would start a second watcher reading the mic while the
            # carrier still holds his interruption, and answer what he stopped.
            consumer2       = _collect_text if heard.cut else _consumer_for(channel, device)
            tts_task2       = _track(safety,
                consumer2(sentence_queue2, spoken_parts2, leaks_seen, heard)
            )

            # A loop, not a single call. The follow up is free to request
            # another tool rather than answer, and it intermittently does: it
            # re-called get_weather instead of reading the result back, which
            # produced no text at all and returned an empty turn. Treating the
            # follow up as guaranteed to speak was the bug.
            #
            # MAX_TOOL_ROUNDS bounds it, and the last round drops `tools` so the
            # model has nothing left to call and must answer. That is a hard
            # floor on the failure rather than a hope that it converges.
            # A turn that only stored something has nothing left to look up.
            # Offered tools, the follow up still ended in silence in 1 of 6
            # measured turns; without them Nova answered in 6 of 6.
            only_stored  = called_tools <= {"remember"}
            final_text   = ""
            second_start = time.monotonic()
            second_first = None
            for round_index in range(MAX_TOOL_ROUNDS):
                last_round = round_index == MAX_TOOL_ROUNDS - 1
                schemas = [] if last_round or only_stored else registry.api_schemas()
                schemas = safety.tool_schemas(schemas, registry)
                if safety.used:
                    schemas = [schema for schema in schemas if schema["name"] not in registry
                               or registry.get(schema["name"]).permission is Permission.READ]
                kwargs = {"tools": schemas} if schemas else {}

                round_text = ""
                hold_round = bool(kwargs.get("tools"))
                gate2 = ClaimGate(active=claims_checked and not safety.used)
                async with _claude().messages.stream(
                    model=model,
                    max_tokens=1000,
                    system=system_param,
                    messages=followup_messages,
                    **kwargs,
                ) as stream2:
                    async for event in stream2:
                        if safety.cancelled.is_set():
                            return TurnResult(text="")
                        _emit(on_text, "stage", _stage_for(event))
                        gap = _block_gap(event, round_text)
                        if gap:
                            round_text += gap
                            await _release(gate2.push(gap), on_text, router2, not hold_round)
                        if event.type != "content_block_delta":
                            continue
                        if event.delta.type != "text_delta":
                            continue
                        if second_first is None:
                            second_first = time.monotonic()
                            timing.note_second_ttft(
                                (second_first - second_start) * 1000.0)
                        round_text += event.delta.text
                        await _release(gate2.push(event.delta.text), on_text, router2, not hold_round)

                    await _release(gate2.finish(), on_text, router2, not hold_round)
                    followup_message = await stream2.get_final_message()

                more_tools = [b for b in followup_message.content if b.type == "tool_use"]
                # A tool-free final round cannot authorize an unexpected tool block.
                if not hold_round and more_tools:
                    await router2.finalize()
                    await tts_task2
                    raise RuntimeError("Unexpected tool after tool dispatch closed")
                if not more_tools and not safety.cancelled.is_set():
                    if claims_checked and not safety.used and claims_action(round_text):
                        # Only reads ran, so "Stopped it" is false. The gate kept
                        # the claim off the speaker; the screen is told to drop it.
                        round_text = NOTHING_CHANGED
                        _emit(on_text, "reset", "")
                        _emit(on_text, "delta", round_text)
                        await router2.feed(round_text)
                    elif hold_round:
                        await router2.feed(round_text)
                    final_text = f"{final_text} {round_text}".strip()
                if not more_tools or safety.cancelled.is_set():
                    break
                called_tools |= {b.name for b in more_tools}
                more_results = await _dispatch_tools(more_tools, model, tier, safety)
                read_outputs += _read_outputs(more_results)
                remembered += [r["block"].input.get("content", "") for r in more_results
                               if r["block"].name == "remember" and not r["is_error"]]
                if _has_mutation(more_tools):
                    _emit(on_text, "reset", "")
                    outcome = (_answer_from_reads(safety.gate, more_results, read_outputs)
                               or _code_reply(more_results, pending_action.words_for_turn()))
                    await router2.finalize()
                    await tts_task2
                    await _deliver_tool_reply(outcome, channel, device, on_text, safety, heard, leaks_seen)
                    final_text = outcome
                    break
                followup_messages = followup_messages + [
                    {"role": "assistant", "content": followup_message.content},
                    {"role": "user", "content": _tool_result_blocks(more_results)},
                ]

            if not tts_task2.done():
                await router2.finalize()
                await tts_task2
            final_text, _, _ = extract_memories(final_text)
            final_text = strip_leading_bracket_cue(final_text, leaks_seen)
            late_question = pending_action.words_for_turn()
            if late_question is not None and late_question not in final_text:
                await _say(late_question, channel, device)
                _emit(on_text, "delta", f" {late_question}" if final_text else late_question)
                final_text = f"{final_text} {late_question}".strip()

            # History has to be what he heard. The lead in was dropped as a
            # "let me check", but alongside remember it is often the whole
            # reply: on Sep 28 2026 she asked "How's the toe feeling now?" there,
            # the follow up said nothing, and the turn saved nothing, so her
            # next turn never saw her own question. Replayed, 3 of 5 runs saved
            # something other than what was spoken. A spoken lead in is kept; on
            # the app, where it was cleared, it comes back only when the follow
            # up is empty, so the reply is never blank.
            if _plays_in_the_room(channel, device) and not safety.guarded:
                final_text = f"{lead_in} {final_text}".strip()
            elif not final_text and lead_in:
                _emit(on_text, "delta", lead_in)
                final_text = lead_in
        else:
            # Timer, reminder, cancel, dismiss: the text Nova said alongside
            # the call is the answer. A second round trip here would spend a
            # second of latency rephrasing "Timer set."
            final_text = accumulated if mutating else " ".join(spoken_parts).strip()
            if dismissed and not ignored and not safety.cancelled.is_set():
                final_text = accumulated
                await _deliver_tool_reply(final_text, channel, device, None, safety, heard, leaks_seen)
            elif mutating and final_text:
                await _say(final_text, channel, device)
            if staged is not None:
                await _say(staged, channel, device)
                _emit(on_text, "delta", f" {staged}" if final_text else staged)
                final_text = f"{final_text} {staged}".strip()

            # A control tool is a state transition, not work, so there is
            # nothing to confirm and nothing to say.
            #
            # This is the exception the fallback below needs, and leaving it
            # out was a real defect. NOT_ADDRESSED_TO_YOU tells Nova to say
            # nothing at all when speech was not aimed at her, so behaving
            # correctly produces an empty spoken_parts, which then hit the
            # fallback and spoke "Done." into a room she had just decided not
            # to join. Observed Sep 6 2026: a false wake at 0.50 transcribed as
            # "over here", the model called ignore, voice_main logged "Not
            # addressed to Nova, staying quiet", and the word had already been
            # said. The better she behaved, the more certain she was to speak.
            only_control = all(
                registry.get(r["block"].name).permission is Permission.CONTROL
                for r in results
            )

            # The model does not always say anything alongside a fire and
            # forget call. When it does not, this turn used to be completely
            # silent: the fallback was assigned to the returned string but
            # never spoken, so the database recorded a confirmation that was
            # never heard. Timers, reminders and cancellations all landed this
            # way, which read as the tool having failed when it had worked.
            if not final_text and not only_control:
                final_text = "Done."
                await _say(final_text, channel, device)
                _emit(on_text, "delta", final_text)

        if bridge is not None:
            try:
                await bridge
            except Exception as exc:
                print(f"Bridge line failed: {exc}", flush=True)
        timing.note_action((time.monotonic() - action_start) * 1000.0)
    else:
        dismissed = False
        ignored   = False
        claim_replaced = False
        if safety.expects_action and not safety.cancelled.is_set():
            _emit(on_text, "reset", "")
            accumulated = NO_ACTION
            _emit(on_text, "delta", accumulated)
        elif claims_checked and not safety.cancelled.is_set() and claims_action(accumulated):
            # No tool ran at all, so a reply that opens with "Stopped" or "Added"
            # is false. The gate kept it off the speaker; the screen drops it.
            _emit(on_text, "reset", "")
            accumulated = NOTHING_CHANGED
            _emit(on_text, "delta", accumulated)
            claim_replaced = True
        if (hold_speech or claim_replaced) and not safety.cancelled.is_set():
            await router.feed(accumulated)
        await router.finalize()
        if hold_speech and router.sentences_emitted and first_token is not None:
            timing.mark("first_sentence_ms", (time.monotonic() - first_token) * 1000.0)
        await tts_task
        final_text = accumulated

    # Fixed in code, not asked for again: see screen_text. What is saved and
    # returned is what the app shows, and the done event replaces the streamed
    # deltas with it, so the screen ends on the tidied reply.
    final_text = "" if safety.cancelled.is_set() else screen_text.for_display(final_text, channel)
    # Every turn answers. Only an ignore (speech not meant for her), a dismiss
    # or a cancelled turn may end in silence; a model reply that came back
    # empty otherwise left voice turns with nothing spoken and no history row.
    if not final_text and not ignored and not dismissed and not safety.cancelled.is_set():
        final_text = EMPTY_REPLY
        await _say(final_text, channel, device)
        _emit(on_text, "delta", final_text)
    if not ignored and not dismissed and not heard.cut:
        final_text, asked = await _ask_queued_question(final_text, channel, device, on_text, safety)
        if asked:
            # His answer must reach the intent step, as after any question about a change.
            safety.possible_change = True
    if held is not None and not safety.cancelled.is_set():
        held.flush(final_text)

    # An empty response is a turn Nova deliberately stayed silent through, and
    # writing it down puts a blank assistant message into the history that the
    # next twenty turns read back as context. save_message is skipped rather
    # than storing "", because get_recent_messages does not filter and the API
    # rejects an empty content block.
    if _asks_an_unstaged_change(final_text, pending_action.words_for_turn()):
        print(f"Asked to change the calendar with nothing staged: {final_text[:120]!r}",
              flush=True)

    if _claims_a_save_without_calling(final_text, called_tools):
        print(f"Claimed to remember without calling remember: {final_text[:120]!r}",
              flush=True)

    if ignored and not final_text:
        delete_message(user_message_id)
    reply_id = None
    _remember_exchange(safety.exchange_key, user_text, "" if ignored else final_text,
                       safety.possible_change, tier)
    if final_text:
        # What he heard, not what was written, once he cut her off.
        reply_id = save_message("assistant", heard.text() if heard.cut else final_text,
                                device=device, channel=channel)
    _note_what_was_left(heard, written, leaks_seen,
                        _plays_in_the_room(channel, device), ignored,
                        message_id=reply_id)
    # After the reply, on its own thread. Only for him: a guest's words are not
    # facts about Lethanial, and speech not meant for Nova is not his to keep.
    if tier == "hokage" and not ignored and not safety.cancelled.is_set():
        memory_pass.notice_later(user_text, datetime.now(), remembered)
    link = None
    if "recommend" in called_tools and final_text:
        import recommend
        link = (recommend.pending() or {}).get("link")
    return TurnResult(text=final_text, dismissed=dismissed, ignored=ignored, link=link)


def ask_nova(user_text: str, device: str = "pi",
             channel: str = "voice", tier: str = None, on_text=None,
             speculation=None, named=False,
             conversation_start=None, followup=False, *, actor=None, cancelled=None, delivery=None,
             app_conversation=None, proposal_receipt=None, allow_writes=True,
             location=None) -> TurnResult:
    # None means "look it up", so a demotion set in one turn is in force on the
    # next without the caller having to thread it through.
    loop = _thread_loop()
    try:
        return loop.run_until_complete(
            ask_nova_async(user_text, device=device, channel=channel,
                           tier=tier or effective_tier(), on_text=on_text,
                           speculation=speculation, named=named, followup=followup,
                           conversation_start=conversation_start, actor=actor, cancelled=cancelled,
                           delivery=delivery, app_conversation=app_conversation,
                           proposal_receipt=proposal_receipt, allow_writes=allow_writes,
                           location=location))
    finally:
        _cancel_leftovers(loop)
