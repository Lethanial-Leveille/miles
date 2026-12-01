# Brain: prompt, model, streaming, local intent

> **Precedence rule.** This document describes the repo. The repo is the
> authority. If anything here conflicts with source, **the source wins**, and
> whoever finds the conflict fixes this file in the same session.
>
> Model A/B measured Aug 10 2026. Cache margin measured Aug 11 2026. Local
> intent measured Aug 12 and Aug 13 2026. The streaming section was re
> verified against source Sep 13 2026 and corrected.
>
> Verify current settings in source using the [repository map](REPO_MAP.md). Dated values here describe the evidence available at the time.

Up: [Repository map](REPO_MAP.md) · [Engineering sessions](SESSION_START.md) ·
[BACKEND_TODO.md](BACKEND_TODO.md) · [AUDIO_PIPELINE.md](AUDIO_PIPELINE.md) ·
[LATENCY.md](LATENCY.md) · [VOICE_OUTPUT.md](VOICE_OUTPUT.md) ·
[BRAIN.md](BRAIN.md) · [INFRASTRUCTURE.md](INFRASTRUCTURE.md) ·
[INCIDENTS.md](INCIDENTS.md)

---

What happens between a transcript and the first spoken word: which model, what
is in the prompt, how the response is streamed into sentences, and which turns
never reach Claude at all.

## Model

Haiku won a measured A/B against Sonnet over twenty turns: 614ms faster on
median time to first token, 31 percent lower, p=0.0007 on a permutation test.
Pin the A/B off before measuring anything cache related, since prompt caches
are model scoped and alternation makes every turn a miss.

## Prompt and caching

**`HISTORY_ASSISTANT_WORDS`** trims past assistant turns before they are sent
as context. History anchors response length far more strongly than any
instruction does, which is why the response length rewrite was done this way
rather than by asking for shorter answers.

**Cache margin.** Haiku 4.5 requires a 4096 token cacheable prefix. Dropping
below it disables caching *silently*, with no error and no warning.
`cache_read_tokens` is logged per turn for exactly this reason: a **contiguous**
run of zeroes means the prefix fell under the minimum. Scattered zeroes are just
the 5 minute TTL expiring and are normal.

Measured with `count_tokens` against `claude-haiku-4-5`, Aug 11 2026:

| Prefix state | Tokens | Margin |
|---|---|---|
| Before the tool migration | 4757 | +661 |
| After, 6 tools registered | 5942 | +1846 |

An earlier version of this file claimed 4165 tokens and 69 tokens of margin.
That was stale by roughly 600 tokens and it was load bearing: a whole phase of
the tool migration was gated on it. Re measure rather than trusting the table.

The component costs, for projecting a deletion before making it: seed block 2293,
old action tag instructions 750, memory instructions 233, system prompt header
466, clock block 100.

Phase 2's deletion and the tool schemas that replace it **must land in the same
commit**. Deleting first leaves the prefix near the floor with no headroom.

## Streaming

> **Correction, Sep 13 2026.** **Most of this section is now obsolete and is
> kept because its central correction is still worth reading.** Native tool
> use removed action tag parsing from `stream_router.py` entirely. There is no
> lookahead buffer, no `ACTION_PREFIX`, no `LOOKAHEAD_CHARS`, and no
> `router.action_tags`; neither constant exists anywhere in the codebase any
> more. Tool calls arrive as their own content blocks and never appear in the
> text stream, so text is only ever text and a sentence flushes as soon as it
> is complete. The second call is no longer gated on a weather whitelist
> either: `brain.py` now asks the registry whether any called tool declares
> `returns_to_model`. Read `src/stream_router.py` and `src/brain.py` for what
> actually runs. What remains true below is the first claim, that no stop
> sequences are passed to the API, and the reason it is recorded at all.

**No stop sequences are passed to the API.** Generation runs to completion. The
previous version of this document claimed `stop_sequences=["[ACTION:"]` was sent
on every call; that was never true in code and the claim caused a full session
of work to be planned against a wrong premise. This section is now written from
`stream_router.py` and `brain.py`.

1. `brain.py` iterates `stream.text_stream` and feeds every delta to `StreamRouter`.
2. `StreamRouter` buffers `LOOKAHEAD_CHARS` (50) before emitting anything, which
   guards against a stray `[` in prose being read as a tag. Seeing `ACTION_PREFIX`
   ends that wait early, because it is unambiguous.
3. Complete `[ACTION:...]` tags are stripped from the buffer into
`router.action_tags`.
   A tag missing its closing bracket is left in place, because deltas do not
   respect tag boundaries and committing early truncated tags mid word.
4. Everything before a pending tag is flushed as sentences to the TTS queue.
5. `_tts_consumer` speaks each sentence, running `speak()` in an executor because
   it blocks on `speak_lock` and on aplay.

**An action turn makes two Claude calls, not one.** After the first stream ends,
if any action returned data the model needs to speak about, `brain.py` builds a
followup message array containing the bridge text as an assistant turn and the
tool data as a synthetic user turn, then makes a second streaming call. Today
that second call is gated by a hardcoded check:

```python
needs_data = any(r["type"] == "weather" for r in results)
```

which is a whitelist of exactly one action type. Timers, reminders, and
cancellations skip the second call entirely and the bridge sentence is the final
response.

## Nova knows the transcript is not his words

`WHAT_REACHES_YOU` in prompts.py, added Aug 13 2026 after a real incident.

"Where do you think that I live right now?" reached her as the fragment
`"live right now."` at 3.3 dB SNR. She correctly stayed quiet. Asked on the next
turn what he had just said, she did **not** report the fragment: she
reconstructed an intent for it, landed on wording from the `lower_access` tool
description, and told him he had asked to drop his own clearance so he could see
how she behaves with someone who is not him.

**Nothing had happened.** `lower_access` was never called, `effective_tier()` was
still `hokage`, and no row in `people` had changed. The tier system worked
exactly as designed. What failed was that she narrated a guess as a fact about a
security adjacent tool, which is the worst possible subject for a confabulation.

Root cause was an omission: the prompt never told her the user turn is speech
recognition output. She had no concept of a mistranscription, so a fragment was
something he had said and the only question was why. The block sits directly
after `GENERAL_KNOWLEDGE`, which is what pushes her to answer confidently from
what she has, and is present at **every tier**. `tests/test_prompts.py` pins
both the content and the adjacency.

The general rule, which `_manifest_block`'s docstring already stated one level
down: **a model handed a partial view will fill the gap rather than admit to
it.** That was solved for memory retrieval and left unsolved for the transcript.

## Channels

Requests carry a `channel` of `voice` or `text`, defaulting to `voice`. It is
distinct from `device`, which is provenance and is stored as `source_device`.
The two were one parameter until their meanings diverged: the app may want
spoken output and the Pi may one day want text.

Channel selects the response formatting fragment of the system prompt. Whether
the room speaker plays anything is a second question, answered by
`_plays_in_the_room(channel, device)`: the reply has to be written to be spoken
**and** the turn has to have come from the Pi. Everything that makes noise asks
it. `_consumer_for` hands a silent turn `_collect_text` instead of
`_tts_consumer`, every line code speaks on its own (a staged question, the
"Done." fallback) goes through `_say`, and the phrase bank bridge on a slow tool
call is gated the same way. Pronunciation normalization runs inside `speak()`
and inside `tts.stream_audio`, so it reaches audio on either path and never the
text the app displays. Tool calls and memory writes are identical on both.

> **Correction (Sep 23 2026).** This section said channel selected the prompt
> fragment *and* whether anything is played, and that was true of the code. It
> was also the bug. `ChatRequest.channel` defaults to `voice` and the app sends
> no channel, so every message typed in the app was formatted for speech and
> then played through the room speaker, which is the symptom the Sep 14
> correction below describes and did not fully remove. The deeper problem was
> that the app had no way to ask for spoken *formatting* without also asking for
> spoken *output on the Pi*, which is exactly what the app needs to synthesize a
> reply itself through `/speak`. `ask_nova_async`'s own docstring had promised
> the separation since Sep 14 ("the app can want spoken output") while the code
> still conflated the two. Playback now follows `device`, and only `"pi"` is in
> the room.

> **Correction (Sep 14 2026).** This section said channel selected the prompt
> fragment and gated normalization, and commit `b943ea0` said "the text path
> never calls speak()". By Sep 14 that was false: `ask_nova_async` started the
> TTS consumer and the direct `speak()` calls on every turn whatever the
> channel, so a message typed in the app was spoken through the room speaker by
> `miles-server`, and `/chat` returned only after playback, which the app showed
> as Nova still thinking. `tests/test_text_channel.py` pins it now, with a voice
> control so the check cannot pass by seeing no speech at all.

### Numbers on a text turn

`NUMBER_FORMAT_TEXT` asks for numerals and was losing to two other things.
Measured Sep 14 2026 on his real Oura sleep result and his real history, four
samples per condition, counting replies containing any digit:

| Condition | Numerals | Number words |
|---|---|---|
| Text prompt as written, with history | 0/4 | 4/4 |
| Numerals in the tool speech and results examples | 2/4 | 4/4 |
| Those examples, and no history at all | 4/4 | 3/4 |
| Those examples, history, and `TEXT_TURN_NOTE` | 4/4 | 1/4 |
| Shipped: both, with history | 4/4 | 0/4 |

Two findings, and they are the same finding twice. **The examples mattered more
than the rule**: `TOOL_SPEECH` said "ninety five degrees" and
`TALKING_ABOUT_RESULTS` said "Your readiness is eighty one", and those were
copied while the rule three blocks earlier was not. `_for_text` derives the text
copies from the voice ones so only the sentences that assume speech change, and
it raises at import if a swap stops matching, because the cost of a silent miss
is the spoken example staying in the text prompt.

**And the transcript beat the system prompt again**, the same way it did for
response length. Her stored replies are mostly spoken ones with every number
written out, and with history in place the numerals rule lost 4 times out of 4.
`TEXT_TURN_NOTE` wins because of where it sits, not because of its wording: the
final user turn, after the cache breakpoint, next to the clock. Its examples are
abstract (`12.75`, `15%`) rather than sleep shaped, because anything in a prompt
shaped like his real data gets treated as his real data.

The voice prompt is byte for byte unchanged by this, so voice keeps its cached
prefix and keeps spelling numbers out.

**Known and not fixed:** history is shared between channels, so text answers in
numerals now sit in what a voice turn reads. Measured after seeding one numerals
answer: 1 of 4 voice replies picked up a digit ("score of 62"). Watch it; the
fix, if it is ever needed, is the mirror of the note.

### Streaming a reply to the app

`ask_nova_async` takes an optional `on_text(kind, text)`. It is called with each
piece of the reply as Claude writes it, which is the same stream that feeds
speech, so an app can show words arriving rather than a thinking indicator.
`POST /chat/stream` is that path; the voice loop passes nothing and is
unaffected.

`kind` is `delta` for text, and `reset` to say that what was streamed so far is
being dropped. `reset` exists because on a tool turn the bridge sentence said
alongside the call is not part of the answer the tool result produces and is not
what gets saved, so a reader shown it has to be told. Lines code speaks itself,
a staged question or the `Done.` fallback, are streamed as deltas too, so what
is read matches what is said.


### Tidied in code (Nov 21 2026)

The prompt rules for numerals and dashes did not hold: typed replies still came
back with "ninety six" and em dashes, because the history she reads is mostly
spoken replies. screen_text.for_display now runs on every finished reply
before it is saved and returned. Every channel: an em or en dash between words
becomes a comma, between two numbers "to"; hyphens inside words are left.
Text channel only: a spelled out number of 10 or more, a decimal or a
percentage becomes digits. One to nine stay words, and a run that reads as two
numbers ("eleven fifty eight") is left as written. The streamed deltas are not
tidied; the done event carries the tidied reply and replaces them on screen.

## Local intent

`set_timer`, `time_of_day`, `cancel_reminder`, `dismiss` and `weather` are
answered without Claude. Measured Aug 12 2026:
classify 142ms warm, and 0.0ms when the lexical gate declines, because the gate
runs before the embedding. That replaces claude_ttft 1260ms plus tts_ttfb 349ms,
so perceived on those turns goes from about 4404ms to roughly 3000ms.

**Both signals must agree, combined with AND, not fused.** Memory retrieval
fuses keyword and semantic by reciprocal rank because it ranks candidates. This
is a gate. "Set a ten minute timer" and "cancel the ten minute timer" are near
neighbours in embedding space and opposite in meaning, so any threshold loose
enough for phrasing variety is loose enough to confuse them. The lexical gate
carries the exact distinctions, the embedding carries the fuzzy ones.

Every gate needs a **positive** requirement, not only guards. Written first with
only negative checks, the dismiss gate passed anything short that was not a
question, so "stop the timer" and "set a timer for ninety minutes" both landed
on dismiss once their own intents declined. Caught by tests, not by ear.

A duration with no rendered confirmation declines rather than improvising, so
"ninety minutes" goes to Claude. A fall through costs latency and nothing else.

`local_intent.warm()` must be called at boot. Loading the model and encoding the
examples are separate lazy costs: warming only the model leaves 10.8s to land on
the first real command.

`_run_local` writes both sides to history with `save_message`. Skipping that
would leave "set a timer for ten minutes" then "make it fifteen instead" reaching
Claude as a follow up whose subject it never saw.

**"Go on" is the second exception** (Oct 30 2026). `go_on` matches here and is
never executed here: finishing a reply has to go through the reply consumer so
he can cut in on it, which a fixed sentence handed to `_run_local` cannot do.
`run_turn` calls `_run_go_on` instead. The gate passes only when the **whole**
transcript is "go on", "continue", "keep going" or a "please" variant, and only
while a remainder is held (`resume.held()`, which does not consume it).
Declining sends it to Claude, who has the conversation. The reasoning is in
[engineering decision log](ENGINEERING_HISTORY.md#go-on-is-a-local-intent-oct-30-2026-done).

**Weather is the exception to every rule in this section.** Added Aug 13 2026.

It is the only local intent whose answer is composed rather than chosen, so it
is the only one that cannot use the phrase bank: temperature times condition is
not a space that can be enumerated. `_weather_sentence` builds the sentence and
`execute` returns a **null key**, which is the signal to `_run_local` to speak
it live through ElevenLabs.

**It does not work offline, and it never will.** Nothing about local intent
makes weather local; OpenWeatherMap is still a network call. What is skipped is
the language model, which for weather is *two* Claude calls, since it is the
only tool with `returns_to_model`. Measured: claude_ttft 1324ms plus
second_ttft 720ms removed, `fetch_weather` 628ms and TTS 382ms kept. First
audio goes from 5072ms to roughly 2800ms, and that first audio is the answer
rather than "let me check".

The felt improvement is **~2.3s, not the 3.6s** that "time to the answer"
suggests. The bridge sentence is already speaking while the tool and the second
call run, so most of that tail was never silence. Quote the first audio number.

**Only network errors reach `netcheck`.** Written first with a bare
`except Exception`, a wrong function name raised `AttributeError` and Nova
announced "it's the model I can't reach", which is precisely the false
statement netcheck exists to prevent. Anything that is not a
`requests.RequestException` is a bug and belongs at `run_turn`'s boundary.

The gate must decline anything about the **Pi's** temperature, which
`get_system_state` answers. Both spellings, because whisper transcribes "Pi" as
"pie" and that is the transcript the gate actually sees.

**Local intent covers roughly 10 to 12 percent of turns, not a majority.**
Measured over 322 real utterances in `conversation_history`: weather 20% (65,
and it can never be local because it needs the network), timer 4% (13), reminder
3% (11), time of day 2% (8), dismiss 2% (8), system 1% (6), cancel 1% (4).
Re-run that count before adding an intent, rather than guessing which is common.

`cancel_reminder` fires **only when exactly one reminder is outstanding**. Zero
or several both go to Claude: cancelling the wrong one is worse than spending
four seconds cancelling the right one.

`time_of_day` is enumerated to the minute, 720 clips. It was 144, rounded to
the nearest five, until Sep 30 2026, when she said "two twenty five" at 2:27: a
system with an exact clock stating a wrong time plainly. An unrendered minute
falls back to live TTS.
The clock is read in `execute`, not in `classify`, so a slow turn cannot report
a time that has already passed.

### The ignore tool

**The `ignore` tool.** Overheard speech used to get "I'm not part of that
conversation. Let me know if you need anything.", which is itself joining the
conversation and costs him a wait to hear. `TurnResult.ignored` is distinct from
`dismissed`: dismissed ends a conversation he ended, ignored ends one he was
never having with her, and the difference is whether she says anything at all.
In the follow up loop it breaks the conversation rather than reopening the
window, so an exchange nearby cannot hold her attention turn after turn.

**The note on a voice turn says what was heard, not what he did (Oct 1 2026).**
It used to say "[He said your name to start this.]" as fact. A false wake
during his phone call carried it, and she answered three stretches of the call
with "I only caught fragments", which the prompt's own example had taught her.
Now a wake turn says the wake word was heard and to answer any question in it,
a follow up says it was heard after her reply, and both end on calling ignore
when it is people talking; the prompt adds that misheard speech is short and a
long run of conversation is not a mishearing. Measured with
`scripts/replay_ignore.py` on 30 of his turns, three runs each: silent on room
talk 44 of 63 (16 before), answered 22 of 24 meant for her (24 before; the
misses were "Actually, never mind oranges", a garbled reply to her). A firmer
note reached 56 of 63 and ignored "Is Trump a good president?", the Sep 26 case
the note was first written for, every time. **Run the replay before changing
any of this wording.**

## Tools and the permission gate

**The model proposes, the executor decides.** A tool call is a request. Between
the request and the function, `_run_tools` in `brain.py` asks `permits()` in
`tools.py` whether the tier this turn was built for may run it. A refusal goes
back to the model as an `is_error` result, so Nova says no out loud rather than
going silent. The check lives in code rather than the prompt because a prompt
instruction is a suggestion to a probabilistic system and a conditional is a
guarantee.

Three rules the gate keeps, each pinned by a test:

- **One tier per turn.** The gate uses the tier `ask_nova_async` built the
  prompt with. It used to read `effective_tier()` itself, a second source of
  truth that would have disagreed the first time voice verification passed a
  guest's tier through: prompt gated as a guest, tools gated as hokage.
- **`min_tier` only raises.** Calendar, health and job search data are READ in
  kind and private in content, so those tools carry one. If it could lower the floor,
  one keyword would open an external write to a guest.
- **CONTROL is never gated.** A demoted speaker still has to be able to end the
  conversation.

`tier_tool.py` used to check for hokage inside its own body. That check is gone:
the gate does it for every tool, including the ones nobody remembers to guard.

### Changes to what exists wait for the next turn; additions happen at once

Over voice there is no button. Moving, renaming and deleting are staged in
`pending_action.py` and asked as a question. Only `confirm_pending_action`,
called on the **very next** Claude turn and inside `CONFIRM_WINDOW_S`, performs
the change.

**Adding does not ask, since Sep 14 2026.** An event, or a whole planned week, is
added immediately, and code reads back exactly what was added: "Added Career Fair
today from 1 PM to 6 PM." `undo_last_addition` removes the most recent addition as
a whole for thirty minutes. He found a question before every addition too much,
and an addition is the one change undo fully reverses; a move or a delete is not.

> **Correction (Sep 16 2026).** Moves, renames and deletes no longer ask either,
> and the tool is now `undo_last_change`. The claim that a move or delete cannot
> be fully reversed was true of the undo as it was built, not of the changes:
> a move is reversed by patching back the old title and times, and a deleted
> MILES event is re-inserted from a saved copy of its title, times, notes,
> location, colour and reminders, with only Google's id changing. Everything
> changed on one turn undoes together, newest first. Two changes still ask:
> deleting one occurrence of a repeating event, which would come back outside
> its series, and `rename_calendar_events`, whose spelled read back is the point.
> The paragraph above and the confirmation rules below now apply only to those.
> See [engineering decision log](ENGINEERING_HISTORY.md#moves-and-deletes-happen-at-once-with-undo-sep-16-2026-done).

- Confirming on the same turn as the proposal is refused, so the model cannot
  ask and answer itself. A human turn has to happen in between.
- `confirm_pending_action` takes only yes or no. It runs exactly what was read
  back, so the model cannot confirm something other than what he heard.
- Anything unrelated said in between drops the proposal. A correction ("make it
  eleven") is a new proposal and is read back again.
- **The question is spoken by code, word for word.** When a turn stages a
  proposal, `brain.py` skips the model's reply and speaks
  `pending_action.staged_question()`, also when the proposal follows a lookup.
  Until Sep 14 2026 the model read the question out, and once it said a
  different date from the one staged; his yes created the date he never heard.
  It also saves a Claude call on every confirmation.
- Several proposals on the **same** turn join one batch, asked as one question
  and confirmed or cancelled together. Until Sep 13 2026 each replaced the last,
  and his yes to the first of seven lessons created the seventh. In a batch, one
  failure is reported beside what worked rather than hiding it.
- Whether "yeah, do it" means yes is judgment and stays with the model. The code
  guarantees order and freshness, not interpretation.

State is per process, so a proposal made by voice is confirmed by voice.

**Known gap, fails safe:** a reply that local intent classifies as a dismissal,
like "yeah, that's it", never reaches Claude. The proposal expires and nothing
is written.

### Nova asks, she does not read back

A proposal returns one question built in code, like "Move LeetCode session
tomorrow from 10 AM to 4 PM?", and the model is told to ask exactly that. Left to
the model, the first real move was announced before the call and then read back in
full, both versions with their dates, which heard aloud sounded like two answers
glued together. The prompt also tells her to say nothing before calling a
proposal tool, because anything said then is spoken before the result exists.

It also forbids asking before the call. On Sep 13 2026 Nova asked "Want me to add
one at ten a.m.?", heard yes, then called the tool and asked the tool's question,
so he had to agree twice. The tool's question is the confirmation; there is no
second one.

### Live data is fetched every time

The prompt tells Nova to call the tool again whenever he asks about sleep,
readiness, activity, heart rate, the calendar, the weather or her own state, and
never to repeat a figure from earlier in the conversation. Without that rule she
answered "how did I sleep" from history that still held the wrong figure, and the
fixed tool was never called.

### The rest of the world comes from web search (Sep 27 2026)

On Sep 27 2026, "What was the score of the UF game today?" was answered "I don't
have access to live sports scores." Anthropic's web search tool now covers
anything current: scores, news, prices, hours, releases. `web_search.py` offers
it and does nothing else, because the search runs on Anthropic's side inside the
same streaming call. So it has no function, no tier (a guest gets it too, since
what it reaches is public) and no `tool_call_log` row; the journal prints
`web search: N request(s)` instead.

- **The basic `web_search_20250305` variant**, because it is the one Haiku 4.5
  supports. The dynamic filtering variants need a larger model.
- **The registry holds it apart** (`register_server_tool`). It is in
  `api_schemas()`, after the sorted local tools so the cached prefix stays
  fixed, and in the prompt's tool list, which says the list is complete. It is
  not in `names()`, so the executor and the tier gate never see it.
- **Nothing extra keeps results off the speaker.** The stream loop speaks only
  `text_delta`; search results and citations arrive as other block and delta
  types.
- **A search splits the reply into text blocks**, and the deltas carry no space
  across them. The first probe returned `"…game score.The Florida Gators beat…"`,
  which the sentence splitter holds as one sentence. `_block_gap` feeds a space
  when a new text block starts.
- **`pause_turn` is logged, not resumed.** `max_uses` of 2 keeps it rare; the log
  line is how to find out whether it is rare enough.

Measured once, bare, with no Nova prompt: first text 0.84s, the search 1.04s to
2.73s, done at 3.16s, 10.8k input tokens. The lead in Haiku wrote before
searching ("I'll search for the most recent Florida Gators football game
score.") is longer than the prompt's short phrase rule asks for; watch whether
the real prompt holds it down.

### Calendar times are resolved in code

The model passes phrases, and `calendar_tools.parse_when` resolves them against
the Pi's clock with dateparser. Day names prefer the future, a bare day means the
whole day, and a new event with no time of day is refused rather than invented.
Freebusy merges overlapping blocks across calendars and computes the free gaps,
because that is arithmetic. Public holiday calendars are left out of freebusy:
Google cannot report busy time for them, and a holiday is not busy time. The
failures behind these rules are in
[INCIDENTS.md](INCIDENTS.md#calendar-and-sleep-tools-answered-confidently-and-wrong-sep-13-2026).

**A bare number is a clock time.** dateparser reads "wednesday at 4" as April 15
of next year, so `_as_clock_time` writes "at 4" and a phrase that is only a
number out as `4:00` before parsing. Which half of the day is then a judgment,
made in code and read back:

- Moving an event: the reading nearest its current time. A 4 PM lesson moved to
  "3:30" is 3:30 PM; a 9 AM class moved to "8" is 8 AM.
- Finding an event: either reading matches, so "monday at 4" finds the 4 PM one.
- A new event: 1 to 6 is afternoon, 7 to 12 is morning.
- Anything that says am, pm, noon, morning or evening is never second guessed,
  and a relative time like "in 30 minutes" is not a bare time at all.

**A named day is the one in the event's own week.** "Move it to wednesday",
for a Thursday event, is the Wednesday before it, not the one after; the
nearest occurrence wins, and the next one if the nearest has passed. An explicit
date beats the weekday. dateparser cannot read "next tuesday" in any form, so
that is refused and Nova has to give a date.

**A listing names what is already over.** Upcoming still starts at now, but
his own events from earlier in the requested range, up to a day back, are
listed first under "Already over", so a missed session can be moved. The
listing names a capped number of his events and says when there are more.
When several events match a change, the result tells Nova to change each one
if he asked for each, rather than asking which.

**A change reaches across the week.** When nothing with that title is on the
day he named, `update_calendar_event` uses the one match in the week either
side, and the read back names the day it is really on. Several matches ask
which. A delete never does this, because reaching a day he did not name to
destroy something is a different risk from proposing a move. What happened is in
[INCIDENTS.md](INCIDENTS.md#moving-two-lessons-took-eight-turns-sep-15-2026).

### Edit and delete find the event in code

`update_calendar_event` and `delete_calendar_event` go through the same next turn
confirmation as create. Each asks one short question built in code, naming only
what changes.

**They take a title and a day, not an event id.** Only what Nova says reaches the
conversation history, so the ids in a listing are gone by the turn where he says
"delete it". A tool that took an id would be asking the model to invent one.
Code searches the MILES calendar for exactly one match. None, and Nova hears what
is on that day instead; two, and she hears both with their times and asks which.

**Only the MILES calendar can be changed.** His other calendars include shared
ones where a delete reaches other people or fails outright. Edit and delete never
create the MILES calendar either: with none, there is nothing of Nova's to change.

A moved time is read relative to the event's own day, so "4pm" stays on that day,
unless the phrase names today or tomorrow; a new day alone keeps the event's
time; moving keeps its length. A repeating event changes only the one occurrence,
and the read back says so. Edits use `patch`, so fields the tool never touches
are left as they were.

### Renaming a name everywhere, and spelling what cannot be heard

`rename_calendar_events` replaces a word in the title of every MILES event that
has it, across a range, with one question. On Sep 14 2026 correcting Charlie to
Charley on three lessons took five read backs and three yeses through the one
event tool, one lesson at a time.

A rename whose new word sounds like the old one says which letters changed: "Rename
Charlie to Charley, E Y instead of I E, on 3 events". Read back without that, the
two sounded identical, so he could not hear what he was confirming. Spelling the
whole name out was tried first and he found it too much; a change of more than
four letters is still spelled whole. Whether they sound
alike is decided by Soundex, which gives similar sounding names the same four
character code; a rename that can be heard, like "session" to "grind", is not
spelled, because spelling everything would bury the one case that needs it.

`brain.py` logs a turn where Nova asks to add, move, rename or delete something
herself with nothing staged, which is how "Rename Charley lesson on Wednesday to
Charley lesson?" reached him with nothing behind it.

### Oura values carry their units

Every Oura field names what it is, like `sleep_score_out_of_100`, and durations
arrive as words. A bare number is a number the model assigns a unit to, which is
how a contributor score became an hour and forty minutes of sleep. Heart rate is
summarized in code rather than handed over as raw samples.

### Prowl deadlines are named by whose they are

`prowl_tools.py` reads Prowl, the job tracker, through a surface Prowl built for
MILES (`docs/miles-integration.md` in the job tracker repo). Prowl computes
every count, filter, sort and day difference, and the Pi recomputes none of
them. What the Pi changes is names, for the same reason as Oura's units.

A deadline arrives with `deadline_source`: `posting` is the employer's closing
date, `self` is a date he set so a row would not sink out of view, and null is
unknown. On Sep 25 2026 his tracker held 90 `self` dates, 24 unknown and no
posting dates at all, and 77 of the `self` dates had passed. Read as deadlines,
that is "you missed 77 deadlines" to someone who missed none. So the three raw
fields are replaced before the model sees them by one pair named for the
source: `applications_close`, `your_own_target_date` or `date_of_unknown_origin`,
each with its own days until count. A source Prowl adds later is treated as
unknown, which never claims whose it is. Only the summary's `overdue` list,
which Prowl filters to posting dates, may be spoken as missed.

Meaningful nulls become words: `"never applied"`, fit score `"unknown"`, fit
check `"never run"`. `counts_by_status` is renamed
`counts_by_status_including_closed`, because it sits beside `active_count` and
adding it up is the natural wrong answer to "how many".

Lists are cut at Prowl's own order (15 applications, 10 discoveries) and flagged
`more_not_shown`, never counted; the applied list alone was 60 KB whole. The
cost is that a row past the cut cannot be opened or accepted by voice. See
[BACKEND_TODO.md](BACKEND_TODO.md#prowl-name-filter-and-limit).

Accepting a discovered job is the only write. It is staged through
`pending_action`, asked by name, and refused if anything else is already staged
that turn, because `propose` merges one turn's proposals under a single yes and
two accepts would become a bulk accept.

### Routines are edited by voice, asked first (Nov 14 2026)

`edit_routine` in `hevy_edit.py` swaps, adds or removes an exercise, or
changes one's sets, reps, rep range, weight, seconds or rest. Asked for after
Nov 3 2026, when Nova said "Let me update Lower Strength" with no tool behind
it and then admitted she could not.

- **Asked, then done (until Nov 30 2026; now a card, below).** It stages the change through `pending_action` and
  returns a question built in code ("In Lower Strength, swap Handstand Push Up
  Negative for Pike Pushup, 2 sets: 3 reps, 4 reps, resting 1 minute 30
  seconds?"). Only a yes on the next turn runs it.
- **Read fresh on the yes (now on the tap, below).** The routine is fetched again and the same change
  applied to that copy, so an edit he made in the app meanwhile survives and
  several changes confirmed together build on each other. Backed up to
  `data/hevy_backups/edit_*` before every write; only the named exercise
  changes and the rest goes back as read.
- **Names are matched in code** against Hevy's 454 templates, plurals and
  spacing forgiven ("pike push ups" is Pike Pushup). Several matches are asked
  about, never picked.
- **Targets follow the kind of lift.** A swap keeps sets and reps but drops the
  old lift's weight. A swap between a rep lift and a timed hold needs the new
  target said, and so does an added exercise (three sets unless he says).
- Every Done tells him to refresh routines in the Hevy app, since its stale
  copy can write the old routine back when he saves a workout (Oct 2 2026).
  Logged workouts are never edited.

**Since Nov 30 2026 (piece C, migration 056) the spoken yes is gone.**
`edit_routine` makes a `hevy_routine_edit` card in Nova with the full before
and after and replies "I've put the change in Nova for you to approve."
Several edits in one turn join one card. `hevy_cards.py` applies it after his
tap: read fresh, refused on any change since the proposal, backed up (mode
600, 90 days), written with only the card's change, read back, and put back
from the backup on a mismatch. The miles-hevy timer no longer raises weights
by itself; the progression coach (`hevy_coach.py`) only makes cards. Nothing
writes to Hevy except an approved card.

The prompt now also forbids saying a change is being made unless a tool call
in that turn makes it.

### Lists and tasks (Nov 13 2026)

`lists_tasks.py` holds seven tools: `list_add`, `list_check` and `list_show`
for chunin and above, and `task_add`, `task_complete`, `archive_task` and
`tasks_today` for hokage only. Only `list_show` and `tasks_today` return to the
model. The rest are fire and forget, and anything that did not happen (nothing
matched, several did, already on the list) is a `ToolNotice`, which she says
and which is logged apart from errors.

**A list name finds the list that exists, never renames one.** `find_list`
tries the name as said, then the plural forms both ways: "groceries" finds
grocery and "errands" finds errand, and "supply" finds supplies and "errand"
finds errands. A form that matches no list is dropped, so with no match the
list is created exactly as said. Reads never create a list.

**Items and tasks are stored as written** (Nov 14 2026): `written_form`
capitalizes the first letter, so "add salt and chicken" shows Salt and
Chicken in the app. A first word with a capital already in it ("iPhone
charger", "AA batteries") is left alone. Several items said without "and"
("salt chicken eggs") are split by the model, told so in `list_add`; a
compound like "garlic salt" stays one item. That is judgment, not code.

A task's day starts at 4am (`DAY_STARTS_AT_HOUR`), so vitamins taken at 1am
count for the day before. The app's routes are in
[INFRASTRUCTURE.md](INFRASTRUCTURE.md#fastapi-endpoints).

## Nova speaks, she does not recite

Rewritten Sep 13 2026, after he described her as reading rather than speaking.
Two things in the prompt produced that, and neither was the voice.

**Nothing told her what to do with a tool result, so she read it.** Asked how he
slept, she gave every field in order and one line of meaning at the end.
`TALKING_ABOUT_RESULTS` tells her to lead with what the result means for him,
back it with one or two numbers, and connect it to his day. It sits in the
middle block, so it reaches every tier, because every tier can call a READ tool.

**The persona asked for performed composure.** "Articulate, poised... clean, well
structured sentences", "warm but never overly familiar", and humor about her own
capability. It now asks for the professional who genuinely cares about the
person in front of her: clear rather than formal, honest and kind, dry humor on
his side, the feeling answered before anything practical.

Tested before landing, on his real Oura results with the real tool result in the
conversation. Readiness and sleep answers moved from readouts to meaning first
in every sample; the calendar answer did not change, correctly, since a schedule
is information he wants read. The test also showed the costs, and each has a
guard in the prompt:

- **Interpretation can outrun the data.** One answer said he "stayed asleep the
  whole time" from 89 percent efficiency. Hence "only say what the numbers
  actually show."
- **Stock sympathy.** "That lands" came up twice in three answers. Hence "say it
  your own way each time."

Rejected on evidence first: rewriting only sentence mechanics, meaning shorter
full stops joined with commas. Over three samples it changed neither length
nor pauses.

### The calendar is read like a person, not a printout

`get_upcoming_events` starts from now, never earlier, because a bare date for
today resolves to midnight. All day events are a day, not a duration: "Monday
September 14: David's birthday". His own calendars and the ones he follows are
separated by Google's `accessRole`, owner against reader, and followed
events come with an instruction to mention them only when he asks what is going
on. He keeps club calendars as options, not as a schedule. The evidence is in
[INCIDENTS.md](INCIDENTS.md#nova-read-the-calendar-like-a-printout-sep-13-2026).

## Memory: Nova actually remembers now

**Until Sep 13 2026 the `remember` tool had never been called.** Every one of his
memories came from the seed file. Two causes, neither a wiring fault:

- **He had never asked.** In 240 turns after the tool shipped, no turn asked her
  to remember anything.
- **She almost never stored anything on her own.** The description set the bar
  at facts that "will still matter next week" and called a duplicate "worse than
  not storing it", so she played safe and stored nothing. When he did ask, she
  sometimes asked a clarifying question instead of storing. Once she said "I've
  got that down" and called nothing.

The rules now: an explicit request is stored that turn, in his words, with any
question asked after rather than instead. Things mentioned in passing that would
change what she says later are stored as inferred, for his review. She never
says she noted something unless she called the tool, and `brain.py` logs every
turn where the text claims a save without the call. Replacing a memory with
identical words is refused in code.

Measured with the real prompt, memories and tools, three samples each:

| Said | Before | After |
|---|---|---|
| "Remember that Charlie's lessons are always on Zoom." | 1/3 | 3/3, as asked |
| "I just started logging my workouts in Hevy." | 0/3 | 2/3 |
| "My friend Jalen is going to be my lifting partner now." | not tested | 3/3, inferred |
| "I'm gonna add my lifting sessions to my calendar soon." | 0/3 | 0/3, an intention rather than a fact |
| Claimed a save without calling | seen | 0 of 15 |

Still imperfect: one Hevy reply marked a passing mention as "asked", which skips
review. Inferred memories wait in a queue he can now reach by voice through
`list_pending_memories` and `review_pending_memory`; the review tool accepts
only ids that are actually waiting, so a misheard "discard that" cannot delete
an established memory.

> **In real use, Sep 13 to Sep 16 2026:** `remember` was called once, when he
> stated a fact outright, and nothing was ever stored as inferred. The table
> above is from probe runs, not from his conversations; noticing on her own has
> not happened yet. See BACKEND_TODO.md.

### A separate pass notices what he mentions

**Why Nova never noticed anything.** His real messages from Sep 13 to Sep 15 were
replayed through the prompt as it stood, against a copy of the database rolled
back so nothing was already known: twelve messages carrying something worth
keeping, eight plain questions as controls, two samples each. Every message
that also asked for something got the task done and nothing stored, including
"Charley is spelled with an EY" and "Charley is a girl". Remembering was a side
job, and it lost to the main one every time.

| Measured Sep 16 2026 | Facts stored (of 24) | Controls stored (of 16) |
|---|---|---|
| The prompt as it was | 4, two of them the explicit Sept 25 request | 0 |
| A prompt line: remember alongside the task | 7 | 0 |
| A separate pass, Haiku, first wording | 16 | 3, all facts re-stored from earlier turns |
| The same, told to store only from the latest message | 16 | 1 |
| The same on Sonnet 5 | 12 | 2, both empty calls |

`memory_pass.notice_later` runs after the reply on its own thread, with only the
`remember` tool. What it stores is always pending, so a wrong guess costs him a
discard in the app; the replay produced a few ("Isaiah is a tutor"). It never
supersedes, because a supersede in this schema activates the replacement at
once, skipping review. At most three facts per message, empty calls dropped, and
the pending queue is part of what it is told is already known. Only hokage turns
that were addressed to Nova are passed. Cost is about $0.002 a turn on Haiku
with the system prompt cached.

### A turn that stores something still answers

`remember` returns to the model, since Sep 16 2026, and its result ends with an
instruction to answer what he said without mentioning the save. When it is the
only tool called, the follow up is made without tools, because there is nothing
left to look up and offering them left some turns silent. The measurements are
in [INCIDENTS.md](INCIDENTS.md#his-news-was-answered-done-sep-15-2026). The cost
is one follow up call on the turns that store something, measured at roughly
0.7 to 0.9 seconds uncached; that call carries no tools, so it misses the cache
the way the final tool round already does.

### A plan for one day expires that day (measured Sep 30 2026)

He said "Appreciate it. I will be going to that event" after she read him a
NSBE event on his calendar, and she stored a permanent memory. Replayed ten
times through `build_request` against a copy of the database without it:

| | Before | After |
|---|---|---|
| Set `temporary` and `until` | 0 of 8 | 9 of 9 |
| Certainty `asked`, though he asked nothing | 6 of 8 | 6 of 9 |

The description's only shelf life example was a season ("training for a meet
in March"), so nothing read a plan for tonight as temporary. Naming a plan for
one day fixed it; the model picks the day after as `until`, which keeps it
through the next day. The same change also said a stated plan is not a request
to remember, and that line did nothing. Certainty is a description the model
misses, so the remaining fix belongs in code: `asked` only when his message
actually asks. Deferred in [BACKEND_TODO.md](BACKEND_TODO.md#asked-only-when-he-asks).

### Every memory can be found again (Sep 28 2026)

Two gaps, found while asking why she said "horror's not your thing" the day he
named a horror film one of his three favourites of the year.

**No memory stored after Sep 13 had an embedding.** `embeddings.backfill` had
only ever been run by hand, so search by meaning could not find 24 memories,
every one he had told her since. `search_memories` now backfills before it
searches, active and pending, so every writer is covered, including ones not
yet written.

**Learned memories past the newest twenty were reachable nowhere.** They are
tier one, recall searched tier two on the belief that tier one is all in the
prompt, and only the newest twenty learned ones are. Recall now searches
everything and excludes what the prompt already holds (`brain._resident_ids`).
There were eighteen that day, so none had been lost yet.

### Duplicates are not merged automatically, measured Sep 28 2026

He asked for closely related memories to be grouped. Similarity cannot decide
it: real duplicates scored 0.79 to 0.94 and plainly different facts 0.76 to
0.83. A contradiction scores low, not high: "Not a horror fan." against the
film ranked top three was 0.31.

Haiku as the judge, shown the three nearest stored facts and asked same,
updates or new, over real pairs from the database:

| Truth | Right | Wrong |
|---|---|---|
| Different facts, the 56 closest active pairs | 18 new | 10 same, 28 updates |
| Duplicates, 4 | 2 same | 2 updates |
| Real supersedes, 33 | 13 updates | 20 same |

Two in three different facts would have been dropped or overwritten: "Mother's
older brother has three sons" was judged an update of "Mother's eldest sister
has two children". A few of the 56 were duplicates nobody had found, which
does not rescue it. **Do not wire a model judge into `remember` without beating
this table.**

What was built instead: `scripts/memory.py similar` lists the pairs from 0.75 up
for him to merge by hand with `fix` and `forget`, and the memory pass alone skips
a fact at 0.9 or more from one stored or waiting, where only a rewording has
been seen. A fact he asks her to remember is never checked this way.

### Conflicts are found in code

`find_schedule_conflicts` sweeps every selected calendar except holidays, drops
all day events, and groups overlapping timed events. Back to back is not a
conflict, because he tutors online and a lesson can start the minute another
ends. A chain of overlaps is one group, because choosing among three is one
decision. Nova then suggests what to keep, classes and his own commitments over
events on calendars he follows. On its first run against his real week it found
four, including his Thursday test prep session against two club events.

### Sessions are placed in code

`plan_sessions` exists because Nova placed seven tutoring lessons in her head on
Sep 13 2026 and broke nearly every rule she was given: 2 PM after "after three",
a lesson inside the class he had just described, two lessons overlapping each
other, and a confirmation for each one separately. Now she only turns what he
said into sessions and limits; `plan_sessions_on` places them.

The rules it enforces, each with a test:

- **A student's earliest start and latest end** come from what he says, per
  session. 3 PM and 8 PM are only defaults.
- **Weekends and holidays prefer mornings**, falling back to the afternoon. The
  after school rule exists only because of school, so a session marked
  `weekends_too` (his own routine, not a student's hours) keeps its window every
  day, and fills days in order rather than spreading out: spread, seven nights
  over an eight day range skipped a Sunday.
- **A window may cross midnight**, like 11:30 PM to 12:30 AM, and the range
  bounds the start, so the last night's session may end after it. Until Sep 28
  2026 such a window closed before it opened: seven bedtime prayer sessions
  became two at 9:45 AM, after a first plan with no times at all had put them at
  3 PM because Nova said 12:15 AM aloud but never passed it.
- **A range's named days include today**: "Monday" at 12:49 AM on a Monday is
  today, and the end is read from the start's day, so "monday" to "sunday" said
  on a Sunday is still the week ahead.
- **Nothing lands on his own calendars.** Club events are avoided whenever any
  day has room and overlapped only when none does, and every forced overlap is
  named in the spoken question before he answers. A club event Nova knows he
  should attend goes in `blocked`, which is never overlapped. Until Sep 14 2026
  club events were ignored outright, and a plan landed lessons across a mini
  career fair, three info sessions and a workshop.
- **One session per name per day**, so one student is never back to back, while
  different students can run back to back, because the lessons are online.
- **Each further session goes on the workable day farthest from that name's other
  days**, so two lessons are early and late in the week.
- **Anything that does not fit is reported**, never squeezed in, and it is said
  before the question, along with one short note per session that had to
  overlap club events, because the whole question is spoken by code.
- **Spoken limits that are on no calendar go in `blocked`**: a career fair, a class
  not yet on the calendar. A day named in a block includes today, and an end
  given as only a time stays on the same day.

The whole plan is one question, grouped by name so it can be followed by ear, and
one yes creates every event. A time shared by every session of a name is said
once, after the days, and three or more back to back days are said as a run
("every day at 11:30 PM, today through Sunday"). Until Sep 28 2026 a week of
nightly prayer was read as seven days each "at 11:30 PM". Only back to back days
collapse, so a skipped day is still heard.

A dry run on his real calendar before first use caught two bugs the rule tests
had not: fixed position spreading bunched lessons into consecutive days when the
range's last day had no usable time, and "monday 1pm" said on a Monday resolved
to the Monday after. Both are fixed and tested.

## Failure boundaries

**A failed turn no longer kills the process.** It used to. Nothing caught the
API exception, it escaped the `except KeyboardInterrupt` that is the loop's only
handler, and systemd restarted under `Restart=always`. The room saw a chime and
then silence, forever, with no way to tell anything was wrong.

The boundary is `run_turn` in `voice_main.py`, deliberately **not** in
`brain.py`. `ask_nova` has two callers with opposite needs: the server must
surface a failure as a 503 so the app can retry, and the voice loop must stay
alive. Catching inside brain would force one answer on both, and choosing the
loop's answer would hand the server a fabricated response to store as a real
assistant turn. The `TurnResult` docstring already makes this argument for
`dismissed`.

`netcheck.diagnose()` picks which phrase to speak, because
`anthropic.APIConnectionError` covers four different situations and "I've lost
wifi" is a false statement when the truth is that the API is down. Checks run
narrowest first: default route, then a raw IP probe to 1.1.1.1:443, then DNS.
The probe is by address on purpose, since that is what separates "nothing
routes out" from "DNS is dead". 60ms on a healthy machine, faster when the link
is down. Keyed on the **default route**, not link state, because Docker leaves
bridge interfaces permanently UP on this Pi.

What this does and does not do: **Nova can now say she is offline. She cannot
yet do anything offline.** Making timers and reminders work without the network
is local intent classification, which is not built. See `docs/BACKEND_TODO.md`.

## Related

- Time to first token in the turn budget: [LATENCY.md](LATENCY.md)
- What the transcript looked like before it reached here, and why a fragment is common: [AUDIO_PIPELINE.md](AUDIO_PIPELINE.md#whisper)
- The tool use migration and its cache margin gate: [engineering decision log](ENGINEERING_HISTORY.md#native-tool-use-migration-aug-11-2026-in-progress)


## Location on an app turn (Nov 28 2026)

The app may send `location` (latitude, longitude) with a chat message. `src/turn_location.py` holds it in a context variable for that one turn. It is never written to the conversation history, the request receipts (the request fingerprint leaves it out, so a retry from another spot is still the same request), the tool log or the prompt. Weather reads it rounded to two decimals, about a kilometre, and only when he names no place. The `distance_from_here` tool is the only reader of the precise fix, returns a straight line distance in miles with the place name and no coordinates, and says it does not know where he is when the turn carried none. The voice device sends none, so voice weather still uses the default city.

## The claim scan (Nov 28 2026)

On a turn where no mutating tool ran, `voice_action_safety.claims_action` replaces a reply with "Nothing was changed." when its first sentence says a change was made: it opens with a claim word, or a claim word, a bare "done" or "all set" appears anywhere in the sentence ("Got it, stopped Reading"). A question is not a claim. A short lead in sentence (Got it, Sure, Okay, Alright, Done) is skipped and the next sentence is judged. A negation or "already" clears a claim only directly next to the claim word ("Nothing was stopped", "Reading isn't done"). A sentence with a past time word (yesterday, earlier, last night, before, previously) is history, not a claim, unless a claim word opens the reply. The acceptance harness uses the same rules on purpose and must change with this file. The reply is held until the sentence to judge is complete (or 240 characters, or the end of the reply) before any of it shows.
