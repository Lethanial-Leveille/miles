"""The intent step for calendar placement (migration 055, piece B of
docs/work/pause-schedules-coach-contract.md).

task_intent.validate hands place_set and place_clear here after its common
checks, as it does the pause actions. Code reads every value from his words
and the database; the model only names the kind of request. Each verdict
binds one tool (placement_tools) to the plan, and the tool writes only the
plan.

  "schedule X"                          places X; asks "How long does it take?"
                                        while its duration is unknown, and asks
                                        for a window when X has none and no
                                        default (only workout and cardio have one)
  "schedule X for 45 minutes"           the duration
  "schedule X between 6 and 8 pm"       the window ("from 6 to 8" too)
  "unschedule X", "stop scheduling X"   clears it; the run after removes X's
                                        future blocks

"schedule" also opens a calendar event ("schedule a dentist visit Friday at
3"), which keeps its own confirm first flow. So "schedule X" is a placement
only when X names one of his tasks or tracks; otherwise this step leaves it.

The answers to the two questions are read here from the question, with what
was already known about the item kept in process memory for ten minutes, the
same way the pause's "Until when?" is.
"""

import re
import time

import config
import database
import placement
import task_matching
import track_intent

ACTION_TOOL = {"place_set": "schedule_item", "place_clear": "unschedule_item"}
ACTIONS = tuple(ACTION_TOOL)

DESCRIPTIONS = (
    "place_set ('schedule X': put one of his tasks or tracks on his calendar each day it is due, with how "
    "long it takes and between which times, or the answer to 'How long does it take?' or 'Between what "
    "times?'), place_clear ('unschedule X': stop putting it on his calendar)")

DURATION_QUESTION = "How long does it take?"
WINDOW_QUESTION = "Between what times?"
# Asked again after an answer code could not read. Each ends with the
# question, so his next words are read as its answer.
DURATION_QUESTION_AGAIN = f"Say it like '45 minutes'. {DURATION_QUESTION}"
WINDOW_QUESTION_AGAIN = f"Say it like 'between 6 and 8 PM'. {WINDOW_QUESTION}"
# What a question waits on: the item and what is already known, per
# conversation (pending_action.conversation_key), so an answer in one
# conversation never schedules another's item (review, Nov 30 2026). Process
# memory like the other pending questions; it lapses after ten minutes.
_PENDING = {}                      # conversation key -> (plan, monotonic time)
PENDING_WINDOW_S = 600

_NUM = track_intent.NUM
_SCHEDULE = re.compile(r"^(?:please\s+)?(?:schedule|place)\s+(?P<rest>.+)$", re.I)
_UNSCHEDULE = re.compile(
    r"^(?:please\s+)?(?:unschedule|unplace|stop scheduling|stop placing)\s+(?P<rest>.+?)"
    r"(?:\s+(?:on|from)\s+(?:my|the)\s+calendar)?$", re.I)

_CLOCK = (r"(?:\d{1,2}(?::\d{2})?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|noon|midnight)"
          r"(?:\s*(?:am|pm|a\.m\.?|p\.m\.?|in the morning|in the evening|at night))?")
_WINDOW = re.compile(
    rf"(?:\b(?:between|from)\s+)(?P<a>{_CLOCK})\s+(?:and|to|till|until|-)\s+(?P<b>{_CLOCK})\b", re.I)
_UNIT = r"(?:minutes?|mins?|hours?|hrs?)"
_DURATION = re.compile(
    rf"(?:\bfor\s+)?(?:(?:about|around|roughly)\s+)?(?P<d>(?:half an hour|an? hour and a half|"
    rf"(?:{_NUM}|an?|one)(?:\.5)?\s*(?:and a half\s+)?{_UNIT}(?:\s+and\s+(?:a half|{_NUM}\s*{_UNIT}))?))\b",
    re.I)
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def _ti():
    import task_intent
    return task_intent


def _refuse(text):
    return _ti().Verdict("refuse", f"Nothing was changed. {text}")


def _ask(text):
    return _ti().Verdict("ask", f"Nothing was changed. {text}")


def _act(action, plan):
    ti = _ti()
    call = {"op": plan["op"]}
    return ti.Verdict("act", gate=ti.IntentGate(ACTION_TOOL[action], action,
                                                lambda args: args.get("op") == plan["op"],
                                                plan=plan, call=call, clean_call=call))


# ── Reading lengths and times ──

def _count(word):
    word = (word or "").casefold().strip()
    if word in ("a", "an", "one"):
        return 1
    return track_intent.number(word)


def duration_minutes(text):
    """Minutes from "45 minutes", "an hour", "1.5 hours", "an hour and a half",
    "half an hour", "2 hours and 15 minutes", or None."""
    said = " ".join((text or "").casefold().split())
    if said == "half an hour":
        return 30
    if re.fullmatch(r"an? hour and a half", said):
        return 90
    found = re.fullmatch(rf"(?P<n>{_NUM}|an?|one)(?P<half>\.5)?\s*(?P<and_half>and a half\s+)?(?P<unit>{_UNIT})"
                         rf"(?:\s+and\s+(?:(?P<plus_half>a half)|(?P<m>{_NUM})\s*(?P<unit2>{_UNIT})))?", said)
    if not found:
        return None
    n = _count(found["n"])
    if n is None:
        return None
    hours = found["unit"].startswith("h")
    total = n * (60 if hours else 1)
    if found["half"] or found["and_half"] or found["plus_half"]:
        if not hours:
            return None
        total += 30
    if found["m"]:
        extra = _count(found["m"])
        if extra is None or found["unit2"].startswith("h"):
            return None
        total += extra
    return total


def _clock_parts(text):
    """(hour, minute, 'am' | 'pm' | None, explicit 24 hour) for one clock phrase."""
    said = " ".join(text.casefold().replace(".", "").split())
    meridiem = None
    if said.endswith(("am", "in the morning")):
        meridiem = "am"
    elif said.endswith(("pm", "in the evening", "at night")):
        meridiem = "pm"
    said = re.sub(r"\s*(?:am|pm|in the morning|in the evening|at night)$", "", said)
    if said == "noon":
        return 12, 0, "pm", True
    if said == "midnight":
        return 0, 0, "am", True
    if ":" in said:
        hour, minute = (int(p) for p in said.split(":"))
    elif said.isdigit():
        hour, minute = int(said), 0
    else:
        hour, minute = _WORDS.get(said, -1), 0
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        return None
    return hour, minute, meridiem, hour > 12 or hour == 0


def _to_24(hour, meridiem):
    if meridiem == "am":
        return 0 if hour == 12 else hour
    return hour if hour == 12 else hour + 12


def _awake(start, end):
    wake = placement._hhmm(config.PLACEMENT_WAKE)
    bed = placement._hhmm(config.PLACEMENT_BEDTIME)
    first = wake.hour * 60 + wake.minute
    last = bed.hour * 60 + bed.minute
    if last <= first:
        last += 24 * 60
    return first <= start and end <= last


def window_of(match):
    """(("HH:MM", "HH:MM"), None) or (None, the sentence to say) for a window
    clause. A time with no AM or PM takes the reading that falls while he is
    awake; when both or neither do, it asks."""
    a, b = _clock_parts(match["a"]), _clock_parts(match["b"])
    if a is None or b is None:
        return None, "Say the times like 'between 6 and 8 PM'."

    def readings(part):
        if part[3]:
            return [part[0] * 60 + part[1]]
        if part[2]:
            return [_to_24(part[0], part[2]) * 60 + part[1]]
        return [_to_24(part[0], "am") * 60 + part[1], _to_24(part[0], "pm") * 60 + part[1]]

    options = sorted({(s, e) for s in readings(a) for e in readings(b) if e > s})
    if not options:
        return None, "The window has to end after it starts."
    said_a, said_b = a[2] is not None or a[3], b[2] is not None or b[3]
    if not said_a and said_b and len(options) > 1:
        # "6 to 8 PM": the second's AM or PM carries back to the first.
        carried = [o for o in options if (o[0] >= 12 * 60) == (b[2] == "pm" or (b[3] and b[0] >= 12))]
        options = carried or options[-1:]
    if len(options) > 1:
        # Nothing said AM or PM: the reading while he is awake, when only one is.
        options = [o for o in options if _awake(*o)]
    if len(options) != 1:
        return None, f"{WINDOW_QUESTION} Say it like 'between 6 and 8 PM'."
    start, end = options[0]
    return (f"{start // 60:02d}:{start % 60:02d}", f"{end // 60:02d}:{end % 60:02d}"), None


# ── Which item ──

def resolve(conn, target, day):
    """(kind, id, title, None) for the one task or track the words name, else
    (None, None, None, question or refusal text). A track and a task with the
    same name ask which one."""
    import tracks
    words = " ".join((target or "").split())
    if not words:
        return None, None, None, "What should I schedule?"
    rows = [row for row in database.task_candidates(day) if not row.get("track_id")]
    task_found = task_matching.choose(words, rows)
    track_found = tracks.match_track(conn, words, day)
    if task_found.kind in ("ask", "many") or track_found.kind in ("ask", "many"):
        bad = task_found if task_found.kind in ("ask", "many") else track_found
        return None, None, None, bad.text
    if task_found.kind == "one" and track_found.kind == "one":
        return (None, None, None,
                f"Do you mean the task {task_found.row['text']} or the track {track_found.row['track']['name']}?")
    if task_found.kind == "one":
        return "task", task_found.row["id"], task_found.row["text"], None
    if track_found.kind == "one":
        track = track_found.row["track"]
        return "track", track["id"], track["name"], None
    return None, None, None, f"No task matches '{words}'."


def _resolved(target, today):
    with track_intent._conn() as conn:
        return resolve(conn, target, today.isoformat())


# ── Phrases ──

def _split(rest):
    """(target words, duration clause match, window clause match)."""
    window = _WINDOW.search(rest)
    duration = _DURATION.search(rest)
    cut = rest
    for found in sorted((m for m in (window, duration) if m), key=lambda m: -m.start()):
        cut = cut[:found.start()] + " " + cut[found.end():]
    target = " ".join(cut.split()).strip(" ,.")
    target = re.sub(r"\s+(?:on|in)\s+(?:my|the)\s+calendar$", "", target, flags=re.I)
    return target, duration, window


def precedence(utterance):
    """place_set or place_clear when his words plainly ask it, whatever the
    model recorded. "schedule X" counts only when X names one of his tasks or
    tracks, so a new calendar event keeps its own flow."""
    text = track_intent._text(utterance)
    if _UNSCHEDULE.match(text):
        return "place_clear"
    found = _SCHEDULE.match(text)
    if not found:
        return None
    target, _duration, _window = _split(found["rest"])
    if not target:
        return None
    try:
        from datetime import date
        kind, _id, _title, _problem = _resolved(target, date.fromisoformat(database.task_day()))
    except Exception:
        return None
    return "place_set" if kind is not None else None


def _key():
    import pending_action
    return pending_action.conversation_key()


def _stash(plan):
    now = time.monotonic()
    for key, (_plan, at) in list(_PENDING.items()):
        if now - at > PENDING_WINDOW_S:
            del _PENDING[key]
    _PENDING[_key()] = (dict(plan), now)


def _pending():
    found = _PENDING.get(_key())
    if found is None or time.monotonic() - found[1] > PENDING_WINDOW_S:
        return None
    return dict(found[0])


def forget(everything=None):
    """Drop this conversation's waiting question; forget(True) drops all (tests)."""
    if everything:
        _PENDING.clear()
    else:
        _PENDING.pop(_key(), None)


def _next_step(plan):
    """Ask what is still missing, or act. plan holds kind, id, title,
    duration (or None) and window (or None for the stored or default one)."""
    stored = placement.settings(plan["kind"], plan["id"])
    if stored is None:
        return _refuse("That isn't on your list any more.")
    duration = plan.get("duration") or stored["duration_min"]
    window = plan.get("window") or (
        (stored["window_start"], stored["window_end"]) if stored["window_start"] and stored["window_end"] else None)
    category = _category(plan["kind"], plan["id"])
    if duration is None:
        _stash(plan)
        return _ask(DURATION_QUESTION)
    if window is None and category not in placement.WORKOUT:
        _stash(dict(plan, duration=duration))
        return _ask(WINDOW_QUESTION)
    if not placement.MIN_DURATION <= duration <= placement.MAX_DURATION:
        return _refuse("A block is from five minutes to eight hours.")
    shown = window or placement.window_of({}, category)
    length = _minutes(shown[1]) - _minutes(shown[0])
    if duration > length:
        return _refuse(f"{plan['title']} takes longer than that window.")
    if (stored["placed"] and stored["duration_min"] == duration
            and (plan.get("window") is None or plan["window"] == (stored["window_start"], stored["window_end"]))):
        return _refuse(f"{plan['title']} is already on your calendar.")
    forget()
    return _act("place_set", {"op": "set", "kind": plan["kind"], "target_id": plan["id"], "title": plan["title"],
                              "duration": duration, "window": plan.get("window"), "shown_window": shown})


def _minutes(hhmm):
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def _category(kind, item_id):
    with track_intent._conn() as conn:
        table = "tasks" if kind == "task" else "tracks"
        row = conn.execute(f"SELECT * FROM {table} WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            return None
        return placement.category_of(conn, kind, dict(row))


def _schedule(intent, utterance, today):
    text = track_intent._text(utterance)
    found = _SCHEDULE.match(text)
    if not found:
        return _refuse("Say it like 'schedule Run B for 45 minutes'.")
    target, duration, window = _split(found["rest"])
    if not target:
        return _refuse("What should I schedule?")
    stray = track_intent._stray_timing(intent, utterance, *(m[0] for m in (duration, window) if m))
    if stray:
        return _refuse(f"I can't place it '{stray}'. I find the time myself; say a window like "
                       f"'schedule {target} between 6 and 8 PM'.")
    kind, item_id, title, problem = _resolved(target, today)
    if kind is None:
        return _ask(problem) if problem.endswith("?") else _refuse(problem)
    plan = {"kind": kind, "id": item_id, "title": title, "duration": None, "window": None}
    if duration:
        plan["duration"] = duration_minutes(duration["d"])
        if plan["duration"] is None:
            _stash(plan)
            return _ask(DURATION_QUESTION_AGAIN)
    if window:
        plan["window"], problem = window_of(window)
        if problem:
            if not problem.startswith(WINDOW_QUESTION):
                return _refuse(problem)
            _stash(dict(plan, window=None))
            return _ask(WINDOW_QUESTION_AGAIN)
    return _next_step(plan)


def _unschedule(intent, utterance, today):
    found = _UNSCHEDULE.match(track_intent._text(utterance))
    if not found:
        return _refuse("Say it like 'unschedule Run B'.")
    kind, item_id, title, problem = _resolved(found["rest"].strip(" ,."), today)
    if kind is None:
        return _ask(problem) if problem.endswith("?") else _refuse(problem)
    stored = placement.settings(kind, item_id)
    if stored is None or not stored["placed"]:
        return _refuse(f"{title} isn't on your calendar.")
    return _act("place_clear", {"op": "clear", "kind": kind, "target_id": item_id, "title": title})


# ── Answers to her two questions ──

def answer(followup, today):
    """A verdict for the answer to "How long does it take?" or "Between what
    times?", or None when the question was not one of these."""
    question = " ".join((followup.question or "").split())
    said = " ".join((followup.answer or "").split()).strip(" .!?,")
    asked_duration = DURATION_QUESTION in question
    asked_window = WINDOW_QUESTION in question
    if not (asked_duration or asked_window):
        return None
    plan = _pending()
    if plan is None:
        return None
    import looser
    if looser.is_vague_cancel(said):
        forget()
        return _ti().Verdict("refuse", "Okay. Nothing was changed.")
    if asked_duration:
        found = _DURATION.search(said)
        minutes = duration_minutes(found["d"]) if found else None
        if minutes is None:
            _stash(plan)
            return _ti().Verdict("ask", DURATION_QUESTION_AGAIN)
        plan["duration"] = minutes
        return _next_step(plan)
    spoken = said if re.match(r"^(?:between|from)\b", said, re.I) else f"between {said}"
    found = _WINDOW.search(spoken)
    window, problem = window_of(found) if found else (None, "unreadable")
    if problem:
        _stash(plan)
        return _ti().Verdict("ask", WINDOW_QUESTION_AGAIN)
    plan["window"] = window
    return _next_step(plan)


# ── Entry ──

def validate(intent, utterance, today):
    if intent.action == "place_set":
        return _schedule(intent, utterance, today)
    if intent.action == "place_clear":
        return _unschedule(intent, utterance, today)
    return _refuse("I didn't catch what you wanted to change. Please say it again.")
