"""The intent step for pausing and resuming (migration 054, piece A1 of
docs/work/pause-schedules-coach-contract.md).

task_intent.validate hands pause_set and pause_resume here after its common
checks (one change at a time, the permission floor). Like track_intent, code
reads every value from his words and the database: the model only names the
kind of request. Each verdict binds one tool (pause_tools) to the plan, and
the tool writes only the plan.

  "pause X for N days" or "for N weeks"   from today, back after N days or 7N
  "pause X until <date>"                  paused through that date, back the next day
  "pause X"                               asks "Until when?" and writes nothing
  "pause workouts ..." / "resume workouts"  the workouts group
  "resume X"                              ends the pause today

The answers to the questions Nova asks (a check in, "Until when?") are read
here from the question, never from the model's reading of the answer.
"""

import re
import sqlite3
import time
from datetime import timedelta

import database
import pauses
import task_matching
import track_intent

ACTION_TOOL = {"pause_set": "pause_item", "pause_resume": "resume_item"}
ACTIONS = tuple(ACTION_TOOL)

DESCRIPTIONS = (
    "pause_set (pause a task, a track or his workouts for a number of days or weeks or until a date, "
    "or the answer to 'Until when?'), pause_resume (resume something that is paused)")

WHEN_QUESTION = "Until when?"
# After "not yet" to a check in, the pause the next answer is about. Process
# memory like the other pending questions; it lapses after ten minutes.
# The pause a "Until when?" after a check in waits on, per conversation
# (pending_action.conversation_key), so one conversation's answer never
# extends the pause another was asked about (review, Nov 30 2026).
_WHEN = {}                         # conversation key -> (pause id, monotonic time)
WHEN_WINDOW_S = 600


def _when_key():
    import pending_action
    return pending_action.conversation_key()

_NUM = track_intent.NUM
_TAIL = re.compile(
    rf"\s+(?:for\s+(?P<n>{_NUM}|an?)\s+(?P<unit>days?|weeks?)"
    r"|(?P<keyword>until|till|til|through)\s+(?P<date>.+))$", re.I)
_PAUSE = re.compile(r"^pause\s+(?P<rest>.+)$", re.I)
_RESUME = re.compile(r"^(?:resume|unpause)\s+(?P<rest>.+)$", re.I)
_NOT_TASKS = re.compile(r"^(?:pause|resume)\s+(?:the\s+|my\s+)?(?:music|song|songs|timer|timers|podcast|video|"
                        r"playback|audio|recording|playing|radio|sound|alarm)\b", re.I)
_NOT_YET = re.compile(r"^(?:not yet|not quite|no|nope|not right now|not today|later|still not)\b", re.I)


def _verdict():
    import task_intent
    return task_intent


def _refuse(text):
    return _verdict().Verdict("refuse", f"Nothing was changed. {text}")


def _act(action, plan):
    ti = _verdict()
    call = {"op": plan["op"]}
    return ti.Verdict("act", gate=ti.IntentGate(ACTION_TOOL[action], action,
                                                lambda args: args.get("op") == plan["op"],
                                                plan=plan, call=call, clean_call=call))


def precedence(utterance):
    """pause_set or pause_resume when his words are plainly a pause or resume
    of something other than playback, whatever the model recorded."""
    text = track_intent._text(utterance)
    if _NOT_TASKS.match(text):
        return None
    if _PAUSE.match(text):
        return "pause_set"
    if _RESUME.match(text):
        return "pause_resume"
    if _alias_task(text) is not None:
        # A seeded phrase for Skill A ("cleared for skill work", piece C).
        return "pause_resume"
    return None


def _alias_task(text):
    import hevy_resume
    return hevy_resume.alias_task(text)


# ── Lengths and days ──

def _count(word):
    word = (word or "").casefold()
    if word in ("a", "an"):
        return 1
    return track_intent.number(word)


def _resume_day(match, today):
    """(resume day, None) or (None, the sentence to say) for a length clause.
    "for N days" is back after N days (7N for weeks); "until <date>" is paused
    through that date and back the day after."""
    if match["n"]:
        count = _count(match["n"])
        if not count or count < 1:
            return None, "How long? Say it like 'for two weeks'."
        days = count * (7 if match["unit"].casefold().startswith("week") else 1)
        if days > pauses.MAX_DAYS_AHEAD:
            return None, "That is more than a year away."
        return (today + timedelta(days=days)).isoformat(), None
    import task_intent
    kind, where = task_intent.resolve_move_day(match["date"], today)
    if kind != "day":
        return None, where if kind == "ask" else "Which day should it come back after?"
    if where < today:
        return None, "That day has passed."
    if (where - today).days > pauses.MAX_DAYS_AHEAD:
        return None, "That is more than a year away."
    return (where + timedelta(days=1)).isoformat(), None


def _mode(match):
    return "for" if match["n"] else "until"


# ── Which item ──

def _resolve(target, today):
    """(kind, id, group, title) or (None, ..., verdict)."""
    with track_intent._conn() as conn:
        kind, target_id, group, title, problem = pauses.resolve(conn, target, today.isoformat())
    if kind is None:
        text = problem if problem.startswith("Nothing") else f"Nothing was changed. {problem}"
        if problem.endswith("?"):
            return None, None, None, None, _verdict().Verdict("ask", text)
        return None, None, None, None, _verdict().Verdict("refuse", text)
    return kind, target_id, group, title, None


def _open(kind, target_id, group, today):
    with track_intent._conn() as conn:
        return pauses.find_open(conn, kind, target_id, group, today.isoformat())


# ── pause ──

def _pause(intent, utterance, today):
    text = track_intent._text(utterance)
    found = _PAUSE.match(text)
    if not found:
        return _refuse("Say it like 'pause Skill A for two weeks'.")
    rest = found["rest"]
    tail = _TAIL.search(rest)
    target = rest[:tail.start()] if tail else rest
    target = " ".join(target.split()).strip(" ,.")
    if not target:
        return _refuse("What should I pause?")
    stray = track_intent._stray_timing(intent, utterance, tail[0] if tail else "")
    if stray:
        return _refuse(f"I can't set '{stray}' on a pause. Say it like 'pause {target} for two weeks'.")
    if tail is None:
        # The question is asked of the item he named; its answer completes this command.
        return _verdict().Verdict("ask", f"Nothing was changed. {WHEN_QUESTION}")
    resume_day, problem = _resume_day(tail, today)
    if problem:
        return _verdict().Verdict("ask" if problem.endswith("?") else "refuse", f"Nothing was changed. {problem}")
    kind, target_id, group, title, problem = _resolve(target, today)
    if problem is not None:
        return problem
    existing = _open(kind, target_id, group, today)
    until = bool(tail["keyword"])
    if existing is not None and not until:
        end = pauses._end_day(existing)
        said = f"until {pauses.name_day(end, today.isoformat())}" if end else "until you resume it"
        return _refuse(f"{title} is already paused {said}. Say 'pause {title} until …' to change it.")
    plan = {"op": "change" if existing else "start", "kind": kind, "target_id": target_id, "group": group,
            "title": title, "resume_day": resume_day, "mode": _mode(tail), "day": today.isoformat()}
    return _act("pause_set", plan)


# ── resume ──

def _resume(intent, utterance, today):
    text = track_intent._text(utterance)
    found = _RESUME.match(text)
    alias = None if found else _alias_task(text)
    if alias is not None:
        # A seeded alias names Skill A's task; its resume goes to the card.
        with track_intent._conn() as conn:
            title = conn.execute("SELECT text FROM tasks WHERE id = ?", (alias,)).fetchone()
        title = title[0] if title else "that"
        row = _open("task", alias, None, today)
        if row is None:
            return _refuse(f"{title} isn't paused.")
        return _act("pause_resume", {"op": "resume", "pause_id": row["id"], "title": title,
                                     "kind": "task", "day": today.isoformat()})
    if not found:
        return _refuse("Say it like 'resume Skill A'.")
    target = " ".join(found["rest"].split()).strip(" ,.")
    kind, target_id, group, title, problem = _resolve(target, today)
    if problem is not None:
        return problem
    row = _open(kind, target_id, group, today)
    if row is None:
        verb = "aren't" if kind == "group" else "isn't"
        return _refuse(f"{title[0].upper() + title[1:]} {verb} paused.")
    return _act("pause_resume", {"op": "resume", "pause_id": row["id"], "title": title,
                                 "kind": kind, "day": today.isoformat()})


# ── Answers to her questions ──

def answer(followup, today):
    """A verdict for the answer to "Until when?" or to a check in, read from
    the question, or None when the question was not one of hers."""
    question = " ".join((followup.question or "").split())
    said = " ".join((followup.answer or "").split()).strip(" .!?,")
    now = time.monotonic()
    if question.endswith(WHEN_QUESTION) or WHEN_QUESTION in question:
        waiting = _WHEN.get(_when_key())
        pending = waiting[0] if waiting is not None and now - waiting[1] <= WHEN_WINDOW_S else None
        tail = _TAIL.search(" " + _answer_as_tail(said))
        if tail is None:
            return _verdict().Verdict("ask", f"{WHEN_QUESTION} Say it like 'two weeks' or 'until Friday'.")
        resume_day, problem = _resume_day(tail, today)
        if problem:
            return _verdict().Verdict("ask" if problem.endswith("?") else "refuse", f"Nothing was changed. {problem}")
        if pending is not None:
            _WHEN.pop(_when_key(), None)
            return _act("pause_set", {"op": "next_end", "pause_id": pending, "resume_day": resume_day,
                                      "day": today.isoformat()})
        earlier = " ".join((followup.earlier or "").split())
        if _PAUSE.match(track_intent._text(earlier)):
            import task_intent
            joined = f"{earlier} {_answer_as_tail(said)}"
            return _pause(task_intent.Intent("pause_set", timing=_answer_as_tail(said)), joined, today)
        return None
    try:
        with track_intent._conn() as conn:
            row = pauses.check_in_pause(conn, followup.question, today.isoformat())
    except sqlite3.Error:
        return None                      # no pauses table (a database before 054)
    if row is None:
        return None
    if track_intent._yes(said) or re.fullmatch(r"(?:yes|yeah|yep|sure),? (?:it is|he is|she is|they are|it's ready|ready)", said, re.I):
        with track_intent._conn() as conn:
            title = pauses.title_of(conn, row)
        return _act("pause_resume", {"op": "resume", "pause_id": row["id"], "title": title,
                                     "kind": row["target_kind"], "day": today.isoformat()})
    if _NOT_YET.match(said):
        for key, kept in list(_WHEN.items()):
            if now - kept[1] > WHEN_WINDOW_S:
                del _WHEN[key]
        _WHEN[_when_key()] = (row["id"], now)
        return _verdict().Verdict("ask", WHEN_QUESTION)
    return None


def _answer_as_tail(said):
    """"two weeks", "for two weeks", "another two weeks" and "until Friday"
    as the tail clause _TAIL reads."""
    said = re.sub(r"^(?:for\s+|another\s+|in\s+|about\s+)", "", said.strip(), flags=re.I)
    said = re.sub(r"^(?:another\s+|more\s+)", "", said, flags=re.I)
    if re.match(r"^(?:until|till|til|through)\b", said, re.I):
        return said
    if re.fullmatch(rf"(?:{_NUM}|an?)\s+(?:more\s+)?(?:days?|weeks?)", said, re.I):
        return "for " + re.sub(r"\bmore\s+", "", said, flags=re.I)
    return "until " + said


# ── Entry ──

def validate(intent, utterance, today):
    if intent.action == "pause_set":
        return _pause(intent, utterance, today)
    if intent.action == "pause_resume":
        return _resume(intent, utterance, today)
    return _refuse("I didn't catch what you wanted to change. Please say it again.")


_PAUSED_READ = re.compile(
    r"^(?:what(?:'s| is| are)|which (?:tasks|things|items) are|show me what(?:'s| is)) (?:currently |all )?"
    r"(?:paused|on pause)$|^what do i have (?:on pause|paused)$", re.I)
_WEEK_READ = re.compile(
    r"^(?:what(?:'s| is)) my week(?: look(?:s)? like)?$|^what does my week look like$|^show me my week$", re.I)


def read_for(text):
    """("pauses_read" | "week_read", {}) for the read-only phrases, else None."""
    if _PAUSED_READ.match(text):
        return "pauses_read", {}
    if _WEEK_READ.match(text):
        return "week_read", {}
    return None
