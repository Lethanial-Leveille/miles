"""The request intent step: decide what a turn may change before anything runs.

Before this, the model acted first and word lists in code checked afterward, so
any phrasing the lists did not know ("in four days", "cancel reading") got
through. Now a turn that could change something first gets one small forced
schema call whose only output is an intent: an action, a target and the timing
words. Code then validates that intent against the database and the committed
words, and only tool calls that match it may run (see IntentGate and
TurnSafety.preflight). A turn that fails the cheap check below never sees a
mutating tool at all, so a miss changes nothing.

The approved rules are in docs/work/tasks-intent-contract.md.
"""

import inspect
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import database
import pause_intent
import placement_intent
import schedules
import steps_intent
import task_matching
import track_intent
import task_scheduling
import timing
from config import MODEL_A
from tools import permits, registry

# ── Which turns could change something ──

# Wide on purpose. A false positive costs one small model call and a "none"
# answer. A false negative costs the request, because the turn then has no
# mutating tool, so the cost of a miss is a refusal and never a wrong change.
_COULD_CHANGE = re.compile(
    r"\b(?:add|adds|adding|create|put|new|set|start|cancel|cancell?ed|stop|archive|delete|remove|clear|drop|skip|"
    r"complete|completed|finish|finished|done|mark|check|cross|tick|log|save|saved|remember|forget|note|"
    r"undo|rename|move|reschedule|schedule|book|plan|text|send|message|imessage|email|"
    r"make|change|repeat|repeats|repeating|"
    r"remind|reminder|reminders|timer|timers|alarm|task|tasks|todo|to do|list|lists|"
    r"calendar|event|events|appointment|meeting|session|sessions|routine|workout|lower|access|"
    r"approve|memory|memories|pending|i took|i got|i bought|i paid|i called|i did|i had|"
    r"i need|need to|got the|bought the|took my|stretch|vitamins?|"
    # Tracks, books and recommendations (migration 053).
    r"track|tracks|chapter|chapters|episode|season|switch|swap|link|follow|following|i read|i'm on|im on|"
    r"i am on|reading list|books|skimmed|kindle|libby|physical copy|borrowed|category|categories|weight|"
    r"recommend|recommendation|something from|instead|on deck|reorder|i finished|last page|"
    # Pause, resume and flexible schedules (migration 054).
    r"pause|paused|unpause|resume|twice|times a week|every other)\b", re.I)

_COMPOUND = re.compile(
    r"\b(?:and|then|also|plus)\s+(?:add|create|archive|complete|mark|stop|cancel|remind|set|put|check|skip)\b", re.I)


def could_change(utterance, choice_pending=False):
    """True when the turn might ask for a change. Cheap and offline. A seeded
    alias for Skill A's resume ("cleared for skill work", piece C) counts too: it is
    one small local read."""
    if choice_pending or _COULD_CHANGE.search(utterance or ""):
        return True
    import hevy_resume
    return hevy_resume.alias_task(utterance) is not None


# ── The intent ──

# no_change is the model saying the message asks for nothing to be changed:
# questions, reads and chat. There is deliberately no "other change" action.
# Calendar writes, remembered facts and every other mutating tool outside the
# four kinds below keep their own confirm first flow and are not reachable from
# this step as an action.
ACTIONS = ("task_add", "task_complete", "task_archive", "task_skip_today",
           "task_rename", "task_move", "task_undo", "task_repeat_edit",
           "list_add", "list_check", "timer", "reminder", *track_intent.ACTIONS, *pause_intent.ACTIONS,
           *placement_intent.ACTIONS, *steps_intent.ACTIONS, "no_change")

# The one registered tool each action may call.
ACTION_TOOL = {
    "task_add": "task_add", "task_complete": "task_complete", "task_archive": "archive_task",
    "task_skip_today": "task_skip_today", "list_add": "list_add", "list_check": "list_check",
    "timer": "set_timer", "reminder": "set_reminder",
    "task_rename": "task_rename", "task_move": "task_move", "task_undo": "task_undo",
    "task_repeat_edit": "task_repeat_edit",
    # Tracks, books, categories and recommendations: each action's one tool.
    **track_intent.ACTION_TOOL,
    # Pausing and resuming (migration 054).
    **pause_intent.ACTION_TOOL,
    # Calendar placement (migration 055).
    **placement_intent.ACTION_TOOL,
    # The daily steps goal (Amendment 1).
    **steps_intent.ACTION_TOOL,
}
TASK_ACTIONS = {"task_add", "task_complete", "task_archive", "task_skip_today",
                "task_rename", "task_move", "task_undo", "task_repeat_edit"}
# Actions whose outcome is spoken by code from the tool result, not by the model.
# Every covered change (task, list, timer, reminder) is in it, so no model
# sentence about a stored change is ever spoken in place of the result.
AUTHORITATIVE = (TASK_ACTIONS | {"list_add", "list_check", "timer", "reminder"} | set(track_intent.ACTIONS)
                 | set(pause_intent.ACTIONS) | set(placement_intent.ACTIONS) | set(steps_intent.ACTIONS))
# The tools the intent step governs. Any other mutating tool is outside it.
COVERED_TOOLS = frozenset(ACTION_TOOL.values())

INTENT_TOOL = {
    "name": "record_intent",
    "description": "Record the one change the user's message asks for. Nothing runs from this.",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(ACTIONS),
                       "description": "task_add, task_complete, task_archive (stop tracking, remove, delete "
                                      "or cancel a task), task_skip_today, task_rename (give a task a new "
                                      "title), task_move (move a task to another day or the backlog), "
                                      "task_undo (only 'undo', 'undo that' or 'put it back': take back the "
                                      "last change of any kind; 'cancel that' is task_archive), task_repeat_edit (change the days a repeating task repeats "
                                      "on, or stop it repeating), list_add, list_check, timer, reminder, "
                                      + track_intent.DESCRIPTIONS + ", " + pause_intent.DESCRIPTIONS + ", "
                                      + placement_intent.DESCRIPTIONS + ", " + steps_intent.DESCRIPTIONS + ", or "
                                      "no_change when the message asks for nothing to be changed: a "
                                      "question, a request to read or look something up, or chat."},
            "target": {"type": "string",
                       "description": "The task, list item or thing named, in the user's words, without "
                                      "timing words. Empty when none."},
            "timing": {"type": "string",
                       "description": "The exact words that say when or how often, copied from the "
                                      "message, like 'every day' or 'in four days'. Empty when none."},
            "more_than_one_change": {"type": "boolean",
                                     "description": "True when the message asks for more than one change."},
            "new_value": {"type": "string",
                          "description": "For task_rename the new title, for task_move the day or 'the "
                                         "backlog' it moves to, in the user's words. Empty otherwise."},
            # Looser wording (docs/work/looser-wording-contract.md). All optional.
            "refers_to": {"type": "array", "items": {"type": "string"},
                          "description": "When the message points at something without naming it ('it', "
                                         "'that', 'the second one'), the keys of the lines it means in the "
                                         "list given after the message (like 'n1' or 'c'). Never a key that "
                                         "is not in that list. Empty otherwise."},
            "items": {"type": "array",
                      "items": {"type": "object",
                                "properties": {"target": {"type": "string"}, "timing": {"type": "string"},
                                               "place": {"type": "string", "enum": ["list", "tasks", "unclear"]}},
                                "required": ["target"]},
                      "description": "When the message asks for the same action on several things ('add milk, "
                                     "eggs and bread to my grocery list'), one entry per thing, each target "
                                     "copied from his words in the order said. Empty for one thing."},
            "place": {"type": "string", "enum": ["list", "tasks", "unclear"],
                      "description": "Only when the text after the message says a list was just used and he "
                                     "said a bare 'add X' with no place: 'list' when X is the kind of thing "
                                     "that list holds (bread on a grocery list), 'tasks' when X is something "
                                     "to do (laundry, call Alex), 'unclear' otherwise."},
        },
        "required": ["action", "target", "timing", "more_than_one_change", "new_value"],
    },
}

# What code tells the intent call about the conversation: the referent table of
# looser.py as plain lines. Set by the caller for the length of one call, so the
# call's signature (which tests replace) stays as it was.
INTENT_CONTEXT: ContextVar = ContextVar("intent_context", default="")

_SYSTEM = (
    "You read one message from the user and record what change, if any, it asks his assistant to make "
    "to a task, a list, a timer, a reminder, one of his tracks, books or book categories, or a "
    "recommendation. Call record_intent. You never carry anything out. Use "
    "no_change for chat, questions, requests to look something up and any change that is not a task, "
    "list, timer, reminder, track, book, category or recommendation, except that task_undo covers undoing any last change. Pick one action only. If the message asks for two changes, set "
    "more_than_one_change. Copy the timing words exactly as said and never invent any.")


@dataclass(frozen=True)
class FollowUp:
    """An answer to a question the assistant asked about a change request: what
    was asked first, the question, and the answer. Only built when the wide check
    would not flag the answer on its own ("Stretching", "the second one")."""
    earlier: str
    question: str
    answer: str

    def joined(self):
        return f"{self.earlier} {self.question} {self.answer}"


@dataclass(frozen=True)
class Intent:
    action: str
    target: str = ""
    timing: str = ""
    more: bool = False
    new_value: str = ""
    # Looser wording: the table keys a reference points at, the things of a
    # request for several ((target, timing, place) each), and where a bare add
    # right after a list turn belongs ("list", "tasks", "unclear" or "").
    refers: tuple = ()
    items: tuple = ()
    place: str = ""


_REQUIRED = {"action": str, "target": str, "timing": str, "more_than_one_change": bool}
_PLACES = ("list", "tasks", "unclear")


def _parse_extras(data):
    """(refers, items, place) from the optional looser wording fields, or None
    when one of them is not the shape the schema gives. A place that is not one
    of the three values reads as unclear: code asks, it never guesses."""
    refers = data.get("refers_to", [])
    items = data.get("items", [])
    place = data.get("place", "")
    if not isinstance(refers, list) or any(type(key) is not str for key in refers):
        return None
    if not isinstance(items, list) or type(place) is not str:
        return None
    parsed = []
    for item in items:
        if not isinstance(item, dict) or type(item.get("target")) is not str:
            return None
        timing, where = item.get("timing", ""), item.get("place", "")
        if type(timing) is not str or type(where) is not str:
            return None
        parsed.append((item["target"].strip(), timing.strip(),
                       where if where in _PLACES else ("unclear" if where else "")))
    place = place.strip()
    return (tuple(key.strip() for key in refers), tuple(parsed),
            place if place in _PLACES else ("unclear" if place else ""))


def parse_intent(message):
    """The Intent in a forced tool call reply, or None when it is missing,
    malformed or conflicting. There must be exactly one record_intent block with
    every required field present and of the right type; a second record, even an
    identical one, is a reply that cannot be trusted."""
    records = [block for block in getattr(message, "content", None) or []
               if getattr(block, "type", None) == "tool_use" and block.name == "record_intent"]
    if len(records) != 1:
        return None
    data = records[0].input
    if not isinstance(data, dict) or data.get("action") not in ACTIONS:
        return None
    for key, kind in _REQUIRED.items():
        if key not in data or type(data[key]) is not kind:
            return None
    # new_value came with migration 052's actions. Missing reads as empty; any
    # other type is a reply that cannot be trusted.
    new_value = data.get("new_value", "")
    if type(new_value) is not str:
        return None
    extras = _parse_extras(data)
    if extras is None:
        return None
    return Intent(data["action"], data["target"].strip(), data["timing"].strip(),
                  data["more_than_one_change"], new_value.strip(), *extras)


_FOLLOWUP_SYSTEM = (
    " The message is the user's answer to a question his assistant asked about an earlier request. "
    "You are given the earlier request, the question and the answer. Resolve the answer into one complete "
    "intent: the action from the earlier request, the target from the answer or from the question (so "
    "'the second one' names the second option the question listed), and the timing. Use no_change when "
    "the answer is not about that change, such as 'never mind' or an unrelated topic. If the answer picks "
    "both options, set more_than_one_change.")


_CONTEXT_SYSTEM = (
    " After the message you may be given lines about the conversation so far, each with a key: 'p' is "
    "something waiting for his answer, 'c' is the change just made, 'n1', 'n2' and so on are things just "
    "named. When the message points at one of them without naming it ('cancel that', 'move it to Friday', "
    "'the second one'), record the action and put the key in refers_to, and leave target empty. Use only "
    "keys from those lines. When the message asks for the same action on several things, list them in "
    "items and leave more_than_one_change false. When a line says a list was just used and the message is "
    "a bare 'add X', set place.")


_TASKS_HINT = (" A task name can also be an everyday word, like reading, stretching or running. When the "
               "message is a command (stop, cancel, skip, remove, finish, mark) and what follows matches "
               "one of his tasks, it is a change to that task: record the action and copy the words he used "
               "that name the task into target. The same words as a plain topic of conversation are no_change.")


def _tasks_context(limit=40):
    """His active task titles for the intent call, so "stop reading for good" reads
    as a change to the task Reading and not as the activity of reading. Any
    failure leaves the call as it was: the context only helps, it never decides."""
    try:
        rows = list(database.active_tasks_matching(""))
    except Exception:
        return ""
    if not rows:
        return ""
    cut = len(rows) > limit
    if cut:
        # Daily tasks first, then the most recently added.
        rows.sort(key=lambda row: (not row[2], -row[0]))
        rows = rows[:limit]
    names = "; ".join(f"{text} ({'daily' if recurrence else 'one time'})" for _id, text, recurrence in rows)
    note = (" This list is incomplete: he has more tasks, so a name that is not listed may still be "
            "one of his tasks.") if cut else ""
    return f" His active tasks: {names}.{note}{_TASKS_HINT}"


async def request_intent(client, utterance, pending_title=None, followup=None):
    """One forced schema call with no mutating tool offered. Its time is recorded
    in the turn's timing record as intent_ms, so the cost on task turns shows up.

    Returns None when the call fails or answers outside the schema. The caller
    treats that as a refusal, because nothing may run on a guess."""
    system = _SYSTEM + _tasks_context()
    if pending_title:
        system += (f" The assistant just asked whether to skip {pending_title} for today or stop "
                   f"it for good. A reply like that is about {pending_title}: put it in target.")
    content = utterance
    if followup is not None:
        # Small plain text in the one call, never an extra model round.
        system += _FOLLOWUP_SYSTEM
        content = (f"Earlier request: {followup.earlier}\nAssistant question: {followup.question}\n"
                   f"Answer: {followup.answer}")
    context = INTENT_CONTEXT.get()
    if context:
        # The referent table code built for this turn (looser.py). The model
        # only picks keys from it; code checks every key it returns.
        system += _CONTEXT_SYSTEM
        content = f"{content}\n\n{context}"
    started = time.monotonic()
    try:
        message = client.messages.create(
            model=MODEL_A, max_tokens=300, system=system,
            messages=[{"role": "user", "content": content}],
            tools=[INTENT_TOOL], tool_choice={"type": "tool", "name": "record_intent"})
        if inspect.isawaitable(message):
            message = await message
        return parse_intent(message)
    except Exception as exc:
        print(f"Intent call failed: {type(exc).__name__}", flush=True)
        return None
    finally:
        timing.note_intent((time.monotonic() - started) * 1000.0)


# ── Validation ──

def _words(text):
    return re.sub(r"[^a-z0-9']+", " ", (text or "").casefold()).strip()


_STOP_FOR_GOOD = re.compile(r"\b(?:archive|delete|for good|forever|permanently|anymore|no longer|get rid|"
                            r"stop (?:tracking|doing|it)|remove)\b", re.I)
_TODAY = re.compile(r"\b(?:today|tonight|this (?:morning|afternoon|evening)|skip)\b", re.I)

@dataclass
class Verdict:
    kind: str                  # "none" (no change asked), "act", "refuse" or "ask"
    text: str = ""
    gate: "IntentGate | None" = None
    choice: tuple | None = None   # (task id, title) when the question waits for an answer
    question: bool = False        # a "none" verdict for a question, not for a model's no_change
    # Looser wording: a question code asked whose answer the next turn reads
    # (looser.stage), live only once the question was delivered in full.
    staged: dict | None = None


@dataclass
class IntentGate:
    """What one validated request lets the turn run. Used by TurnSafety.preflight
    on every round, so a later round cannot widen it."""
    tool: str | None = None
    action: str = "no_change"
    args_ok: object = None        # callable(args) -> bool, for tools whose arguments matter
    confirm: bool = False         # a pending approval may be answered this turn
    target_id: int | None = None
    plan: dict = field(default_factory=dict)
    # The tool call the validated request fully determines, when it does and when
    # running it is harmless to repeat as the plan says (an add). If the model's
    # own call is missing or does not match the gate, this exact call is run
    # instead, so a validated add never depends on the model's choice. Complete,
    # stop and skip have none: the forced tool round is enough, and a wrong call
    # for a destructive change is refused, not replaced.
    call: dict | None = None
    # The call exactly as validated. A model call the gate accepts is rewritten to
    # this before it runs, so the stored title is the plan's title and never the
    # model's wording with the timing repeated inside it ("take my vitamins every day").
    clean_call: dict | None = None
    # A flagged turn the model called no_change keeps the mutating tools outside
    # the covered set (calendar, remember and the rest), each under its own
    # confirm first flow and guards. The covered tools stay hidden.
    others: bool = False
    # A question about his own things never needs to store a new fact, so on a
    # question turn `remember` stays hidden even though the other tools are offered.
    question: bool = False
    # A turn that only reads, a question or a lookup. Nothing above the READ tier is
    # offered or allowed, timers, reminders, lists, calendar and remembered facts
    # included, in any round. Set for a read the model called no_change; a
    # no_change for a change that is not a task (a calendar write, remember, a
    # text) is not a read and keeps `others`.
    read_only: bool = False

    @property
    def authoritative(self):
        return self.action in AUTHORITATIVE

    @property
    def requires_action(self):
        return self.tool is not None or self.confirm

    def offers(self, name):
        if self.read_only:
            return False
        return (name == self.tool or (self.confirm and name == "confirm_pending_action")
                or (self.others and name not in COVERED_TOOLS and name != "confirm_pending_action"
                    and not (self.question and name == "remember")))

    def permits(self, name, args):
        if not self.offers(name):
            return False
        return self.args_ok is None or name != self.tool or bool(self.args_ok(args))


def closed_gate(confirm=False):
    """No mutating tool at all: the gate for a turn that could not change anything."""
    return IntentGate(confirm=confirm)


def no_change_gate(question=False, read_only=False):
    """The gate for a flagged turn the model called no_change: the covered
    tools stay hidden, every other tool is offered as it was before this step,
    except `remember` when the turn is a question. A read (a question or a
    lookup) is stricter: no tool above the READ tier at all, because a read has
    no reason to change anything and a mutating call on one is a mistake. On
    Nov 28 2026 "What's on my list for today" got a cancel_reminder call and
    the refusal text as its answer."""
    return IntentGate(others=not read_only, question=question, read_only=read_only)


def _refuse(text):
    return Verdict("refuse", f"Nothing was changed. {text}")


def _one_task(target, action, today):
    """(row, None) for the single task the words name, as (id, text,
    recurrence), else (None, verdict) with the question or refusal.

    Scored matching (task_matching.choose) over every active task. A repeating
    task already done or skipped today is still matched, so "I did reading"
    finds Reading and says it is done rather than picking a weaker name. With
    no active candidate, a task settled today that matches is named, else the
    reply lists a few of today's titles."""
    day = today.isoformat()
    found = task_matching.choose(target, database.task_candidates(day)) if target else task_matching.Match("none")
    if found.kind == "one":
        task = found.row
        if action in ("task_complete", "task_skip_today", "task_move") and task.get("paused_today"):
            # A paused item is not on the list and not due, so it is not
            # completed, skipped or moved; it is named so the words are not
            # taken for some other task.
            return None, _refuse(f"{task['text']} is paused. Say 'resume {task['text']}' first.")
        if action in ("task_complete", "task_skip_today") and task["recurrence"] is not None:
            if task["done_today"]:
                return None, _refuse(f"{task['text']} is already done today.")
            if task["skipped_today"]:
                return None, _refuse(f"{task['text']} is skipped today.")
        return (task["id"], task["text"], task["recurrence"]), None
    if found.kind in ("ask", "many"):
        return None, Verdict("ask", f"Nothing was changed. {found.text}")
    settled = task_matching.ranked(target, database.tasks_settled_on(day)) if target else []
    if settled:
        _id, title, how = settled[0][1]
        return None, _refuse(f"{title} is already done today." if how == "done" else f"{title} is skipped today.")
    titles = [row[1] for row in database.tasks_today()][:5]
    listed = f" Today's list: {', '.join(titles)}." if titles else ""
    return None, _refuse(f"No task matches '{target}'.{listed}")


def _task_resolves_to(task_id, title, today):
    """The model's task words name the validated task: the same title, or a
    clear match for it by the same scoring the validation used."""
    def check(args):
        words = str(args.get("task", ""))
        if task_matching.normalize(words) and task_matching.normalize(words) == task_matching.normalize(title):
            return True
        found = task_matching.choose(words, database.task_candidates(today.isoformat()))
        return found.kind == "one" and found.row["id"] == task_id
    return check


_NOT_FOR_GOOD = re.compile(
    r"\b(?:not|never|n't|don't|do not|just not|no)\s+(?:\w+\s+){0,2}?"
    r"(?:for good|forever|permanently)\b", re.I)


def _cancel_scope(utterance, recurrence, title=""):
    """archive, skip or ask, from the words he used and the kind of task.

    A clear stop request archives. Today or tonight skips only today. A bare
    cancel is ambiguous for a daily task, so it asks, and for a one time task
    its only occurrence is the task, so it archives. The task's own title is
    left out, so a task called "Stop smoking" says nothing about scope, and a
    negated phrase such as "not for good" is read as the opposite of "for good".
    Words that ask for both today only and for good conflict, so they ask."""
    text = re.sub(re.escape(title), " ", utterance, flags=re.I) if title else utterance
    only_today = bool(_NOT_FOR_GOOD.search(text))
    text = _NOT_FOR_GOOD.sub(" ", text)
    good = bool(_STOP_FOR_GOOD.search(text))
    today = only_today or bool(_TODAY.search(text))
    if good and today:
        # "skip" alone is a today word; a stop word beside it is a real conflict.
        return "ask" if recurrence else "archive"
    if good:
        return "archive"
    if today:
        return "skip" if recurrence else "archive"
    if re.search(r"\b(?:stop|quit|drop|scrap)\b", text, re.I):
        return "archive"
    return "ask" if recurrence else "archive"


_QUANTITY = (r"(?:a|an|the|about|around|another|half|couple|few|several|dozen|of|and|\d+|hundred|"
             r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
             r"\w+teen|\w+ty)")
_UNCAPTURED_TIMING = re.compile(
    rf"\b(?:(?:in|within|after|for the next)\s+(?:{_QUANTITY}\s+){{0,4}}"
    r"(?:(?:business|working|calendar|full)\s+)?(?:second|minute|hour|day|night|week|fortnight|month|year)s?"
    r"|(?:at|by|around|before|until|till)\s+(?:dawn|dusk|noon|midnight|sunrise|sunset|sundown|daybreak|"
    r"nightfall|lunchtime|dinnertime|bedtime|breakfast|\d)"
    r"|\d{1,2}(?::\d{2})?\s*(?:am|pm)"
    r"|(?:next|this)\s+(?:week|weekend|month|year))\b")


def _uncaptured_timing(intent, utterance, also=()):
    """Timing words he said that the intent step did not capture as timing, or None.

    A relative day or a clock word left in the title would otherwise save the
    task for today, as if he had not said when. The quantity is matched by shape,
    not from a list of number words, so any count before a time unit is caught.
    `also` holds more captured phrases (clauses read in code). Each is taken out
    on its own: joined, they never appear in what he said (Dec 1 2026)."""
    heard = _words(utterance)
    for part in (intent.timing, *also):
        captured = _words(part)
        if captured:
            heard = heard.replace(captured, " ")
    quoted = re.findall(r"[\"“]([^\"”]+)[\"”]", utterance)
    for text in quoted:
        heard = heard.replace(_words(text), " ")
    found = _UNCAPTURED_TIMING.search(heard)
    return found[0] if found else None


# Phrases that name something other than a task, checked before the generic add
# (contract: precedence for overlapping phrases). Books and tracks are not
# tasks, so these never become one, whatever the model recorded.
_NOT_A_TASK_ADD = re.compile(
    r"\b(?:to|on) (?:my |the )?reading list\b|\bto (?:the |my )?(?:list of )?books i(?:'ve| have)? read\b|"
    r"^(?:please )?(?:add|create|start) (?:a )?(?:new )?track\b", re.I)

# Where, not what: "to my list" or "to my tasks" after the title says where it
# goes and is not part of the title (the relaxed add).
_WHERE = re.compile(r" (?:to|on|onto) (?:my|the) (?:tasks|task list|to do list|todo list|list)$", re.I)

# The relaxed add: any of these verbs opens a task add, so "put call the bank
# on my list" is the same request as "add call the bank".
_RELAXED_ADD = re.compile(
    r"^(?:(?:add|create) (?:(a daily task) (?:to |for )?|a (?:new )?task(?: to| for)? )?|"
    r"put |i need to |remind me to |i have to |i've got to |i gotta )(.+)$", re.I)


def _task_add(intent, utterance, today):
    from voice_action_safety import _OTHER_ADD
    text = " ".join(utterance.split()).strip(" .!?,")
    text = re.sub(r"^please ", "", text, flags=re.I)
    text = re.sub(r" please$", "", text, flags=re.I)
    text = re.sub(r"^(?:can|could|would|will) you (?:please )?", "", text, flags=re.I)
    if _NOT_A_TASK_ADD.search(text):
        return _refuse("That isn't a task, so nothing was added to your tasks.")
    match = _RELAXED_ADD.fullmatch(text)
    if not match or _OTHER_ADD.match(text.casefold()):
        return _refuse("I didn't catch that as a task to add. Say it like 'add call the bank'.")
    title = _WHERE.sub("", intent.target).strip()
    if not title:
        return _refuse("What should the task be called?")
    if intent.timing and _words(intent.timing) not in _words(utterance):
        return _refuse("I didn't hear that timing. Please say it again.")
    stray = _uncaptured_timing(intent, utterance)
    if stray:
        return Verdict("refuse",
                       f"Nothing was changed. I can't set '{stray}' by voice. When do you want that? "
                       f"I can add it for today, or as a daily task starting today or on a day you name.")
    intro = "a daily task to " if match[1] else ""
    # "to my tasks" says where, not what, so it is not part of the title or timing.
    rest = _WHERE.sub("", match[2])
    # The start clause he said, copied by the intent step, is what the resolver
    # checks the first day against. A weekday repeat in the copied timing is
    # read as "every day" there, as the resolver reads it in the words.
    starts = None
    # "every 3 days", "every other day", "twice a week", "three times a week on
    # Mondays and Fridays": a stored schedule (migration 054), read by code from
    # the words. Anything the resolver below would ask about stays its question.
    try:
        scheduled = schedules.phrase(rest, today)
    except schedules.ScheduleError as exc:
        return _refuse(str(exc))
    if scheduled is not None:
        return _scheduled_add(intent, utterance, text, title, rest, scheduled, today)
    copied = task_scheduling.as_daily(intent.timing or "")
    if task_scheduling._START.search(copied):
        starts = task_scheduling._DAILY.sub(" ", copied).strip()
    plan = task_scheduling.resolve_task_schedule(f"add {intro}{rest}", title=title, today=today,
                                                 starts=starts)
    if plan.outcome != "supported":
        if not plan.about_timing:
            return Verdict("refuse", f"Nothing was changed. {plan.reason}")
        if plan.reason.endswith("?"):
            # A repeat it cannot store ("every week" with no day, every other
            # week, monthly) is its own question.
            return Verdict("refuse", f"Nothing was changed. {plan.reason}")
        return Verdict("refuse",
                       f"Nothing was changed. {plan.reason} When do you want that? I can add it for today, "
                       f"or as a daily task starting today or on a day you name.")
    weekdays = list(plan.weekdays) if plan.weekdays else None
    # The long standing title check: the title is exactly the words after the
    # command, with no timing word left in it, quotes and media titles aside.
    # A weekday repeat is said as "every day" for it, since the days are kept
    # in the plan and the check is about the title.
    from voice_action_safety import _intent_matches
    checked = _without_start(f"add {intro}{task_scheduling.as_daily(rest)}")
    if not _intent_matches("task_add", {"task": title, "recurrence": plan.recurrence}, checked):
        return Verdict("refuse",
                       f"Nothing was changed. I'm not sure '{title}' is the whole task. Say just the task, "
                       f"like 'add {title}'. Add 'every day' if it repeats.")

    # No duplicates: the same task, with the same recurrence, already on the list
    # means there is nothing to add. Without this check the forced add would
    # make a second row, and "cancel reading" would then ask which Reading.
    # All active tasks, compared by meaning: a substring search would miss
    # "Water the cactus" for "water to the cactus".
    for _id, existing, recurrence in database.active_tasks_matching(""):
        if recurrence == plan.recurrence and task_scheduling.same_title(title, existing):
            kind = "a daily task" if recurrence else "a task"
            return Verdict("refuse", f"Nothing was changed. {existing} is already {kind} on your list.")

    def title_ok(written):
        # By meaning, so "Water the cactus" is the call for "add water to the cactus".
        if task_scheduling.same_title(title, written):
            return True
        # The model may repeat the validated timing inside the title, as in
        # "take my vitamins every day". That is the same task, and the stored
        # title is cleaned to the plan's (clean_call below).
        said = intent.timing.strip()
        written = " ".join(written.split())
        if said and written.casefold().endswith(" " + said.casefold()):
            return task_scheduling.same_title(title, written[:-len(said)].strip())
        return False

    def args_ok(args):
        given = args.get("weekdays")
        return (title_ok(str(args.get("task", "")))
                and args.get("recurrence") == plan.recurrence
                and args.get("start_date") == plan.start_date
                and (sorted(given) if isinstance(given, list) else given) == weekdays)
    call = {"task": title}
    if plan.recurrence:
        call["recurrence"] = plan.recurrence
    if plan.start_date:
        call["start_date"] = plan.start_date
    if weekdays:
        call["weekdays"] = weekdays
    # The code may add the task itself, when the model's call is missing or wrong,
    # only for an explicit command ("add", "create", "put"). "I need to..." and
    # the like stay with the model's own valid call, and a failed call is a refusal.
    explicit = re.match(r"(?:add|create|put)\b", text, re.I) is not None
    return Verdict("act", gate=IntentGate("task_add", "task_add", args_ok, call=call if explicit else None, clean_call=call,
                                          plan=dict(recurrence=plan.recurrence, start_date=plan.start_date,
                                                    weekdays=weekdays, day=today.isoformat())))


def _scheduled_add(intent, utterance, text, title, rest, found, today):
    """The add of a repeating task on a stored schedule (every n days, n times
    a week). The words left after the schedule clause must be the title."""
    span, schedule = found
    remaining = " ".join((rest[:span.start()] + " " + rest[span.end():]).split()).strip(" ,")
    if task_scheduling._START.search(remaining) or task_scheduling._DEADLINE.search(remaining):
        return _refuse("I can't set a start day or a due date together with that. Say just the task and how often.")
    if not task_scheduling.same_title(title, remaining):
        return Verdict("refuse",
                       f"Nothing was changed. I'm not sure '{title}' is the whole task. Say just the task, "
                       f"then how often, like 'add {title} twice a week'.")
    for _id, existing, recurrence in database.active_tasks_matching(""):
        if recurrence == "daily" and task_scheduling.same_title(title, existing):
            return _refuse(f"{existing} is already a repeating task on your list.")

    def title_ok(written):
        if task_scheduling.same_title(title, written):
            return True
        said = intent.timing.strip()
        written = " ".join(written.split())
        return bool(said and written.casefold().endswith(" " + said.casefold())
                    and task_scheduling.same_title(title, written[:-len(said)].strip()))

    def args_ok(args):
        return (title_ok(str(args.get("task", ""))) and args.get("recurrence") == "daily"
                and args.get("schedule") == schedule and not args.get("start_date")
                and not args.get("weekdays"))
    call = {"task": title, "recurrence": "daily", "schedule": schedule}
    explicit = re.match(r"(?:add|create|put)\b", text, re.I) is not None
    return Verdict("act", gate=IntentGate("task_add", "task_add", args_ok, call=call if explicit else None,
                                          clean_call=call,
                                          plan=dict(recurrence="daily", start_date=None, weekdays=None,
                                                    schedule=schedule, day=today.isoformat())))


# ── What each write is bound to ──
# The tool name alone is not a permission. Each gate also holds the words the
# intent was validated against, and a call whose arguments say something else
# is refused before anything runs.

_UNITS = {"second": 1, "seconds": 1, "sec": 1, "secs": 1, "minute": 60, "minutes": 60, "min": 60,
          "mins": 60, "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600}
_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate(
    "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()) if i >= 2}


def _number(words):
    """An integer from one to ninety nine said in digits or words, else None."""
    words = words.replace("-", " ").split()
    if len(words) == 1:
        word = words[0]
        if word.isdigit():
            return int(word)
        if word in ("a", "an"):
            return 1
        return _ONES.get(word) or _TENS.get(word)
    if len(words) == 2 and words[0] in _TENS and words[1] in _ONES and 0 < _ONES[words[1]] < 10:
        return _TENS[words[0]] + _ONES[words[1]]
    return None


def spoken_seconds(timing):
    """The length in seconds of "ten minutes", "an hour", "half an hour",
    "an hour and a half", "one hour thirty minutes" or "ninety seconds". None
    when the words are anything else."""
    text = _words(timing)
    text = re.sub(r"^(?:for|in|after)\s+", "", text)
    if text in ("half an hour", "half hour", "a half hour"):
        return 1800
    total, count, half, parts = 0, [], 0, 0
    for word in text.replace("-", " ").split():
        if word == "and":
            continue
        if word not in _UNITS:
            count.append(word)
            continue
        # "one and a half hours": the half belongs to the count in front of the unit.
        extra = count[-2:] == ["a", "half"]
        number = _number(" ".join(count[:-2] if extra else count))
        if not number:
            return None
        total += number * _UNITS[word] + (_UNITS[word] // 2 if extra else 0)
        half, count, parts = _UNITS[word], [], parts + 1
    if count == ["a", "half"] and half >= 60:
        # "an hour and a half": the half follows the unit.
        total += half // 2
    elif count:
        return None
    return total if parts else None


def _timer_args(seconds):
    def check(args):
        unit = _UNITS.get(str(args.get("unit", "")))
        amount = args.get("amount")
        return bool(unit) and type(amount) is int and amount * unit == seconds
    return check


_CLOCK = re.compile(
    r"^(?:(tomorrow|today|tonight)\s+)?(?:(?:at|by)\s+)?(\d{1,2}|[a-z-]+)(?::(\d{2}))?\s*(?:([ap])\.?m\.?)?$")


def _due_matches(due, timing, now):
    """Whether an ISO due time is the one the timing words say. Only a length
    from now or a clock time is understood; any other wording is not accepted."""
    try:
        when = datetime.fromisoformat(due)
    except (TypeError, ValueError):
        return False
    if when.tzinfo is not None:
        # The model may send an offset. Compare it as local clock time, never
        # subtract an aware time from the naive clock.
        when = when.astimezone().replace(tzinfo=None)
    seconds = spoken_seconds(timing)
    if seconds is not None:
        return abs((when - now).total_seconds() - seconds) <= 120
    clock = _CLOCK.match(" ".join(timing.lower().split()).replace("o'clock", "").strip())
    hour = _number(clock[2]) if clock else None
    if hour is None or hour > 24:
        return False
    # The day he said counts too. "tomorrow at 5 pm" is tomorrow's date, never a
    # later one at the same hour, and a clock time with no day is today or tomorrow.
    today = now.date()
    allowed = {today + timedelta(days=1)} if clock[1] == "tomorrow" else (
        {today} if clock[1] else {today, today + timedelta(days=1)})
    if when.date() not in allowed:
        return False
    minute, meridiem = int(clock[3] or 0), clock[4]
    if meridiem:
        hour = hour % 12 + (12 if meridiem == "p" else 0)
        return (when.hour, when.minute) == (hour, minute)
    return (when.hour % 12, when.minute) == (hour % 12, minute)


def _reminder_args(intent, utterance):
    """The content is exactly the words the intent named, not any piece of the
    request, and the due time is the one the timing words say."""
    wanted = _words(re.sub(r"^to\s+", "", _words(intent.target)))
    timing = intent.timing
    # A day he said that the intent left out of the timing still counts: "tomorrow
    # at 5 pm" with only "at 5 pm" copied must not fire at 5 pm today.
    if (timing and "tomorrow" not in _words(timing) and re.search(r"\btomorrow\b", _words(utterance))
            and spoken_seconds(timing) is None):
        timing = f"tomorrow {timing}"

    def check(args):
        content = _words(re.sub(r"^to\s+", "", _words(str(args.get("content", "")))))
        if not content or content != wanted:
            return False
        due = args.get("due")
        if due is None:
            return not timing
        return bool(timing) and _due_matches(due, timing, datetime.now())
    return check


_LIST_PREPOSITIONS = ("to", "on", "from", "off", "in")


def _spoken_list(spoken, item=""):
    """The list he named, as said ("hardware store" from "to my hardware store
    list"), or None when he named none. The name is the words between the
    preposition after the item and the word list, so a name of any length is read
    whole and a name with a preposition inside it ("back to school") is not cut
    at that word. When the item is not found in the words, the last preposition
    before "list" is used."""
    words = spoken.split()
    if "list" not in words:
        return None
    end = len(words) - 1 - words[::-1].index("list")
    start = end - 1
    item_words = item.split()
    for at in range(len(words) - len(item_words) + 1):
        if item_words and words[at:at + len(item_words)] == item_words and at + len(item_words) <= end:
            start = at + len(item_words)
            while start < end and words[start] not in _LIST_PREPOSITIONS:
                start += 1
            break
    else:
        while start >= 0 and words[start] not in _LIST_PREPOSITIONS:
            start -= 1
    if start < 0 or start >= end:
        return None
    name = words[start + 1:end]
    while name and name[0] in ("my", "the"):
        name = name[1:]
    return " ".join(name) or None


def _list_args(intent, utterance, action, row_list=None):
    """The item and the list are exactly the ones he named. For list_add a list
    he did not name is grocery, as it always was. For list_check the row was
    resolved when the intent was validated, so a call that names another list
    than that row's is refused."""
    from lists_tasks import stored_list_name
    item = _words(re.sub(r"^(?:the|my)\s+", "", _words(intent.target)))
    named = _spoken_list(_words(utterance), item)
    expected = stored_list_name(named) if named else ("grocery" if action == "list_add" else row_list)

    def check(args):
        got = _words(re.sub(r"^(?:the|my)\s+", "", _words(str(args.get("item", "")))))
        if got != item:
            return False
        if not args.get("list_name"):
            return action == "list_check"
        try:
            return stored_list_name(args["list_name"]) == expected
        except ValueError:
            return False
    return check


def list_add_call(intent, utterance):
    """The list add his words fully determine: the item as he said it and the
    list he named, grocery when he named none. For a request code resolved and
    runs itself (looser.py), where there is no model call to check."""
    from lists_tasks import stored_list_name
    item = re.sub(r"^(?:the|my)\s+", "", " ".join(intent.target.split()), flags=re.I)
    named = _spoken_list(_words(utterance), _words(item))
    return {"item": item, "list_name": stored_list_name(named) if named else "grocery"}


def _list_check(intent, utterance):
    """Settle which one unchecked item is meant before anything runs, so the write
    checks that row and never whichever row the words match later."""
    from lists_tasks import stored_list_name
    named = _spoken_list(_words(utterance), _words(intent.target))
    list_id = None
    if named:
        wanted = stored_list_name(named)
        list_id = database.find_list(wanted)
        if list_id is None:
            return _refuse(f"There is no {wanted} list.")
    # Looked up as he said it, punctuation kept, because the stored text keeps it
    # too: "half-and-half" is not found by "half and half".
    item = re.sub(r"^(?:the|my)\s+", "", " ".join(intent.target.split()), flags=re.I)
    matches = database.unchecked_items_matching(list_id, item)
    if not matches:
        return _refuse(f"No unchecked item matches '{item}'.")
    if len(matches) > 1:
        return _refuse(f"More than one item matches '{item}': {', '.join(m[1] for m in matches)}. "
                       f"Which one do you mean?")
    row = database.get_list_item(matches[0][0])
    return Verdict("act", gate=IntentGate("list_check", "list_check",
                                          _list_args(intent, utterance, "list_check", row[3]),
                                          plan=dict(item_id=row[0]),
                                          # The row is settled, so the call is too: the tool
                                          # checks the validated row whatever words it is given.
                                          clean_call={"item": row[1], "list_name": row[3]}))


_NEGATION = re.compile(r"\b(?:not|never|no|nothing|neither|nor|unfinished|incomplete)\b|n't\b", re.I)
_HYPOTHETICAL = re.compile(
    r"\?|\b(?:if|when|once|whether|should|would|could|might|maybe|going to|gonna|plan to|plans to|"
    r"supposed to|about to|will)\b|'ll\b", re.I)
_QUESTION_START = re.compile(r"^(?:did|do|does|have|has|am|is|was|were|what|when|how|why|who|which)\b", re.I)
_READ_START = re.compile(
    r"^(?:did|does|have|has|am|is|are|was|were|what|what's|whats|how|why|who|which|where|"
    r"when (?:did|do|does|is|was|are|were|will)|do (?:i|we|you)|any)\b", re.I)


def _asks_a_question(utterance):
    """True for a question about the user's own things ("what is on my list",
    "did I finish reading"). A polite request ("can you add eggs") is not one."""
    text = " ".join((utterance or "").split()).strip(" .!").removeprefix("please ").removeprefix("Please ")
    if re.match(r"^(?:can|could|would|will) you\b", text, re.I):
        return False
    return bool(_READ_START.match(text))


# Asking to be told something, without a question word. "Tell me what is on my
# list" and "show me my calendar" are reads. "Tell me at five to call" is not,
# and "list" or "read" alone is too ambiguous to count.
_LOOKUP_START = re.compile(
    r"^(?:tell me (?:what|which|when|where|who|how|whether|if|about)|show me|read me|read out|"
    r"give me (?:my|the|a summary)|list (?:my|the|all|what))\b", re.I)


# A request worded as a question. "Is there a way to put lunch on my calendar" and
# "any chance you can remember my locker code" ask for a change, so they are not reads.
# "Can you tell me what is on my list" opens with a polite frame that is stripped first.
_REQUEST_FRAME = re.compile(
    r"\b(?:(?:could|can|would|will|may|might) (?:you|i|we)\b|is there (?:a way|any way)\b|any chance\b|"
    r"would it be possible\b|i was wondering if\b|would you mind\b|"
    r"do you think (?:you|i|we) (?:could|can|would|might)\b|how about (?:you|we)\b)", re.I)


_TODAYS_LIST = re.compile(
    r"^(?:what'?s|what is|what all is|tell me what'?s|read me what'?s) (?:left )?on my "
    r"(?:list|to ?do list|task list|tasks)(?: (?:for )?today)?$", re.I)
_READ_HISTORY = re.compile(
    r"^(?:what|which) books (?:have i|did i) (?:read|finish|finished)(?: so far)?$|"
    r"^(?:what'?s|what is) on my read list$|^(?:what|which) books are on my read list$", re.I)


def _read_words(utterance):
    text = " ".join((utterance or "").split()).strip(" .!?")
    text = re.sub(r"^(?:please|hey nova|nova)[, ]+", "", text, flags=re.I)
    return _POLITE_OPEN.sub("", text, count=1).replace("’", "'")


def code_read(utterance):
    """(tool, arguments) for a read whose answer code speaks word for word, or
    None. "What's on my list" names no list: the contract reads today's tasks,
    so code answers it instead of the model asking which list. The read list is
    said in code so its wording is fixed."""
    text = _read_words(utterance)
    if _TODAYS_LIST.match(text):
        return "tasks_today", {}
    if _READ_HISTORY.match(text):
        return "tracks_read", {"what": "read_list"}
    return pause_intent.read_for(text) or steps_intent.read_for(text)


def todays_list_read(utterance):
    return code_read(utterance) == ("tasks_today", {})


def is_read_request(utterance):
    """A question, or a request to be told something. The turn only reads, so a
    tool that changes anything has no place in it. A question worded as a request
    for a change, and a read with a change added to it ("... and add milk"), are
    not reads: those keep the tools they always had."""
    text = " ".join((utterance or "").split()).strip(" .!")
    text = re.sub(r"^(?:please|hey nova|nova)[, ]+", "", text, flags=re.I)
    text = _POLITE_OPEN.sub("", text, count=1)
    if _REQUEST_FRAME.search(text) or _COMPOUND.search(text):
        return False
    return _asks_a_question(text) or bool(_LOOKUP_START.match(text))


_POLITE_OPEN = re.compile(r"^(?:please\s+)?(?:(?:can|could|would|will) you\s+(?:please\s+)?)?", re.I)


def _affirmative(utterance):
    """True for a plain statement or command. Negation, a question and a
    hypothetical clause all fail, so "I didn't finish reading" never completes it."""
    text = " ".join(utterance.split()).strip(" .!")
    asked = bool(re.search(r"\b(?:can|could|would|will) you\b", text, re.I))
    text = _POLITE_OPEN.sub("", text.rstrip("?")) if asked else text
    if _QUESTION_START.match(text.strip()) or _NEGATION.search(text):
        return False
    return not _HYPOTHETICAL.search(text)


# ── The verb must be the intent's action, said about the task ──
# A completion or removal word found anywhere in the sentence is not enough:
# "I almost finished reading" holds the word finished and still is not a report
# that reading is done. The words before the task must be exactly a command or
# a first person report of the intent's action, and the words after it only
# filler that cannot change what happened.

_OPENER = r"(?:please )?(?:(?:can|could|would|will) you (?:please )?)?"
_ARTICLE = r"(?: (?:the|my|that|this))?"
_COMPLETE_BEFORE = re.compile(
    rf"{_OPENER}(?:(?:mark|complete|finish|check|cross|tick)(?: off)?|"
    r"(?:i|i've|ive|i have)(?: (?:just|already|now|finally|really|actually|totally|completely|also|then))* "
    r"(?:finished|completed|did|took|called|paid|got|bought|wrapped up|handled|sent|submitted|checked off|"
    r"crossed off|ticked off)|"
    r"(?:i'm|im|i am) (?:now )?done with|(?:i )?just (?:finished|completed|did))"
    rf"{_ARTICLE}")
_COMPLETE_AFTER_WORDS = {"today", "tonight", "now", "already", "just", "this", "morning", "afternoon",
                         "evening", "for", "please", "too", "off", "as", "done", "complete", "completed",
                         "finished", "is", "are", "task", "routine", "habit", "it", "finally", "really"}

# A verb that names one particular act must be the task's own act. "I bought my
# vitamins" says nothing about taking them, so it cannot complete "Take vitamins".
# Only a task whose first word is one of these verbs is held to its own forms;
# a task named "Vitamins" still takes "I took my vitamins".
_VERB_FORMS = {"take": {"take", "took", "taken"}, "call": {"call", "called"}, "pay": {"pay", "paid"},
               "get": {"get", "got"}, "buy": {"buy", "bought"}, "send": {"send", "sent"},
               "submit": {"submit", "submitted"}}
_SPECIFIC_VERB = re.compile(r"\b(?:took|taken|called|paid|got|bought|sent|submitted)\b")


def _verb_fits_task(before, title):
    """False when `before` reports a particular act that is not the task's own."""
    verb = _SPECIFIC_VERB.search(before)
    first = (_words(title).split() or [""])[0]
    return verb is None or first not in _VERB_FORMS or verb[0] in _VERB_FORMS[first]
_REMOVE_BEFORE = re.compile(
    rf"{_OPENER}(?:cancel|stop(?: tracking| doing)?|archive|delete|remove|skip|drop|scrap|quit|"
    r"forget(?: about)?|get rid of|i (?:no longer|don't|dont|do not) (?:need|want)(?: to)?(?: do)?)"
    rf"{_ARTICLE}")
_REMOVE_AFTER_WORDS = {"actually", "anyway", "then", "instead", "today", "tonight", "this", "morning", "afternoon", "evening", "for", "good",
                       "forever", "permanently", "anymore", "any", "more", "no", "longer", "from", "now",
                       "on", "not", "but", "please", "task", "routine", "habit", "just", "only", "it"}


def _around_target(utterance, target):
    """(words before, words after) the target in what was said, or None."""
    heard, wanted = _words(utterance), _words(target)
    found = re.search(rf"(?<![a-z0-9']){re.escape(wanted)}(?![a-z0-9'])", heard) if wanted else None
    return (heard[:found.start()].strip(), heard[found.end():].strip()) if found else None


def _says_action(action, utterance, target, title=""):
    """Whether the words are a plain command or report of `action` on the target."""
    around = _around_target(utterance, target)
    if around is None:
        return False
    before, after = around
    after_words = after.split()
    if action == "task_complete":
        if before:
            return (bool(_COMPLETE_BEFORE.fullmatch(before)) and set(after_words) <= _COMPLETE_AFTER_WORDS
                    and _verb_fits_task(before, title))
        # "reading is done": no verb in front, so the words after must say it.
        return bool(re.fullmatch(r"(?:is |are |was )?(?:now |already |just )?(?:done|complete|completed|finished)"
                                 r"(?: (?:today|now|already))?", after))
    return bool(_REMOVE_BEFORE.fullmatch(before)) and set(after_words) <= _REMOVE_AFTER_WORDS


_TODAY_ONLY = re.compile(
    r"^(?:today|tonight|right now|now|this (?:morning|afternoon|evening)|for good|forever|permanently|"
    r"from now on|anymore|any more|for today|for tonight)$", re.I)
_OTHER_DAY = re.compile(
    r"\b(?:yesterday|tomorrow|last (?:night|week|month|year|\w+day)|next \w+|day after|day before|"
    r"(?:days?|weeks?|months?) ago|in \w+ (?:days?|weeks?|months?)|"
    r"(?:mon|tues?|wednes|thurs?|fri|satur|sun)day|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december) \d|"
    r"\d{1,2}[/-]\d{1,2}|the \d{1,2}(?:st|nd|rd|th)|this (?:week|weekend)|the day before)\b", re.I)


def _only_today(intent, utterance, title):
    """True when nothing says a day other than today. The task title is left
    out first, so a task called "Monday review" is not a day. The timing
    words he gave, if any, must be today words too."""
    if intent.timing and not _TODAY_ONLY.match(" ".join(intent.timing.split()).strip(" .!,")):
        return False
    rest = re.sub(re.escape(title), " ", utterance, flags=re.I) if title else utterance
    rest = re.sub(re.escape(intent.target), " ", rest, flags=re.I) if intent.target else rest
    return not _OTHER_DAY.search(rest)


def _without_start(text):
    """The request with its first day clause cut out, for the title check."""
    marker = task_scheduling._START.search(text)
    if not marker:
        return text
    daily = task_scheduling._DAILY.search(text, marker.end())
    end = daily.start() if daily else len(text)
    return " ".join(f"{text[:marker.start()]} {text[end:]}".split())


_PRONOUN = re.compile(r"\b(?:that one|this one|those|these|that|this|them|it|one)\b", re.I)


# The model readings a phrase in track_intent.precedence overrides.
_ROUTABLE = ("task_add", "list_add", "no_change", "task_complete", *track_intent.ACTIONS)
# What the model may have recorded for "pause X" or "resume X": a stop, a skip
# or a move are its likeliest misreadings. Code reads the verb from his words.
_PAUSE_ROUTABLE = _ROUTABLE + ("task_archive", "task_skip_today", "task_repeat_edit", "task_move",
                               *pause_intent.ACTIONS)
# The same for "schedule X" and "unschedule X" (migration 055): a move, a
# reminder or a repeat change are its likeliest misreadings.
_PLACE_ROUTABLE = _PAUSE_ROUTABLE + ("reminder", "task_archive", *placement_intent.ACTIONS)
# "set my step goal to N" (Amendment 1): a repeat or rename edit is the likeliest misreading.
_STEPS_ROUTABLE = _ROUTABLE + ("task_repeat_edit", "task_rename", "task_move", *steps_intent.ACTIONS)

_NAMES_A_TASK = ("task_archive", "task_skip_today", "task_complete", "task_rename", "task_move",
                 "task_repeat_edit")


def _replace_named(earlier, target, new_value=""):
    """The earlier request with the words that named a task swapped for
    `target`, or None. The span is the one the matcher scores highest against
    the target (the longest on a tie), and it must have been a candidate, so
    "remove the bank thing" swaps "the bank thing". Words of a new value
    ("to Friday") are never part of the span."""
    words = earlier.split()
    span = _best_span(words, target, new_value)
    if span is None:
        return None
    first, last = span
    return " ".join(words[:first] + [target] + words[last:])


def _best_span(words, target, new_value=""):
    """(first, last) of the run of `words` the matcher scores highest against
    `target` (the longest on a tie), at least a candidate, or None. Words of a
    new value are never part of it."""
    if not target or not words:
        return None
    value = set(_words(new_value).split())
    best = None
    for first in range(len(words)):
        for last in range(first + 1, len(words) + 1):
            span = words[first:last]
            if value & set(_words(" ".join(span)).split()):
                continue
            value_score = task_matching.score(" ".join(span), target)
            if value_score < task_matching.CANDIDATE:
                continue
            key = (value_score, last - first)
            if best is None or key > best[0]:
                best = (key, first, last)
    return None if best is None else best[1:]


def _said_target(intent, utterance):
    """The intent with its target replaced by his own words that name it, when
    the model wrote a task title he did not say ("Call the bank" for "delete
    the bank thing"; the intent call sees his task list). The task is then
    matched from what he said, never from the model's title. None when no run
    of his words is a candidate for the model's target."""
    words = _words(utterance).split()
    span = _best_span(words, intent.target, intent.new_value)
    if span is None:
        return None
    said = " ".join(words[span[0]:span[1]])
    return Intent(intent.action, said, intent.timing, intent.more, intent.new_value)


def _followup_command(followup, intent):
    """The one sentence the answer amounts to, so the ordinary verb, scope and
    day checks read a command and not a question and an answer. For a task
    named by the answer, the earlier request's "that" becomes the target
    ("cancel that actually" and "stretching" give "cancel stretching actually").
    Scope words he added ("for good", "today") are kept. Anything else is the
    earlier request followed by the answer ("remind me to call Sam" and
    "at five")."""
    earlier = " ".join(followup.earlier.split()).rstrip(" .!?")
    answer = " ".join(followup.answer.split()).strip(" .!?")
    named = ("task_archive", "task_skip_today", "task_complete", "task_rename", "task_move", "task_repeat_edit")
    if intent.action not in named:
        return f"{earlier} {answer}"
    replaced = _replace_named(earlier, intent.target, intent.new_value)
    if replaced is not None:
        # "remove the bank thing" and "Pay the bank" (after "Which one: ...?")
        # give "remove Pay the bank": the words that matched are swapped for
        # the task the answer picked.
        command = replaced
    elif _PRONOUN.search(earlier):
        # A function, not the target text itself: sub() would read a backslash in a
        # model written target as a template escape and crash the turn.
        command = _PRONOUN.sub(lambda _found: intent.target, earlier, count=1)
    else:
        command = f"{earlier} {intent.target}"
    if intent.action in ("task_rename", "task_move", "task_repeat_edit"):
        return command
    scope = [found[0] for found in (_STOP_FOR_GOOD.search(answer), _TODAY.search(answer)) if found]
    return " ".join([command, *scope])


def validate(intent, utterance, today=None, choice=None, tier="hokage", followup=None):
    """Turn a recorded Intent into a Verdict. Every failure is a refusal or a
    question with no write; only a verdict of "act" carries a gate.

    With a followup, `utterance` is his answer and the checks run on an
    effective text: the target may come from the assistant's own question, but
    the verb, scope and day come from a command built from the earlier request,
    so every rule is the one an ordinary request meets."""
    if followup is not None:
        if _asks_a_question(followup.answer):
            return Verdict("none", question=True)
        # Answers to the questions tracks ask (the table of contents, a
        # chapter's length, a recommendation) are read in code from the
        # question, never from the model's reading of the answer.
        answered = track_intent.answer(followup, today or date.fromisoformat(database.task_day()))
        if answered is None:
            # "Until when?" and a pause's check in are read from the question too.
            answered = pause_intent.answer(followup, today or date.fromisoformat(database.task_day()))
        if answered is None:
            # "How long does it take?" and "Between what times?" (placement).
            answered = placement_intent.answer(followup, today or date.fromisoformat(database.task_day()))
        if answered is not None:
            return _tier_checked(answered, tier)
        if intent is None:
            # No reading of his answer. The earlier request was a possible change,
            # so never answer as if it were chat, where a model could claim the
            # change was made. Refuse safely and let him say it again.
            return _refuse("I couldn't tell what you meant. Please say it again.")
        if intent.action == "no_change":
            return Verdict("none")
        if intent.more or re.search(r"\bboth\b", followup.answer, re.I):
            return _refuse("Please ask for one change at a time.")
        # A model that dodged the target or invented one still has to pass the
        # containment and one task checks below on the joined words.
        heard_text, utterance = followup.joined(), _followup_command(followup, intent)
    else:
        heard_text = None
    # A question or a read is never a request to change something, whatever the
    # model recorded, so it is never answered with "Nothing was changed".
    if _asks_a_question(utterance):
        return Verdict("none", question=True)
    # The phrases that name a book or a track, and "add it" for a waiting
    # recommendation, win over the generic add whatever the model recorded.
    routed = track_intent.precedence(utterance)
    if routed is None and followup is None:
        # "pause X" and "resume X" are pause actions whatever the model recorded.
        routed = pause_intent.precedence(utterance)
    if routed is None and followup is None:
        # "unschedule X", and "schedule X" when X is one of his items.
        routed = placement_intent.precedence(utterance)
    if routed is None and followup is None:
        routed = steps_intent.precedence(utterance)
    if intent is None and routed is not None and followup is None:
        # Code reads every value of these phrases from the words, so a model
        # reply that could not be parsed (two records for a table of contents)
        # does not stop them.
        intent = Intent(routed)
    if intent is None:
        return _refuse("I didn't catch what you wanted to change. Please say it again.")
    if routed is not None and intent.action in (_PAUSE_ROUTABLE if routed in pause_intent.ACTIONS
                                                else _PLACE_ROUTABLE if routed in placement_intent.ACTIONS
                                                else _STEPS_ROUTABLE if routed in steps_intent.ACTIONS
                                                else _ROUTABLE + (routed,)):
        # A table of contents lists several chapters but is one change.
        more = intent.more and not track_intent.code_book_phrase(track_intent._text(utterance))
        intent = Intent(routed, intent.target, intent.timing, more, intent.new_value)
    elif (intent.action == "task_complete" and track_intent.book_op(utterance)) or (
            intent.action == "task_complete" and _passive_finish(intent, utterance, today)):
        # "I read both", "I finished my book", or "I finished <a book with no task>".
        intent = Intent("book_edit", intent.target, intent.timing, intent.more, intent.new_value)
    if intent.action == "list_add" and _WHERE.search(track_intent._text(utterance)):
        # "Add call the bank to my list" names no list: it is the relaxed task
        # add (contract table), whatever the model recorded. A named list
        # ("to my grocery list") stays a list add.
        intent = Intent("task_add", intent.target, intent.timing, intent.more, intent.new_value)
    if intent.action == "task_undo" and not _UNDO_WORDS.search(utterance) and _VAGUE_CANCEL.search(utterance):
        # Undo takes only its own phrases. "Cancel that" keeps the vague cancel
        # it had before undo existed: it asks which task, and never takes back
        # the last change.
        target = "" if _PRONOUN.fullmatch(intent.target.strip()) else intent.target
        intent = Intent("task_archive", target, intent.timing, intent.more, intent.new_value)
    # Before the one change check: "show my list and check whether milk is on
    # it" holds two verbs but asks for no change, and the model said so.
    if intent.action == "no_change":
        return Verdict("none")
    if intent.more or _COMPOUND.search(utterance):
        return _refuse("Please ask for one change at a time.")
    if intent.action not in ACTION_TOOL:
        return _refuse("I didn't catch what you wanted to change. Please say it again.")
    # The permission floor comes before any lookup, so a speaker below the
    # tool's tier learns nothing about which tasks exist or what they are called.
    floor = ACTION_TOOL[intent.action]
    if floor in registry and not permits(registry.get(floor), tier):
        return _refuse("You don't have permission for that.")
    today = today or date.fromisoformat(database.task_day())
    if intent.action in track_intent.ACTION_TOOL:
        # Tracks, books, categories and recommendations read every value from
        # the words and the database, so the model's target need not appear.
        return track_intent.validate(intent, utterance, today)
    if intent.action in pause_intent.ACTION_TOOL:
        return pause_intent.validate(intent, utterance, today)
    if intent.action in placement_intent.ACTION_TOOL:
        return placement_intent.validate(intent, utterance, today)
    if intent.action in steps_intent.ACTION_TOOL:
        return steps_intent.validate(intent, utterance, today)
    heard = _words(heard_text or utterance)
    # An answer to a pending skip or stop question names no task, so the model
    # fills the task in from the question. That is the one case where the target
    # need not appear in the words, and it must be exactly the pending task.
    answering = (choice is not None and intent.action in ("task_archive", "task_skip_today")
                 and _words(intent.target) == _words(choice[1]))
    # An added task's title is checked by meaning against the words after the
    # command in _task_add, because the model may tidy it ("Water the cactus").
    if (intent.action not in ("timer", "reminder", "task_add") and intent.target and not answering
            and _words(intent.target) not in heard):
        said = _said_target(intent, utterance) if intent.action in _NAMES_A_TASK else None
        if said is None:
            return _refuse("I'm not sure which one you mean. Please say it again.")
        intent = said

    if intent.action == "timer":
        seconds = spoken_seconds(intent.timing)
        if not seconds or _words(intent.timing) not in heard:
            return _refuse("How long should the timer run? Say it like 'ten minutes'.")
        return Verdict("act", gate=IntentGate("set_timer", "timer", _timer_args(seconds)))
    if intent.action == "reminder":
        if not intent.target or _words(intent.target) not in heard:
            return _refuse("What should I remind you about?")
        if intent.timing and _words(intent.timing) not in heard:
            return _refuse("I didn't hear that time. Please say it again.")
        return Verdict("act", gate=IntentGate("set_reminder", "reminder", _reminder_args(intent, utterance)))
    if intent.action in ("list_add", "list_check"):
        if not intent.target:
            return _refuse("Which item do you mean?")
        if intent.action == "list_check":
            return _list_check(intent, utterance)
        return Verdict("act", gate=IntentGate("list_add", "list_add",
                                              _list_args(intent, utterance, "list_add")))
    if intent.action == "task_add":
        return _task_add(intent, utterance, today)
    if intent.action == "task_undo":
        return _task_undo(utterance)

    # Every other task action names an existing task.
    if not intent.target:
        return _refuse("Which task do you mean?")
    if answering:
        task = database.get_task(choice[0])
        if task is None or task["archived_at"] is not None:
            return _refuse(f"{choice[1]} is no longer active.")
        row, problem = (task["id"], task["text"], task["recurrence"]), None
    else:
        row, problem = _one_task(intent.target, intent.action, today)
    if problem:
        return problem
    task_id, title, recurrence = row
    check = _task_resolves_to(task_id, title, today)
    plan = dict(day=today.isoformat())
    track = _track_of_task(task_id)
    if track is not None:
        if intent.action == "task_rename":
            return _refuse(f"That title comes from your {track['name']} track; say 'switch {track['name']} to ...'.")
        if intent.action == "task_archive" and _cancel_scope(utterance, recurrence, title) != "skip":
            return _refuse(f"That's your {track['name']} track; say 'remove the {track['name']} track'.")
        if intent.action == "task_repeat_edit" and _STOP_REPEATING.search(utterance):
            return _refuse(f"That's your {track['name']} track; say 'remove the {track['name']} track'.")
    if intent.action == "task_rename":
        return _task_rename(intent, utterance, heard, row, check, plan)
    if intent.action == "task_move":
        return _task_move(intent, utterance, heard, row, check, plan, today)
    if intent.action == "task_repeat_edit":
        return _task_repeat_edit(intent, utterance, row, check, plan)
    # Only today can be written by voice, so another day is refused, never moved to today.
    if not _only_today(intent, utterance, title):
        return _refuse("I can only do that for today by voice. Use the Tasks tab for another day.")
    if intent.action == "task_complete":
        # The task's own words are taken out first, so a title such as "Call when
        # home" is not read as a hypothetical.
        bare = re.sub(re.escape(intent.target), " it ", utterance, flags=re.I)
        if not _affirmative(bare):
            return _refuse(f"I was not sure you finished {title}. Say it as a plain statement, "
                           f"like 'I finished {title}'.")
        if not _says_action("task_complete", utterance, intent.target, title):
            return _refuse(f"I was not sure you finished {title}. Say it like 'I finished {title}' "
                           f"or 'mark {title} done'.")
        return Verdict("act", gate=IntentGate("task_complete", "task_complete", check,
                                              target_id=task_id, plan=plan, clean_call={"task": title}))
    if not answering and not _says_action(intent.action, utterance, intent.target):
        return _refuse(f"I was not sure you wanted to stop or skip {title}. Say it like "
                       f"'skip {title} today' or 'stop {title} for good'.")
    scope = _cancel_scope(utterance, recurrence, title)
    if scope == "ask":
        return Verdict("ask", f"Nothing was changed. {title} is a daily task. Skip today or stop it for good?",
                       choice=(task_id, title))
    if scope == "skip":
        return Verdict("act", gate=IntentGate("task_skip_today", "task_skip_today", check,
                                              target_id=task_id, plan=plan, clean_call={"task": title}))
    return Verdict("act", gate=IntentGate("archive_task", "task_archive", check,
                                              target_id=task_id, plan=plan, clean_call={"task": title}))


def _tier_checked(verdict, tier):
    """A code read answer still meets the tool's permission floor."""
    gate = verdict.gate
    if gate is not None and gate.tool in registry and not permits(registry.get(gate.tool), tier):
        return _refuse("You don't have permission for that.")
    return verdict


def _track_of_task(task_id):
    """The track a task belongs to (name, kind), or None."""
    task = database.get_task(task_id)
    if not task or not task.get("track_id"):
        return None
    import tracks
    return tracks.track_info(task)


_FINISHED = re.compile(r"^i (?:just )?finished (?:reading )?(?P<title>.+)$", re.I)


def _passive_finish(intent, utterance, today):
    """"I finished <title>" names a book being read that no task matches."""
    found = _FINISHED.match(track_intent._text(utterance))
    if not found:
        return False
    day = (today or date.fromisoformat(database.task_day())).isoformat()
    if task_matching.choose(found["title"], database.task_candidates(day)).kind != "none":
        return False
    import tracks
    with tracks._reader() as conn:
        return tracks.match_book(conn, found["title"], statuses=("reading",)).kind == "one"


# ── Undo, rename, move and repeat edits (migration 052) ──

_VAGUE_CANCEL = re.compile(r"\b(?:cancel|stop|scratch|forget)\b", re.I)
_UNDO_WORDS = re.compile(r"\b(?:undo|put (?:it|that|them) back|take (?:it|that) back|reverse that|revert)\b", re.I)


def _task_undo(utterance):
    """Undo names no task: it is always the newest change, settled by the tool
    from the change log, so the gate binds no target and no arguments."""
    if not _UNDO_WORDS.search(utterance):
        return _refuse("I didn't catch what to undo. Say 'undo that'.")
    return Verdict("act", gate=IntentGate("task_undo", "task_undo", lambda args: args == {},
                                          call={}, clean_call={}))


def _with_value(intent, utterance):
    """The intent with its new value taken out of the words, so the timing check
    (F13) does not read a new day or title as timing he left uncaptured."""
    return Intent(intent.action, intent.target, " ".join(p for p in (intent.timing, intent.new_value) if p),
                  intent.more, intent.new_value)


def _plain_command(utterance, *parts):
    """True when the words are a plain command, not a question, a negation or
    a hypothetical. The task's words and the new value are taken out first, so
    a title such as "Call if it rains" is not read as a hypothetical."""
    bare = utterance
    for part in parts:
        if part:
            bare = re.sub(re.escape(part), " it ", bare, flags=re.I)
    return _affirmative(bare)


_MOVE_WORDS = re.compile(r"\b(?:move|moves|reschedule|push|put|shift|bump)\b", re.I)


_RENAME_WORDS = re.compile(r"\b(?:rename|re name|change (?:the )?(?:name|title)|call it|change)\b", re.I)


def _task_rename(intent, utterance, heard, row, check, plan):
    task_id, title, _recurrence = row
    new = " ".join(intent.new_value.split()).strip(" .!?,\"“”")
    if not new:
        return _refuse(f"What should {title} be called?")
    if _words(new) not in heard or not _RENAME_WORDS.search(utterance):
        return _refuse(f"I didn't catch the new name. Say it like 'rename {title} to call the credit union'.")
    if not _plain_command(utterance, intent.target, intent.new_value):
        return _refuse(f"I was not sure you wanted to rename {title}. Say it like 'rename {title} to ...'.")
    if len(new) > 200:
        return _refuse("That name is too long.")
    stray = _uncaptured_timing(_with_value(intent, utterance), utterance)
    if stray:
        return _refuse(f"I can't set '{stray}' by voice. Did you mean it as part of the name? "
                       f"Say just the new name.")
    from lists_tasks import written_form
    new = written_form(new)
    if new == title:
        return _refuse(f"It's already called {title}.")

    def args_ok(args):
        return check(args) and task_scheduling.same_title(str(args.get("new_title", "")), new)
    return Verdict("act", gate=IntentGate("task_rename", "task_rename", args_ok, target_id=task_id,
                                          plan=dict(plan, title=new),
                                          clean_call={"task": title, "new_title": new}))


_BACKLOG = re.compile(r"^(?:to )?(?:the |my )?backlog$", re.I)


def resolve_move_day(phrase, today):
    """("day", date), ("backlog", None) or ("ask", question) for where a move
    goes: today, tomorrow, a weekday, a date, or the backlog."""
    words = " ".join(_words(phrase).split())
    words = re.sub(r"^(?:to|until|for|on)\s+", "", words)
    words = re.sub(r"^(?:the\s+)?(?=\d)", "", words)
    if _BACKLOG.match(words):
        return "backlog", None
    if not words:
        return "ask", "Which day should it move to?"
    words = re.sub(r"^on\s+", "", words)
    resolved = task_scheduling._resolve_first_day(words, today)
    if isinstance(resolved, task_scheduling.SchedulingResult):
        return "ask", resolved.reason
    if resolved is None:
        return "ask", "Which day should it move to? Say it like 'Friday' or 'December 4'."
    if resolved < today:
        return "ask", "That day has passed. Which day should it move to?"
    if (resolved - today).days > 365:
        return "ask", "That is more than a year away. Which day should it move to?"
    return "day", resolved


def day_words(day, today):
    """How a day is said in a reply: today, tomorrow, Friday (this week), or
    Friday, December 4."""
    if day == today:
        return "today"
    if day == today + timedelta(days=1):
        return "tomorrow"
    name = day.strftime("%A")
    if (day - today).days < 7:
        return name
    return f"{name}, {day.strftime('%B')} {day.day}"


def next_scheduled_day(task, after):
    """The first day after `after` a repeating task is due on."""
    for offset in range(1, 8):
        day = after + timedelta(days=offset)
        if database.scheduled_on(task, day.isoformat()):
            return day
    return after + timedelta(days=1)


_WEEKDAY_ONLY = re.compile(r"^(?:to |on )?(?:next |this )?(?P<day>mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|"
                           r"thu(?:r(?:s(?:day)?)?)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)s?$", re.I)


def _weekday_named(phrase):
    """The ISO weekday when the whole phrase is just a weekday name."""
    found = _WEEKDAY_ONLY.match(" ".join(_words(phrase).split()))
    return task_scheduling._day_number(found["day"]) if found else None


def _move_in_week(task, weekday, phrase, check, plan):
    """"Move Run B to Thursday" for a times a week item: its layout row moves
    to that weekday and the weekday joins its days."""
    title, schedule = task["text"], schedules.of(task)
    name = task_scheduling.WEEKDAYS[weekday - 1].capitalize()
    in_layout = _layout_weekdays(task)
    if weekday in schedule["days"] and (in_layout == {weekday} or not in_layout and len(schedule["days"]) == 1):
        return _refuse(f"{title} is already on {name}s.")

    def args_ok(args):
        return check(args) and _weekday_named(str(args.get("to", ""))) == weekday
    return Verdict("act", gate=IntentGate("task_move", "task_move", args_ok, target_id=task["id"],
                                          plan=dict(plan, to="weekday", weekday=weekday),
                                          clean_call={"task": title, "to": phrase}))


def _layout_weekdays(task):
    import sqlite3
    from contextlib import closing
    kind, item_id = ("track", task["track_id"]) if task.get("track_id") else ("task", task["id"])
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        return {row[0] for row in conn.execute(
            "SELECT weekday FROM week_plan WHERE item_kind = ? AND item_id = ?", (kind, item_id))}


def _task_move(intent, utterance, heard, row, check, plan, today):
    task_id, title, recurrence = row
    phrase = intent.new_value or intent.timing
    if not phrase:
        return _refuse(f"Which day should {title} move to?")
    if _words(phrase) not in heard:
        return _refuse("I didn't hear which day. Please say it again.")
    if not _MOVE_WORDS.search(utterance) or not _plain_command(utterance, intent.target, phrase):
        return _refuse(f"I was not sure you wanted to move {title}. Say it like 'move {title} to Friday'.")
    stray = _uncaptured_timing(_with_value(intent, utterance), utterance)
    if stray:
        return _refuse(f"I can't set '{stray}' by voice. Which day should {title} move to?")
    task = database.get_task(task_id)
    if recurrence is not None and schedules.of(task)["kind"] == "per_week":
        weekday = _weekday_named(phrase)
        if weekday is not None:
            return _move_in_week(task, weekday, phrase, check, plan)
    kind, where = resolve_move_day(phrase, today)
    if kind == "ask":
        return _refuse(where)
    if recurrence is not None:
        if kind == "backlog":
            return _refuse(f"{title} repeats, so it can't go to the backlog.")
        if where != today + timedelta(days=1):
            return _refuse(f"{title} repeats, so by voice I can only move it to tomorrow, which skips today. "
                           f"Say 'move {title} to tomorrow', or 'make {title} every Sunday instead' to "
                           f"change its days.")
        if not database.scheduled_on(task, today.isoformat()):
            return _refuse(f"{title} isn't on today's list, so there is nothing to skip.")
        target = {"to": "skip", "next": next_scheduled_day(task, today).isoformat()}
    else:
        if task["status"] != "pending":
            return _refuse(f"{title} is already done.")
        if kind == "backlog":
            if task["scheduled_for"] is None:
                return _refuse(f"{title} is already in the backlog.")
            target = {"to": "backlog"}
        else:
            if task["scheduled_for"] == where.isoformat():
                return _refuse(f"{title} is already on {day_words(where, today)}.")
            target = {"to": where.isoformat()}
    resolved = target["to"]

    def args_ok(args):
        if not check(args):
            return False
        got_kind, got = resolve_move_day(str(args.get("to", "")), today)
        if got_kind == "backlog":
            return resolved == "backlog"
        if got_kind != "day":
            return False
        return got.isoformat() == resolved or (resolved == "skip" and got == today + timedelta(days=1))
    return Verdict("act", gate=IntentGate("task_move", "task_move", args_ok, target_id=task_id,
                                          plan=dict(plan, **target),
                                          clean_call={"task": title, "to": phrase}))


_STOP_REPEATING = re.compile(
    r"\b(?:stop (?:it )?repeating|don't repeat|dont repeat|do not repeat|no longer repeat|not repeat|"
    r"stop the repeat|end the repeat)\b", re.I)


def _task_repeat_edit(intent, utterance, row, check, plan):
    task_id, title, recurrence = row
    if recurrence is None:
        return _refuse(f"{title} doesn't repeat.")
    task = database.get_task(task_id)
    current = database.weekdays_list(task["weekdays"])
    if _STOP_REPEATING.search(utterance):
        stop = True
        weekdays = None
    else:
        stop = False
        phrase = " ".join(p for p in (intent.timing, intent.new_value) if p)
        if not phrase or _words(phrase) not in _words(utterance):
            return _refuse(f"Which days should {title} repeat on?")
        # "make X every other day" or "three times a week": a stored schedule.
        today = date.fromisoformat(plan["day"])
        try:
            scheduled = schedules.phrase(phrase, today)
        except schedules.ScheduleError as exc:
            return _refuse(str(exc))
        if scheduled is not None:
            schedule = scheduled[1]
            if schedules.of(task) == schedule:
                return _refuse(f"{title} already repeats {schedules.label(task).lower()}.")

            def schedule_ok(args):
                return check(args) and args.get("schedule") == schedule and not args.get("stop")
            return Verdict("act", gate=IntentGate("task_repeat_edit", "task_repeat_edit", schedule_ok,
                                                  target_id=task_id,
                                                  plan=dict(plan, stop=False, weekdays=None, schedule=schedule),
                                                  clean_call={"task": title, "schedule": schedule}))
        problem = task_scheduling.repeat_problem(phrase)
        if problem:
            return _refuse(problem)
        stray = _uncaptured_timing(_with_value(intent, utterance), utterance)
        if stray:
            return _refuse(f"I can't set '{stray}' for a task. Which days should {title} repeat on?")
        if task_scheduling._DAILY.search(phrase):
            weekdays = None
        else:
            found = task_scheduling.weekday_repeat(phrase)
            if found is None:
                return _refuse(f"Which days should {title} repeat on? Say it like 'every Sunday'.")
            weekdays = list(found[1]) if len(found[1]) < 7 else None
        if weekdays == current:
            return _refuse(f"{title} already repeats {task_scheduling.repeat_words(current)}.")

    def args_ok(args):
        if not check(args):
            return False
        if stop:
            return args.get("stop") is True and not args.get("weekdays")
        given = args.get("weekdays")
        given = None if not given or len(set(given)) == 7 else sorted(given)
        return not args.get("stop") and given == weekdays
    call = {"task": title, "stop": True} if stop else {"task": title, "weekdays": weekdays or [1, 2, 3, 4, 5, 6, 7]}
    return Verdict("act", gate=IntentGate("task_repeat_edit", "task_repeat_edit", args_ok, target_id=task_id,
                                          plan=dict(plan, stop=stop, weekdays=weekdays), clean_call=call))
