"""Looser wording: what the last turns let a short request mean.

The approved rules are in docs/work/looser-wording-contract.md. The intent step
(task_intent.py) used to see one message and nothing else, so "cancel that"
right after an add had nothing to point at. This module keeps a small memory of
the last two exchanges of each conversation and builds a referent table from
it. The model may pick a line of that table; code checks every pick, and every
request it resolves is turned into the plain command the existing validation
already knows ("move it to Friday" becomes "move Call Alex to Friday"). The
rules that decide whether a change may run are therefore the old ones.

Nothing here is stored in the database. After a restart the memory is empty and
a reference asks which thing he means.
"""

import re
import sqlite3
import time
from collections import deque
from contextlib import closing
from contextvars import ContextVar
from dataclasses import dataclass

import database

CHANGE_WINDOW_S = 600      # how long the newest spoken change stays "that"
NAMED_WINDOW_S = 300       # how long a thing named in the conversation stays "it"
MAX_LINES = 12
MAX_CHARS = 1500

_clock = time.monotonic
_memory = {}               # (device, actor) -> deque of the last two Exchange


@dataclass(frozen=True)
class Ref:
    """One line of the table. key is what the model may return ('p', 'c', 'n1')."""
    key: str
    kind: str              # "pending", "change", "task", "list_item" or "book"
    id: int | None
    title: str
    note: str = ""


@dataclass
class Exchange:
    user: str
    reply: str
    at: float
    tier: str
    flagged: bool = False
    changes: tuple = ()    # ids of the voice or chat changes this turn made
    listed: tuple = ()     # Ref for each thing her reply named, in the order said
    said: tuple = ()       # Ref for each thing his message named
    list_name: str | None = None   # the list this turn added to or read


# What one turn learns as it runs: the newest change id before it started, and
# the list a list tool touched. A dict, so a tool running on an executor thread
# (which gets a copy of the context) writes into the same object.
TURN: ContextVar = ContextVar("looser_turn", default=None)


def begin_turn():
    """Called at the top of a turn. Returns the token for end_turn.

    The turn's changes are the ids its own calls wrote (task_changes.collect),
    never every row above a database wide id: that also caught a change
    another conversation made while this turn ran (review, Nov 30 2026)."""
    import task_changes
    collector = task_changes.collect()
    found = collector.__enter__()
    token = TURN.set({"changes": found, "list_name": None, "flagged": False})
    return token, collector


def end_turn(token):
    token, collector = token
    TURN.reset(token)
    collector.__exit__(None, None, None)


def note_list(name):
    """A list tool says which list this turn used."""
    turn = TURN.get()
    if turn is not None and name:
        turn["list_name"] = name


def note_flagged():
    turn = TURN.get()
    if turn is not None:
        turn["flagged"] = True


def forget(key=None):
    """Drop the memory of one conversation, or of all (tests)."""
    if key is None:
        _memory.clear()
        _staged.clear()
    else:
        _memory.pop(key, None)
        _staged.pop(key, None)


# ── Reading the database, never writing ──

def _rows(sql, args=()):
    try:
        with closing(sqlite3.connect(database.DB_PATH)) as conn:
            return conn.execute(sql, args).fetchall()
    except sqlite3.Error:
        return []


def open_changes(ids):
    """Of the change ids this turn or batch wrote itself, the done, open voice
    or chat ones, in order. A tap in the app (origin app) is never one of them,
    and a failed read is none (never "all of them")."""
    import task_changes
    try:
        return task_changes.open_ids(ids)
    except sqlite3.Error:
        return ()


def open_change(change_id):
    """(id, kind, summary) of a change that is still done and not undone."""
    rows = _rows("SELECT id, kind, summary FROM task_changes WHERE id = ? AND status = 'done' "
                 "AND undone_at IS NULL AND origin IN ('voice', 'chat')", (change_id,))
    return rows[0] if rows else None


def _norm(text):
    return re.sub(r"[^a-z0-9']+", " ", (text or "").casefold()).strip()


def _things():
    """Every active thing a title may name: (kind, id, title)."""
    found = []
    try:
        day = database.task_day()
        for task in database.task_candidates(day):
            found.append(("task", task["id"], task["text"]))
    except Exception:
        pass
    for item_id, text in _rows("SELECT id, text FROM list_items WHERE checked = 0"):
        found.append(("list_item", item_id, text))
    for book_id, title in _rows("SELECT id, title FROM books WHERE status IN ('queued', 'reading', 'on_deck')"):
        found.append(("book", book_id, title))
    return found


def named_in(text, things=None):
    """The things whose whole title appears in `text`, word for word after
    normalizing, in the order they appear. A title inside a longer title that
    also appears there ("Call the bank" inside "Call the bank back") is left to
    the longer one."""
    heard = _norm(text)
    if not heard:
        return ()
    spans = []
    for kind, ident, title in (things if things is not None else _things()):
        wanted = _norm(title)
        if not wanted:
            continue
        for found in re.finditer(rf"(?<![a-z0-9']){re.escape(wanted)}(?![a-z0-9'])", heard):
            spans.append((found.start(), found.end(), kind, ident, title))
    spans.sort(key=lambda span: (span[0], -(span[1] - span[0])))
    kept, seen, covered = [], set(), -1
    for start, end, kind, ident, title in spans:
        if start < covered or (kind, ident) in seen:
            continue
        covered = end
        seen.add((kind, ident))
        kept.append(Ref("", kind, ident, title))
    return tuple(kept)


# ── Memory ──

def remember(key, user_text, reply, tier, *, flagged=False, listed=None):
    """Keep this exchange for the next turns of the same conversation. `listed`
    is what a code written reply named, in order, when the caller knows it;
    otherwise the titles are found in the reply text."""
    if key is None:
        return
    if not reply or not reply.strip():
        return
    turn = TURN.get() or {}
    things = _things()
    exchange = Exchange(
        user=user_text or "", reply=reply.strip(), at=_clock(), tier=tier,
        flagged=bool(flagged or turn.get("flagged")),
        changes=open_changes(turn["changes"]) if "changes" in turn else (),
        listed=tuple(listed) if listed is not None else named_in(reply, things),
        said=named_in(user_text, things),
        list_name=turn.get("list_name"))
    _memory.setdefault(key, deque(maxlen=2)).append(exchange)


def exchanges(key, tier, window=CHANGE_WINDOW_S):
    """The remembered exchanges of this conversation and speaker, newest first,
    no older than `window`."""
    now = _clock()
    return [e for e in reversed(_memory.get(key, ())) if e.tier == tier and 0 <= now - e.at <= window]


def last(key, tier, window=NAMED_WINDOW_S):
    found = exchanges(key, tier, window)
    return found[0] if found else None


def list_in_window(key, tier):
    """The list the turn just before used (an add or a read), inside the follow
    up window, else None."""
    newest = last(key, tier)
    return newest.list_name if newest is not None else None


# ── The table ──

def table(key, tier, *, waiting=False):
    """The referent lines for this turn, in order: 'p' when something waits for
    his answer, 'c' for the newest spoken change of the last ten minutes, then
    'n1', 'n2', ... for the things named in the last two exchanges, newest first."""
    lines = []
    recent = exchanges(key, tier)
    newest = recent[0] if recent else None
    if waiting or (newest is not None and newest.reply.rstrip().endswith("?")
                   and _clock() - newest.at <= NAMED_WINDOW_S):
        lines.append(Ref("p", "pending", None, "a question waiting for his answer"))
    change = newest_change(key, tier)
    if change is not None:
        lines.append(Ref("c", "change", change[0], change[2], note=change[1]))
    seen = set()
    count = 0
    for exchange in recent:
        if _clock() - exchange.at > NAMED_WINDOW_S:
            continue
        for ref in exchange.listed + exchange.said:
            if (ref.kind, ref.id) in seen:
                continue
            seen.add((ref.kind, ref.id))
            count += 1
            lines.append(Ref(f"n{count}", ref.kind, ref.id, ref.title))
    return _capped(lines)


def _capped(lines):
    """At most MAX_LINES lines and MAX_CHARS characters; the oldest (last) lines drop first."""
    lines = lines[:MAX_LINES]
    while lines and len(context_text(lines)) > MAX_CHARS:
        lines = lines[:-1]
    return lines


def newest_change(key, tier):
    """(id, kind, summary, exchanges ago) of the newest spoken change this
    conversation made in the last ten minutes that is still open, else None."""
    for ago, exchange in enumerate(exchanges(key, tier)):
        for change_id in reversed(exchange.changes):
            row = open_change(change_id)
            if row is not None:
                return (*row, ago)
    return None


_KIND_WORDS = {"task": "task", "list_item": "list item", "book": "book"}


def context_text(lines, list_name=None):
    """The table as the plain lines the intent call is given."""
    if not lines and not list_name:
        return ""
    out = ["About the conversation so far:"]
    for ref in lines:
        if ref.kind == "pending":
            out.append("p: a question is waiting for his answer")
        elif ref.kind == "change":
            out.append(f"c: the change just made: {ref.title}")
        else:
            out.append(f"{ref.key}: {_KIND_WORDS.get(ref.kind, ref.kind)} '{ref.title}'")
    if list_name:
        out.append(f"The {list_name} list was just used. A bare 'add X' needs place: 'list' for that list, "
                   f"'tasks' for something to do, 'unclear' when you cannot tell.")
    return "\n".join(out)


# ── What the turn is to do with the intent ──

UNREADABLE = "Nothing was changed. I couldn't tell what you meant. Please say it again."


@dataclass
class Outcome:
    """What interpret hands back to the turn. Either a verdict that ends the
    turn (a question, a refusal), or a batch for code to run, or the intent
    and the words for the ordinary validation, rewritten when a reference or
    a loose frame was resolved. by_code is True when code resolved the
    request: the validated call then runs without a model round, so a model
    that cannot see what "it" meant has no call to get wrong."""
    intent: object = None
    utterance: str = ""
    verdict: object = None
    batch: object = None
    by_code: bool = False


def _ti():
    import task_intent
    return task_intent


def _refuse(text):
    return _ti().Verdict("refuse", f"Nothing was changed. {text}")


def _ask(text):
    return _ti().Verdict("ask", text)


PRONOUN_ONLY = re.compile(
    r"^(?:(?:the|that|this) )?(?:it|that|this|them|those|these|one|ones|that one|this one|"
    r"(?:first|second|third|fourth|fifth|sixth|last) (?:one|two|three)?|both|both of them|all|all of them|"
    r"all (?:two|three|four|five|six)|task|thing)$", re.I)


def _is_pronoun(target):
    return not target.strip() or bool(PRONOUN_ONLY.match(_norm(target)))


def check_keys(intent, lines):
    """None when the keys the model returned may be used, else the refusal. A
    key code did not offer this turn, or a key together with a named target
    that is a different thing, is a reply that cannot be trusted."""
    if intent is None or not intent.refers:
        return None
    by_key = {ref.key: ref for ref in lines}
    if any(key not in by_key for key in intent.refers):
        return _ti().Verdict("refuse", UNREADABLE)
    if not _is_pronoun(intent.target):
        named = _norm(intent.target)
        if all(_norm(by_key[key].title) != named for key in intent.refers):
            return _ti().Verdict("refuse", UNREADABLE)
    return None


def _names(titles, joiner="and"):
    titles = list(titles)
    if len(titles) <= 1:
        return "".join(titles)
    return ", ".join(titles[:-1]) + f" {joiner} " + titles[-1]


_COUNT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve")


def count_word(number):
    """Numbers are spoken as words."""
    return _COUNT_WORDS[number] if 0 <= number < len(_COUNT_WORDS) else str(number)


def _permitted(action, tier):
    """The permission floor comes before any lookup, so a speaker below the
    tool's tier learns nothing about which tasks exist."""
    from tools import permits, registry
    tool = _ti().ACTION_TOOL.get(action)
    return tool is None or tool not in registry or permits(registry.get(tool), tier)


NO_PERMISSION = "You don't have permission for that."


# ── Questions code asked, waiting one turn for their answer ──

STAGED_WINDOW_S = 120
_staged = {}               # (device, actor) -> the one staged question


def stage(key, tier, payload):
    """Keep a question code asked for the next turn of this conversation and
    speaker. Called only once the question was delivered in full."""
    if key is not None and payload:
        _staged[key] = dict(payload, at=_clock(), tier=tier)


def take_staged(key, tier):
    """The staged question, if it is fresh and the same speaker answers. Always
    cleared, so an answer is used once and any other turn drops the question."""
    entry = _staged.pop(key, None)
    if entry is None or entry["tier"] != tier or not 0 <= _clock() - entry["at"] <= STAGED_WINDOW_S:
        return None
    return entry


def has_staged(key):
    return key in _staged


# ── References (3.3) ──

_ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3,
             "fifth": 4, "5th": 4, "sixth": 5, "6th": 5, "last": -1}
_ORDINAL = re.compile(
    r"\b(?:the |that |this )?(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last)"
    r"(?: (?:one|task|item|thing))?\b", re.I)
_EVERY = re.compile(r"\b(both|all (?:two|three|four|five|six)|all)(?: of (?:them|those|these))?\b", re.I)
_EVERY_COUNT = {"both": 2, "all two": 2, "all three": 3, "all four": 4, "all five": 5, "all six": 6}
_PRONOUN_PHRASE = re.compile(r"\b(?:that one|this one|those|these|them|that|this|it)\b", re.I)
_MARK = "\x00"

# Every intent action declares itself here (contract 3.9): the kind of thing a
# reference may fill its target with (None: it takes no reference), whether
# several of it may be asked for at once, and its verb family. A test fails
# when an action of task_intent.ACTIONS has no row, so a new action cannot
# slip past these rules. The track, book and category actions read every
# value from his words in track_intent.py, so they take no reference here.
ACTION_RULES = {
    "task_add": (None, True, "add"),
    "task_complete": ("task", True, "complete"),
    "task_archive": ("task", True, "remove"),
    "task_skip_today": ("task", True, "remove"),
    "task_rename": ("task", False, "rename"),
    "task_move": ("task", False, "move"),
    "task_repeat_edit": ("task", False, "repeat"),
    "task_undo": (None, False, "undo"),
    "list_add": (None, True, "add"),
    "list_check": ("list_item", True, "complete"),
    "timer": (None, False, "timer"),
    "reminder": (None, False, "reminder"),
    "track_swap": (None, False, "track"),
    "track_set_item": (None, False, "track"),
    "track_add": (None, False, "track"),
    "track_remove": (None, False, "track"),
    "track_follow": (None, False, "track"),
    "track_link": (None, False, "track"),
    "book_edit": (None, False, "book"),
    "category_edit": (None, False, "book"),
    "recommend": (None, False, "recommend"),
    "recommend_accept": (None, False, "recommend"),
    "pause_set": ("task", False, "pause"),
    "pause_resume": ("task", False, "pause"),
    # Piece B (migration 055): "schedule it", "unschedule that". One at a time;
    # a batch gets the ordinary "one change at a time".
    "place_set": ("task", False, "place"),
    "place_clear": ("task", False, "place"),
    # Amendment 1 (daily steps): "set my step goal to N". Takes no reference
    # (the number and the steps track come from his words and the database)
    # and one at a time.
    "steps_goal_set": (None, False, "steps"),
}
_FITS = {action: (rule[0],) for action, rule in ACTION_RULES.items() if rule[0]}
TAKES_REFERENCE = frozenset(_FITS)


def _listing(key, tier):
    """What the newest reply that listed two or more things named, in the order said."""
    for exchange in exchanges(key, tier, NAMED_WINDOW_S):
        if len(exchange.listed) >= 2:
            return exchange.listed
    return ()


def change_tasks(change_id):
    """(id, title) of the tasks a change row touched and left in place."""
    import json
    rows = _rows("SELECT records FROM task_changes WHERE id = ?", (change_id,))
    if not rows:
        return []
    found = []
    try:
        for record in json.loads(rows[0][0]):
            if record.get("table") == "tasks" and record.get("after"):
                found.append((record["key"]["id"], record["after"].get("text") or ""))
    except (ValueError, KeyError, TypeError):
        return []
    return found


def _candidates(lines, kinds):
    """The things a bare "it" could be, in the table's order: the named lines,
    then the thing the newest change touched."""
    found, seen = [], set()
    for ref in lines:
        if ref.kind in kinds and (ref.kind, ref.id) not in seen:
            seen.add((ref.kind, ref.id))
            found.append(ref)
    change = next((ref for ref in lines if ref.kind == "change"), None)
    if change is not None and "task" in kinds:
        for task_id, title in change_tasks(change.id):
            if ("task", task_id) not in seen and title:
                seen.add(("task", task_id))
                found.append(Ref("c", "task", task_id, title))
    return found


def _resolved(intent, utterance, span, ref):
    """The request with the reference swapped for the title, so every rule
    that follows reads it as if he had said the title."""
    ti = _ti()
    if span is None:
        words = f"{utterance.rstrip(' .!?')} {ref.title}"
    else:
        words = f"{utterance[:span[0]]}{ref.title}{utterance[span[1]:]}"
    return Outcome(intent=ti.Intent(intent.action, ref.title, intent.timing, False, intent.new_value),
                   utterance=" ".join(words.split()), by_code=True)


def _which(intent, utterance, span, options, text):
    """Ask which thing he means. Nothing is written; the answer fills the
    reference of this same request."""
    template = (f"{utterance[:span[0]]}{_MARK}{utterance[span[1]:]}" if span is not None
                else f"{utterance.rstrip(' .!?')} {_MARK}")
    verdict = _ti().Verdict("ask", text, staged={
        "kind": "which", "action": intent.action, "template": template,
        "timing": intent.timing, "new_value": intent.new_value,
        "options": [(ref.kind, ref.id, ref.title) for ref in options]})
    return Outcome(verdict=verdict)


def _todays(kinds):
    """Up to five things to offer when a reference points at nothing."""
    if "task" not in kinds:
        return []
    try:
        return [Ref("", "task", row[0], row[1]) for row in database.tasks_today()][:5]
    except Exception:
        return []


def _ask_nothing_fits(intent, utterance, span, kinds):
    options = _todays(kinds)
    word = "task" if "task" in kinds else "item"
    if not options:
        return Outcome(verdict=_refuse(f"Which {word} do you mean?"))
    return _which(intent, utterance, span, options,
                  f"Which {word}? Today you have {_names(ref.title for ref in options)}.")


def _reference_span(utterance):
    found = _ORDINAL.search(utterance) or _EVERY.search(utterance) or _PRONOUN_PHRASE.search(utterance)
    return found.span() if found else None


def _resolve_reference(intent, utterance, lines, key, tier):
    """A request that needs a target and names none: "move it to Friday",
    "mark the second one done". One fitting thing is the target. An ordinal is
    counted by code against what she last listed. Two different things that
    fit, or nothing, ask once and write nothing."""
    if not _permitted(intent.action, tier):
        return Outcome(verdict=_refuse(NO_PERMISSION))
    kinds = _FITS.get(intent.action, ("task",))
    ordinal = _ORDINAL.search(utterance)
    every = None if ordinal else _EVERY.search(utterance)
    listing = _listing(key, tier) if (ordinal or every) else ()
    if ordinal and listing:
        index = _ORDINALS[ordinal[1].casefold()]
        if index >= len(listing):
            return _which(intent, utterance, ordinal.span(), listing,
                          f"Nothing was changed. I only named {count_word(len(listing))}. Which one do you mean?")
        ref = listing[index]
        if ref.kind in kinds:
            return _resolved(intent, utterance, ordinal.span(), ref)
        return _ask_nothing_fits(intent, utterance, ordinal.span(), kinds)
    if every and listing:
        wanted = _EVERY_COUNT.get(" ".join(every[1].casefold().split()), len(listing))
        fitting = [ref for ref in listing if ref.kind in kinds]
        if wanted != len(listing) or len(fitting) != len(listing):
            return _which(intent, utterance, every.span(), listing,
                          f"Nothing was changed. I named {count_word(len(listing))}, not "
                          f"{count_word(wanted)}. Which do you mean?")
        return _every_of(intent, utterance, every.span(), fitting, key, tier)
    span = _reference_span(utterance)
    candidates = _candidates(lines, kinds)
    by_key = {ref.key: ref for ref in lines}
    picked = [by_key[k] for k in intent.refers if k in by_key and by_key[k].kind in kinds]
    if len(candidates) == 1 and picked and (picked[0].kind, picked[0].id) != (candidates[0].kind,
                                                                             candidates[0].id):
        # The model points somewhere else than the one thing code found.
        candidates = [candidates[0], picked[0]]
    if len(candidates) == 1:
        return _resolved(intent, utterance, span, candidates[0])
    if len(candidates) >= 2:
        options = candidates[:5]
        if len(options) == 2:
            text = f"Do you mean {options[0].title} or {options[1].title}?"
        else:
            text = f"Which one: {_names((ref.title for ref in options), 'or')}?"
        return _which(intent, utterance, span, options, text)
    return _ask_nothing_fits(intent, utterance, span, kinds)


def _every_of(intent, utterance, span, refs, key, tier):
    """"Both" or "all three" of what she listed: a batch of the same action on
    each, under the rules of a request that named them (3.5)."""
    ti = _ti()
    problem = _batch_problem(intent.action, len(refs), tier)
    if problem is not None:
        return Outcome(verdict=problem)
    singles = []
    for ref in refs:
        words = " ".join(f"{utterance[:span[0]]}{ref.title}{utterance[span[1]:]}".split())
        singles.append((ref.title, ti.Intent(intent.action, ref.title, intent.timing, False, intent.new_value),
                        words))
    return _assemble(intent.action, singles, table(key, tier), key, tier)


def _needs_reference(intent, utterance):
    return (intent.action in TAKES_REFERENCE and _is_pronoun(intent.target)
            and _reference_span(utterance) is not None)


# ── "Cancel that", "never mind" (3.4) ──

_VAGUE_CANCEL = re.compile(
    r"^(?:(?:oh|ok|okay|actually|um|uh|wait|no|sorry|hey)\s+)*(?:please\s+)?"
    r"(?:(?:can|could|would|will) you\s+(?:please\s+)?)?(?:just\s+)?"
    r"(?:cancel (?:that|it|this)(?: one)?|never ?mind(?: (?:that|it))?|scratch (?:that|it)|"
    r"forget (?:it|that|about (?:it|that)))"
    r"(?:\s+(?:actually|please|then|for now|anyway|thanks|thank you))*$", re.I)


def is_vague_cancel(utterance):
    return bool(_VAGUE_CANCEL.match(_norm(utterance)))


def _undo_gate(change_id):
    """The existing undo, bound to the change "that" means. The tool refuses if
    it is no longer the newest change."""
    ti = _ti()
    return ti.Verdict("act", gate=ti.IntentGate("task_undo", "task_undo", lambda args: args == {},
                                                call={}, clean_call={}, plan={"change_id": change_id}))


def _cancel_that(utterance, lines, key, tier, waiting):
    """The table of 3.4, first row that applies."""
    ti = _ti()
    if waiting or any(ref.kind == "pending" for ref in lines):
        # Something waited for his answer: this declines it. Nothing runs.
        return Outcome(verdict=ti.Verdict("refuse", "Okay. Nothing was changed."))
    if not _permitted("task_undo", tier) or not _permitted("task_archive", tier):
        return Outcome(verdict=_refuse(NO_PERMISSION))
    change = newest_change(key, tier)
    if change is not None and change[3] == 0:
        return Outcome(verdict=_undo_gate(change[0]), by_code=True)
    named = [ref for ref in lines if ref.kind == "task"]
    span = _PRONOUN_PHRASE.search(utterance)
    span = span.span() if span else None
    command = ti.Intent("task_archive", "")
    if change is not None:
        touched = {task_id for task_id, _title in change_tasks(change[0])}
        other = next((ref for ref in named if ref.id not in touched), None)
        if other is not None:
            text = f"Undo {change[2]}, or stop {other.title}?"
            return Outcome(verdict=ti.Verdict("ask", text, staged={
                "kind": "undo_or_stop", "change_id": change[0], "task": (other.kind, other.id, other.title)}))
        if not named:
            # An older change and nothing else named: ask before taking it back.
            return Outcome(verdict=ti.Verdict("ask", f"Do you want me to undo {change[2]}?", staged={
                "kind": "yesno", "run": "undo", "change_id": change[0]}))
    if len(named) == 1:
        return _resolved(command, _cancel_words(utterance), _cancel_span(utterance), named[0])
    if len(named) >= 2:
        options = named[:5]
        text = (f"Do you mean {options[0].title} or {options[1].title}?" if len(options) == 2
                else f"Which one: {_names((ref.title for ref in options), 'or')}?")
        return _which(command, _cancel_words(utterance), _cancel_span(utterance), options, text)
    return _ask_nothing_fits(command, _cancel_words(utterance), _cancel_span(utterance), ("task",))


def _cancel_words(utterance):
    """Every vague cancel is read as the plain command "cancel that", so the
    cancel rules (a daily task asks skip or stop) apply to the task it meant."""
    return "cancel that"


def _cancel_span(utterance):
    return (7, 11)


# ── Answers to the questions code asked ──

_YES = re.compile(r"^(?:yes|yeah|yep|yup|sure|ok|okay|please do|go ahead|do it|yes please|yes do it|"
                  r"yes go ahead|yeah do it|sure go ahead|that's right|correct)$", re.I)


def is_yes(answer):
    return bool(_YES.match(_norm(answer)))


def _pick(options, answer):
    """The one option the answer names: by ordinal, by its whole title, or by
    the matcher. None when the answer names none or more than one."""
    refs = [Ref("", kind, ident, title) for kind, ident, title in options]
    ordinal = _ORDINAL.search(answer)
    if ordinal:
        index = _ORDINALS[ordinal[1].casefold()]
        return refs[index] if index < len(refs) else None
    said = _norm(answer)
    whole = [ref for ref in refs if _norm(ref.title) and re.search(
        rf"(?<![a-z0-9']){re.escape(_norm(ref.title))}(?![a-z0-9'])", said)]
    if len(whole) == 1:
        return whole[0]
    if len(whole) > 1:
        return None
    import task_matching
    cleaned = re.sub(r"^(?:yeah|yes|um|uh|the|i mean|i meant)\s+|\s+(?:please|one|actually)$", "", said)
    found = task_matching.choose(cleaned, [{"id": ref.id, "text": ref.title} for ref in refs])
    if found.kind == "one":
        return next(ref for ref in refs if ref.id == found.row["id"])
    return None


def _scope_words(answer, title):
    """"For good" or "today" he added to an answer are kept with the command."""
    ti = _ti()
    rest = re.sub(re.escape(title), " ", answer, flags=re.I)
    return [found[0] for found in (ti._STOP_FOR_GOOD.search(rest), ti._TODAY.search(rest)) if found]


def answer_staged(entry, answer, *, key, tier):
    """An Outcome when the message answers the question code staged last turn,
    else None and the turn is read as an ordinary one. The question is already
    cleared either way."""
    ti = _ti()
    kind = entry["kind"]
    if kind == "which":
        options = entry["options"]
        if _EVERY.search(answer) and not _ORDINAL.search(answer):
            refs = [Ref("", k, i, t) for k, i, t in options]
            wanted = _EVERY_COUNT.get(" ".join(_EVERY.search(answer)[1].casefold().split()), len(refs))
            if wanted != len(refs):
                return Outcome(verdict=_refuse(f"I named {count_word(len(refs))}, not {count_word(wanted)}."))
            intent = ti.Intent(entry["action"], "", entry["timing"], False, entry["new_value"])
            start = entry["template"].index(_MARK)
            return _every_of(intent, entry["template"], (start, start + 1), refs, key, tier)
        ref = _pick(options, answer)
        if ref is None:
            return None
        words = " ".join([entry["template"].replace(_MARK, ref.title), *_scope_words(answer, ref.title)])
        return Outcome(intent=ti.Intent(entry["action"], ref.title, entry["timing"], False, entry["new_value"]),
                       utterance=" ".join(words.split()), by_code=True)
    if kind == "undo_or_stop":
        task = Ref("", *entry["task"])
        said = _norm(answer)
        names_task = bool(re.search(rf"(?<![a-z0-9']){re.escape(_norm(task.title))}(?![a-z0-9'])", said))
        wants_undo = bool(re.search(r"\b(?:undo|first|former)\b", said))
        wants_stop = names_task or bool(re.search(r"\b(?:stop|second|latter|last)\b", said))
        if wants_undo == wants_stop:
            return None
        if wants_undo:
            return Outcome(verdict=_undo_gate(entry["change_id"]), by_code=True)
        return Outcome(intent=ti.Intent("task_archive", task.title), utterance=f"stop {task.title}", by_code=True)
    if kind == "place":
        # "To the grocery list or your tasks?" Only an answer that names one
        # of the two runs anything.
        said, name = _norm(answer), entry["list"]
        to_list = bool(re.search(rf"\b(?:list|{re.escape(_norm(name))}|first|former)\b", said))
        to_tasks = bool(re.search(r"\b(?:tasks?|to do|todo|second|latter)\b", said))
        if to_list == to_tasks:
            return None
        if to_list:
            return _to_list(entry["target"], name)
        timing = entry.get("timing", "")
        return Outcome(intent=ti.Intent("task_add", entry["target"], timing),
                       utterance=" ".join(f"add {entry['target']} {timing}".split()), by_code=True)
    if kind == "timing":
        # "Both every day, or just Stretching?"
        said, targets = _norm(answer), entry["targets"]
        for_all = bool(_EVERY_ITEM.search(said))
        for_last = bool(re.search(r"\b(?:just|only)\b", said)) or _norm(targets[-1]) in said
        if for_all == for_last:
            return None
        singles = []
        for index, target in enumerate(targets):
            timing = entry["timing"] if (for_all or index == len(targets) - 1) else ""
            singles.append((target, ti.Intent(entry["action"], target, timing),
                            " ".join(f"{entry['prefix']} {target} {timing}".split())))
        return _assemble(entry["action"], singles, table(key, tier), key, tier)
    if kind == "book_add":
        return _book_add(entry, tier) if is_yes(answer) else None
    if kind == "yesno":
        if not is_yes(answer):
            return None
        if entry.get("run") == "undo":
            return Outcome(verdict=_undo_gate(entry["change_id"]), by_code=True)
        return Outcome(intent=ti.Intent(entry["action"], entry["target"], entry.get("timing", ""), False,
                                        entry.get("new_value", "")),
                       utterance=entry["utterance"], by_code=True)
    return None


# ── Several items in one request (3.5) ──

BATCHABLE = tuple(action for action, rule in ACTION_RULES.items() if rule[1])
MAX_ITEMS = 6
ONE_CHANGE = "Please ask for one change at a time."
ONE_PAUSE = "I can pause one thing at a time. Which one first?"
TOO_MANY = "That's more than six at once. Give me up to six."
NOT_SAVED = "Nothing was changed. I couldn't save that. Please try again."
_SEPARATORS = frozenset({"and", "plus", "then", "also"})
COULD_NOT_CONFIRM = "I could not confirm the result of that action."


@dataclass
class Batch:
    """A request for several things, each validated on its own. runs are the
    ones that will be written; notes and refusals are said after them."""
    action: str
    runs: list                 # (title, gate) in the order said
    notes: list                # nothing to do: already there, already done, said twice
    refusals: list             # not done, and why
    question: object = None    # a Verdict asked after the results, about one item
    # Steps that can only be validated once the runs are written (place a book
    # that was just added): (title, Intent, words), each validated and run in turn.
    then: tuple = ()
    summary: str = ""          # how the one change row is named, when the default does not fit


def _batch_problem(action, count, tier):
    if action in ("pause_set", "pause_resume"):
        return _refuse(ONE_PAUSE)
    if action not in BATCHABLE:
        return _refuse(ONE_CHANGE)
    if count > MAX_ITEMS:
        return _refuse(TOO_MANY)
    if not _permitted(action, tier):
        return _refuse(NO_PERMISSION)
    return None


def _written(text):
    from lists_tasks import written_form
    return written_form(text)


def _strip_nothing(text):
    return re.sub(r"^Nothing was changed\.\s*", "", text or "").strip()


def ensure_call(verdict, intent, utterance):
    """A validated list add has no call of its own (the model's call was
    checked against the words instead). When code runs it, the call is built
    from the same words."""
    gate = getattr(verdict, "gate", None)
    if (verdict.kind == "act" and gate is not None and gate.tool == "list_add"
            and gate.clean_call is None and gate.call is None):
        gate.clean_call = _ti().list_add_call(intent, utterance)
    return verdict


def _on_list(item, list_name):
    """True when the item is already on that list, unchecked."""
    list_id = database.find_list(list_name)
    if list_id is None:
        return False
    return bool(_rows("SELECT 1 FROM list_items WHERE list_id = ? AND checked = 0 AND lower(text) = lower(?)",
                      (list_id, _written(item))))


def _single(intent, utterance, lines, key, tier):
    """One request through the looser frames (3.7), then the ordinary
    validation. Returns (verdict, intent, words) as validated."""
    ti = _ti()
    outcome = loosen(intent, utterance, tier)
    if outcome.verdict is not None:
        return outcome.verdict, outcome.intent or intent, outcome.utterance or utterance
    verdict = ti.validate(outcome.intent, outcome.utterance, tier=tier)
    return ensure_call(verdict, outcome.intent, outcome.utterance), outcome.intent, outcome.utterance


# ── Looser sentence frames, and the yes or no question (3.7) ──
# The old validation holds the words around a task to a fixed frame and refuses
# anything else with "Say it like ...". Nothing here loosens that validation.
# When it refuses a request whose task and action are still clear, the request
# is rewritten as the plain command the frame knows, and that command is
# validated like any other. Words that cast doubt are never rewritten away.

_DOUBT = re.compile(
    r"\b(?:almost|nearly|half|halfway|partly|barely|kind of|sort of|started|starting|trying|tried|"
    r"about to|going to|gonna|need to|want to|have to|supposed to|should|might|maybe)\b", re.I)
_REMOVE_KNOWN = re.compile(r"\b(cancel|stop|archive|delete|remove|skip|drop|scrap|quit|forget)\b", re.I)
_FOR_GOOD = re.compile(r"\b(?:for good|forever|permanently|anymore|any more|no longer)\b", re.I)
_TODAY_WORDS = re.compile(r"\b(?:today|tonight|this (?:morning|afternoon|evening))\b", re.I)
_BECAUSE = re.compile(r"\b(?:because|since|so that|so)\b.*$", re.I)
_ADD_VERB = re.compile(r"\b(?:add|create|put)\b", re.I)
_KIND = re.compile(r"\b(?:as )?(?:a |an )?(?:(daily) |new )?tasks?\b(?: to| for)?", re.I)
_WHERE_ANY = re.compile(r"\b(?:to|on|onto) (?:my|the) (?:tasks|task list|to do list|todo list|list)\b", re.I)
_POLITE = re.compile(r"\b(?:please|(?:can|could|would|will) you)\b", re.I)


def loosen(intent, utterance, tier):
    """The request as the plain command the validation knows, when it was
    refused only for its wording; a yes or no question when the reading is
    clear but code cannot back the verb; otherwise the request as it was."""
    same = Outcome(intent=intent, utterance=utterance)
    if intent is None or not intent.target:
        return same
    try:
        if intent.action == "task_add":
            return _loosen_add(intent, utterance, tier) or same
        if intent.action in ("task_archive", "task_skip_today", "task_complete"):
            return _loosen_task(intent, utterance, tier) or same
    except Exception as exc:
        # The looser reading only helps. If it fails, the old rules decide.
        print(f"Looser reading failed: {type(exc).__name__}", flush=True)
    return same


def _stands(verdict):
    """The old validation already acts on it, asks its own question, or calls it no change."""
    return verdict.kind in ("act", "none") or (verdict.kind == "ask" and bool(verdict.choice or verdict.staged))


_NEW_REMOVE_BEFORE = re.compile(
    r"(?:please )?(?:(?:can|could|would|will) you (?:please )?)?(?:just )?"
    r"(?:take off|get rid of|knock off|scratch|nix|toss)(?: (?:the|my|that|this))?")
_SPLIT_REMOVE_BEFORE = re.compile(
    r"(?:please )?(?:(?:can|could|would|will) you (?:please )?)?(?:just )?(?:take|knock)(?: (?:the|my|that|this))?")
_OFF_WORDS = frozenset({"off", "of", "the", "my", "list", "lists", "tasks", "task", "to", "do", "todo", "from"})
# Any form of a verb of either family, wherever it stands. When one is present
# and the frame around the task is not the plain one, the old refusal stands:
# "my friend finished reading" is not a report that reading is done.
_ANY_FAMILY = re.compile(
    r"\b(?:mark|complet|finish|check|cross|tick|done|did|took|called|paid|got|bought|sent|submitted|wrapped|"
    r"handled|cancel|stop|archiv|delet|remov|skip|drop|scrap|quit|forg[eo]t|scratch|nix|toss|"
    r"get rid|got rid|knock|take)\w*", re.I)


def _stray(words, allowed):
    """The words that are neither allowed filler nor a single stray letter."""
    return [word for word in words.split() if len(word) > 1 and word not in allowed]


def _loosen_task(intent, utterance, tier):
    """A complete, skip or stop request the old frame refused. The verb must
    still be the action said about the task: the words before the task are the
    plain command or report the frame knows (or one of the new remove verbs),
    and only the words after it are looser, by a stray letter or a reason."""
    from datetime import date
    ti = _ti()
    if not _permitted(intent.action, tier) or _stands(ti.validate(intent, utterance, tier=tier)):
        return None
    text = " ".join(utterance.split()).strip(" .!?,")
    target = intent.target
    if ti._words(target) not in ti._words(text):
        said = ti._said_target(intent, text)
        if said is None:
            return None
        target = said.target
    row, problem = ti._one_task(target, intent.action, date.fromisoformat(database.task_day()))
    if problem is not None:
        return None
    _task_id, title, recurrence = row
    # Another day is read from all his words but the stored title, so a day the
    # model folded into the target ("... tomorrow") is still seen.
    without_title = re.sub(re.escape(title), " ", text, flags=re.I)
    if ti._OTHER_DAY.search(without_title):
        return None
    if intent.timing and not ti._TODAY_ONLY.match(" ".join(intent.timing.split()).strip(" .!,")):
        return None
    around = ti._around_target(text, target)
    if around is None:
        return None
    before, after = around
    reason = _BECAUSE.search(after)
    if reason:
        after = after[:reason.start()].strip()                # a reason after it changes nothing
    main = f"{before} it {after}"
    if not ti._affirmative(main) or _DOUBT.search(main):
        return None                                           # doubt refuses, as it always did
    scope = (" for good" if _FOR_GOOD.search(after) else "") + (" today" if _TODAY_WORDS.search(after) else "")
    backed = False
    if intent.action == "task_complete":
        command = f"i finished {title}"
        backed = (bool(ti._COMPLETE_BEFORE.fullmatch(before)) and not _stray(after, ti._COMPLETE_AFTER_WORDS)
                  and ti._verb_fits_task(before, title))
    else:
        known = _REMOVE_KNOWN.search(before)
        if ti._REMOVE_BEFORE.fullmatch(before):
            # A verb the cancel rules know keeps its own meaning (a bare stop stops).
            word = known[1].casefold() if known else "stop"
            backed = not _stray(after, ti._REMOVE_AFTER_WORDS)
        else:
            # A new remove verb is a bare cancel: a daily task asks skip or stop.
            word = "cancel"
            if _NEW_REMOVE_BEFORE.fullmatch(before):
                backed = not _stray(after, ti._REMOVE_AFTER_WORDS | _OFF_WORDS)
            elif _SPLIT_REMOVE_BEFORE.fullmatch(before) and after.split()[:1] == ["off"]:
                backed = not _stray(after, ti._REMOVE_AFTER_WORDS | _OFF_WORDS)
        command = f"skip {title} today" if intent.action == "task_skip_today" else f"{word} {title}{scope}"
    plain = ti.Intent(intent.action, title)
    check = ti.validate(plain, command, tier=tier)
    if backed:
        return Outcome(intent=plain, utterance=command, by_code=True) if _stands(check) else None
    if _ANY_FAMILY.search(main):
        return None                            # a verb of the family in some other frame: the old refusal
    if check.kind == "ask" and check.choice:
        return Outcome(verdict=check)          # a daily task: skip or stop is the question to ask
    if check.kind != "act":
        return None
    # One clear change on one task, no doubt word, and a verb code cannot
    # back: name the exact change and ask. Nothing is written until a yes.
    tool = check.gate.tool
    if tool == "task_complete":
        asked = f"mark {title} done"
    elif tool == "task_skip_today":
        asked = f"skip {title} today"
    else:
        asked = f"stop {title} for good" if recurrence else f"remove {title}"
    return Outcome(verdict=ti.Verdict("ask", f"Do you want me to {asked}?", staged={
        "kind": "yesno", "action": intent.action, "target": title, "utterance": command}))


def _loosen_add(intent, utterance, tier):
    ti = _ti()
    if not _permitted("task_add", tier) or _stands(ti.validate(intent, utterance, tier=tier)):
        return None
    text, target, timing = _norm(utterance), _norm(intent.target), _norm(intent.timing)
    if not target or target not in text:
        return None
    before, after = text.split(target, 1)
    reason = _BECAUSE.search(after)
    if reason:
        after = after[:reason.start()]            # words after "because" or "so" are not the task
    rest = f"{before} {after}"
    if timing:
        if timing not in rest:
            return None
        rest = rest.replace(timing, " ", 1)
    if ti._NEGATION.search(rest) or re.search(r"\b(?:if|when|whether|maybe|might)\b", rest):
        return None
    if not _ADD_VERB.search(rest):
        return None                               # only an explicit add, create or put
    rest = _WHERE_ANY.sub(" ", rest)
    daily = False
    kind = _KIND.search(rest)
    while kind:
        daily = daily or bool(kind[1])
        rest = f"{rest[:kind.start()]} {rest[kind.end():]}"
        kind = _KIND.search(rest)
    rest = _ADD_VERB.sub(" ", _POLITE.sub(" ", rest))
    if [word for word in rest.split() if len(word) > 1 and word not in ("an", "the", "my")]:
        return None                               # an unexplained word: the old "whole task" question stands
    said_timing = intent.timing.strip() or ("every day" if daily else "")
    command = " ".join(f"add {intent.target.strip()} {said_timing}".split())
    if _norm(command) == text:
        return None
    return Outcome(intent=ti.Intent("task_add", intent.target.strip(), said_timing), utterance=command,
                   by_code=True)


def _loosened(outcome, tier):
    """An outcome headed for the ordinary validation, through the looser frames first."""
    again = loosen(outcome.intent, outcome.utterance, tier)
    if again.verdict is not None:
        return again
    if again.by_code:
        return again
    return outcome


def _assemble(action, singles, lines, key, tier):
    """Validate every item on its own before anything runs. singles is
    [(target as said, Intent, the words of that one request)]."""
    ti = _ti()
    seen, runs, notes, refusals, question = set(), [], [], [], None
    for target, intent, words in singles:
        said = _norm(target)
        if said in seen:
            notes.append(f"{_written(target)} was in there twice.")
            continue
        seen.add(said)
        verdict, intent, words = _single(intent, words, lines, key, tier)
        if verdict.kind == "act":
            gate = verdict.gate
            call = gate.clean_call if gate.clean_call is not None else gate.call
            if call is None:
                refusals.append(f"I couldn't do {target} with the others. Ask for it on its own.")
            elif gate.tool == "list_add" and _on_list(call["item"], call["list_name"]):
                notes.append(f"{_written(call['item'])} is already on the {call['list_name']} list.")
            else:
                runs.append((_written(call.get("task") or call.get("item") or target), gate))
        elif verdict.kind == "ask" and question is None and (verdict.choice or verdict.staged):
            question = verdict
        elif verdict.kind in ("refuse", "ask"):
            text = _strip_nothing(verdict.text)
            if verdict.kind == "ask":
                refusals.append(f"Ask me about {target} on its own.")
            elif re.search(r"\balready\b", text):
                notes.append(text)
            else:
                refusals.append(text)
        else:
            refusals.append(f"I didn't catch {target} as a change.")
    if not runs:
        # Nothing will be written, so the reply opens by saying so.
        parts = notes + refusals + ([_strip_nothing(question.text)] if question is not None else [])
        text = "Nothing was changed. " + " ".join(parts)
        if question is not None:
            return Outcome(verdict=ti.Verdict("ask", text, choice=question.choice, staged=question.staged))
        return Outcome(verdict=ti.Verdict("refuse", text))
    return Outcome(batch=Batch(action, runs, notes, refusals, question), by_code=True)


def _split(items, utterance):
    """(prefix, suffix) around the items when each target is its own run of
    his words, in the order said, with nothing between two of them but a
    separator. None otherwise."""
    heard = _norm(utterance)
    cursor, spans = 0, []
    for target in items:
        wanted = _norm(target)
        found = re.search(rf"(?<![a-z0-9']){re.escape(wanted)}(?![a-z0-9'])", heard[cursor:]) if wanted else None
        if found is None:
            return None
        spans.append((cursor + found.start(), cursor + found.end()))
        cursor += found.end()
    for (_start, end), (start, _end) in zip(spans, spans[1:]):
        if not set(heard[end:start].split()) <= _SEPARATORS:
            return None
    return heard[:spans[0][0]].strip(), heard[spans[-1][1]:].strip()


_LEAD_CONTINUATION = re.compile(
    r"^((?:please\s+)?(?:(?:can|could|would|will) you\s+(?:please\s+)?)?)(?:also|and|then|plus)\s+", re.I)
_TAIL_CONTINUATION = re.compile(r"[\s,]+(?:too|as well|also)(?=[\s.!?]*$)", re.I)
_EVERY_ITEM = re.compile(r"\b(?:both|all|each)(?: of them)?\b", re.I)


def strip_continuation(utterance):
    """(the request without a continuation word that opens or closes it,
    whether there was one). "Also add eggs" is one request, not a second one."""
    text = " ".join((utterance or "").split())
    lead = _LEAD_CONTINUATION.match(text)
    if lead:
        text = lead[1] + text[lead.end():]
    tail = _TAIL_CONTINUATION.search(text)
    if tail:
        text = text[:tail.start()] + text[tail.end():]
    another = bool(re.search(r"\banother\b", text, re.I))
    return text.strip(), bool(lead or tail or another)


def _batch(intent, utterance, lines, key, tier, continued):
    """A request the model split into several items of one action."""
    ti = _ti()
    items = [item for item in intent.items if item[0]]
    action = intent.action
    problem = _batch_problem(action, len(items), tier)
    if problem is not None:
        return Outcome(verdict=problem)
    split = _split([item[0] for item in items], utterance)
    if split is None:
        # The items are not plain runs of his words in order: not one request
        # for several of a kind, so the old rule stands.
        return Outcome(verdict=_refuse(ONE_CHANGE))
    prefix, suffix = split
    timings = [item[1] for item in items]
    shared = _norm(intent.timing) or (_norm(timings[-1]) if not any(timings[:-1]) else "")
    if action == "task_add" and shared:
        if shared in prefix:
            # "every day, add reading and stretching": the timing leads, so it covers all.
            prefix = " ".join(prefix.replace(shared, " ").split())
            suffix = f"{suffix} {shared}".strip()
        elif shared in suffix and not _EVERY_ITEM.search(suffix):
            # After the last item alone it could be for that one or for all.
            last = _written(items[-1][0])
            word = "Both" if len(items) == 2 else "All"
            return Outcome(verdict=ti.Verdict("ask", f"{word} {shared}, or just {last}?", staged={
                "kind": "timing", "action": action, "prefix": prefix, "suffix": suffix, "timing": shared,
                "targets": [item[0] for item in items]}))
        suffix = " ".join(_EVERY_ITEM.sub(" ", suffix).split())
        timings = [shared] * len(items)
    places = _batch_places(intent, items, utterance, key, tier, continued) if action in ("task_add",
                                                                                         "list_add") else None
    question = None
    if places is not None:
        list_name, where = places
        clear = {place for place in where if place != "unclear"}
        if len(clear) > 1:
            return Outcome(verdict=_refuse(ONE_CHANGE))       # a list item and a task: mixed actions
        if "unclear" in where:
            at = where.index("unclear")
            target = items[at][0]
            question = ti.Verdict("ask", f"{_written(target)}: to the {list_name} list or your tasks?", staged={
                "kind": "place", "target": target, "list": list_name, "timing": timings[at]})
            items = [item for item, place in zip(items, where) if place != "unclear"]
            timings = [timing for timing, place in zip(timings, where) if place != "unclear"]
        if clear == {"list"}:
            action, suffix = "list_add", f"to my {list_name} list"
        elif clear == {"tasks"}:
            action = "task_add"
        if not items:
            return Outcome(verdict=question)
    singles = [(item[0], ti.Intent(action, item[0], timing),
                " ".join(f"{prefix} {item[0]} {suffix}".split()))
               for item, timing in zip(items, timings)]
    outcome = _assemble(action, singles, lines, key, tier)
    if question is not None:
        if outcome.batch is not None and outcome.batch.question is None:
            outcome.batch.question = question
        elif outcome.batch is None:
            text = f"{outcome.verdict.text} {question.text}"
            return Outcome(verdict=ti.Verdict("ask", text, staged=question.staged))
    return outcome


COULD_NOT = "{} was not changed."


def finish_batch(batch, results, written):
    """The reply for a batch that ran, built only from each item's own result.
    An item is named as changed only when its tool said so. The rows written
    are joined into one change, so one undo takes back the whole batch.

    written is the list of change ids the batch's own calls wrote
    (task_changes.collect), so nothing another conversation wrote meanwhile is
    taken back or joined in. The batch and its one undo record stand together:
    when the joined record cannot be written, the items are taken back."""
    import task_changes
    done, failed, hard = [], [], False
    own = {}                                  # title -> the change ids its call wrote, when known
    for (title, gate), result in zip(batch.runs, results):
        output = result.get("output")
        if not result.get("is_error") and isinstance(output, str) and output.strip():
            done.append((title, gate, output.strip()))
            if result.get("changes") is not None:
                own[title] = list(result["changes"])
        else:
            hard = hard or output == COULD_NOT_CONFIRM or "cancelled" in str(output)
            failed.append(title)
    for title, _gate in batch.runs[len(results):]:
        failed.append(title)                  # no result at all: named as not done

    def what_stands():
        # After a take back that stopped part way, an item is named as done
        # only while a change its own call wrote is still open (second review,
        # Nov 30 2026); the ones taken back are named as not changed.
        still = set(open_changes(written))
        for entry in list(done):
            ids_of = own.get(entry[0])
            if ids_of is not None and not still.intersection(ids_of):
                done.remove(entry)
                failed.append(entry[0])

    ids = list(open_changes(written))
    if hard:
        # A write failed where the others went through: all or none, so take
        # the others back. If that cannot be done, say exactly what stands.
        if _take_back(ids):
            return NOT_SAVED
        what_stands()
        ids = list(open_changes(written))
    if len(ids) >= 2:
        merged = None
        try:
            merged = task_changes.merge(ids, "batch", batch.summary or _batch_summary(done))
        except Exception as exc:
            print(f"Batch changes not merged: {type(exc).__name__}", flush=True)
        if merged is None:
            # Without its one undo record, "undo that" would take back only the
            # last item: the batch goes back whole instead, when it can.
            if _take_back(list(open_changes(written))):
                return NOT_SAVED
            what_stands()
    parts = [_done_sentence(done)] if done else []
    parts += batch.notes
    parts += [COULD_NOT.format(title) for title in failed]
    parts += batch.refusals
    if batch.question is not None:
        parts.append(_strip_nothing(batch.question.text))
    text = " ".join(part for part in parts if part)
    return text if done else f"Nothing was changed. {text}".strip()


def _take_back(ids):
    """Undo the rows a failed batch wrote, newest first. True when none is left."""
    import task_changes
    for change_id in sorted(ids, reverse=True):
        try:
            task_changes.undo(change_id, newest_only=False)
        except Exception as exc:
            print(f"Batch row not taken back: {type(exc).__name__}", flush=True)
            return False
    return True


def _list_groups(done):
    groups = {}
    for title, gate, _output in done:
        call = gate.clean_call if gate.clean_call is not None else gate.call
        groups.setdefault(call.get("list_name", "grocery"), []).append(title)
    return groups


def _done_sentence(done):
    """What ran, in one sentence. One item keeps the tool's own sentence."""
    if len(done) == 1:
        return done[0][2]
    titles = [title for title, _gate, _output in done]
    tool = done[0][1].tool
    if tool == "list_add":
        return " ".join(f"Added {_names(names)} to the {name} list." for name, names in _list_groups(done).items())
    if tool == "task_add":
        plans = [gate.plan for _title, gate, _output in done]
        if all(plan.get("recurrence") for plan in plans):
            plain = not any(plan.get("weekdays") or plan.get("schedule") for plan in plans)
            kind = "daily tasks" if plain else "repeating tasks"
        else:
            kind = "tasks"
        return f"Added {count_word(len(done))} {kind}: {_names(titles)}."
    if tool == "task_complete":
        return f"Marked {_names(titles)} done."
    if tool == "task_skip_today":
        return f"Skipped {_names(titles)} for today."
    if tool == "list_check":
        return f"Checked off {_names(titles)}."
    if tool == "archive_task":
        return f"Stopped tracking: {_names(titles)}."
    # Any other tool: each step's own sentence, in order.
    return " ".join(output for _title, _gate, output in done)


def _batch_summary(done):
    """How the batch is named in "Undid ..."."""
    titles = [title for title, _gate, _output in done]
    tool = done[0][1].tool if done else ""
    if tool == "list_add":
        return " and ".join(f"adding {_names(names)} to the {name} list" for name, names in _list_groups(done).items())
    if tool == "task_add":
        return f"adding {_names(titles)}"
    if tool == "task_complete":
        return f"marking {_names(titles)} done"
    if tool == "task_skip_today":
        return f"skipping {_names(titles)} today"
    if tool == "list_check":
        return f"checking off {_names(titles)}"
    return f"removing {_names(titles)}"


# ── After a list add: "also", and a bare "add X" (3.6) ──

_TODO_START = re.compile(r"^(?:call|pay|buy|send|book|email|text|pick up|finish|do)\b", re.I)
_TO_THE_LIST = re.compile(r"\s+(?:to|on|onto) the list$", re.I)
_NAMES_A_PLACE = re.compile(
    r"\blists?\b|\b(?:to|on|onto) (?:my|the) (?:tasks|task list|to do list|todo list)\b|"
    r"\bas (?:a |an )?(?:daily |new )?tasks?\b|\b(?:a|an) (?:daily |new )?task\b", re.I)
_BARE_ADD = re.compile(r"^(?:please )?(?:(?:can|could|would|will) you (?:please )?)?(?:add|put) ", re.I)


def _todo_like(target, timing, utterance):
    """Code's own reading that X is something to do: it opens with a verb the
    add rules know as the start of a to do, or it carries timing, which a list
    item never has. Both only ever move a pick toward tasks."""
    ti = _ti()
    if _TODO_START.match(_norm(target)) or timing:
        return True
    return ti._uncaptured_timing(ti.Intent("task_add", target, timing), utterance) is not None


def _place_for(target, timing, model_place, utterance):
    if _todo_like(target, timing, utterance):
        return "tasks"
    return model_place if model_place in ("list", "tasks") else "unclear"


def _batch_places(intent, items, utterance, key, tier, continued):
    """(list name, [place per item]) for a bare add of several things right
    after a list turn, else None and the batch is what the model recorded."""
    list_name = list_in_window(key, tier)
    text = _norm(utterance)
    if list_name is None:
        return None
    if _TO_THE_LIST.search(text) or (continued and not _NAMES_A_PLACE.search(text)):
        return list_name, ["list"] * len(items)
    if _NAMES_A_PLACE.search(text) or not _BARE_ADD.match(text):
        return None
    return list_name, [_place_for(item[0], item[1], item[2] or intent.place, utterance) for item in items]


def _to_list(target, list_name):
    ti = _ti()
    return Outcome(intent=ti.Intent("list_add", target), utterance=f"add {target} to my {list_name} list",
                   by_code=True)


def _after_list(intent, utterance, key, tier, continued):
    """An add with no place named, right after a list turn. None when the rule
    does not apply and the request is read as said."""
    ti = _ti()
    list_name = list_in_window(key, tier)
    if list_name is None or intent.action not in ("task_add", "list_add"):
        return None
    text = _norm(utterance)
    to_the_list = _TO_THE_LIST.search(text)
    # The item keeps the spelling the intent step copied (a name's capital).
    target = " ".join(intent.target.split())
    tail = re.search(r"\s+(?:to|on|onto) the list$", target, re.I)
    if to_the_list and tail:
        target = target[:tail.start()].strip()
    if not target or _norm(target) not in text:
        return None
    if to_the_list:
        return _to_list(target, list_name)
    if _NAMES_A_PLACE.search(text):
        return None
    if continued:
        return _to_list(target, list_name)
    if not _BARE_ADD.match(text):
        return None
    place = _place_for(target, intent.timing, intent.place, utterance)
    if place == "list":
        return _to_list(target, list_name)
    if place == "tasks":
        return Outcome(intent=ti.Intent("task_add", intent.target, intent.timing), utterance=utterance)
    return Outcome(verdict=ti.Verdict("ask", f"To the {list_name} list or your tasks?", staged={
        "kind": "place", "target": target, "list": list_name, "timing": intent.timing}))


# ── Yes to something she suggested, and the book case (3.8) ──

_ACCEPT = re.compile(
    r"^(?:(?:yes|yeah|yep|yup|sure|ok|okay)\b|sounds good\b|(?:let's|lets) (?:do|go with) |do that\b|go with )", re.I)


def is_acceptance(text):
    """A message that accepts what was just proposed: "yes", "let's do that",
    "go with your suggestion"."""
    return bool(_ACCEPT.match(_norm(text)))


_OWN_COMMAND = re.compile(
    r"\b(?:add|create|cancel|stop|archive|delete|remove|skip|mark|complete|finish|finished|move|rename|"
    r"pause|resume|undo|remind|set|check|put)\b", re.I)


def is_bare_acceptance(text):
    """An acceptance that carries no command of its own. "Yes, stop stretching
    for good" says what to do itself and is read as said."""
    return is_acceptance(text) and not _OWN_COMMAND.search(_norm(text))


# The plain command each action amounts to, from the values the intent holds.
# The second item is whether the action needs a new value as well as a target.
_PROSE_COMMANDS = {
    "task_add": (lambda t, v: f"add {t}", False),
    "task_complete": (lambda t, v: f"i finished {t}", False),
    "task_archive": (lambda t, v: f"cancel {t}", False),
    "task_skip_today": (lambda t, v: f"skip {t} today", False),
    "task_move": (lambda t, v: f"move {t} to {v}", True),
    "task_rename": (lambda t, v: f"rename {t} to {v}", True),
    "list_check": (lambda t, v: f"check off {t}", False),
    "book_edit": (lambda t, v: f"move {t} after {v}" if v else f"put {t} next", False),
}
NOT_VERIFIED = "I couldn't tell exactly what to change. Please say it in full."


def _accept_prose(intent, utterance, followup, key, tier):
    """His yes to a change she proposed in plain words, with nothing staged.
    The intent step may fill the action and its values from her reply and his
    earlier message; code takes them only when each is found word for word in
    those two texts, and then validates the plain command they make like any
    other request. None when this is not such a turn."""
    ti = _ti()
    probe = ti.validate(intent, utterance, tier=tier, followup=followup)
    if probe.kind == "act" or (probe.kind == "ask" and (probe.choice or probe.staged)):
        # A waiting recommendation, a pause check in, or an answer the follow
        # up path already reads: its own rule wins, exactly as it decided.
        return Outcome(verdict=probe)
    action = "book_edit" if intent.action == "recommend_accept" else intent.action
    entry = _PROSE_COMMANDS.get(action)
    target, value = " ".join(intent.target.split()), " ".join(intent.new_value.split())
    if entry is None or not target:
        return None
    if not _permitted(action, tier):
        return Outcome(verdict=_refuse(NO_PERMISSION))
    build, needs_value = entry
    texts = _norm(f"{followup.earlier} {followup.question}")
    if _norm(target) not in texts or (value and _norm(value) not in texts) or (needs_value and not value):
        return Outcome(verdict=_refuse(NOT_VERIFIED))
    timing = intent.timing if intent.timing and _norm(intent.timing) in texts else ""
    command = " ".join(f"{build(target, value)} {timing if action == 'task_add' else ''}".split())
    return Outcome(intent=ti.Intent(action, target, timing, False, value), utterance=command, by_code=True)


_AFTER = re.compile(
    r"^(?:please )?(?:(?:can|could|would|will) you (?:please )?)?(?:put|move|add) (?P<title>.+?) after (?P<after>.+)$",
    re.I)


def _book_case(utterance, tier):
    """"Put Book B after Book A" when Book B is not in his books yet: ask to
    add it there. An unknown Book A, or a book he has that is not in the
    queue, keeps the old refusal."""
    ti = _ti()
    found = _AFTER.match(" ".join((utterance or "").split()).strip(" .!?"))
    if not found or not _permitted("book_edit", tier):
        return None
    import task_matching
    import tracks
    try:
        with tracks._reader() as conn:
            waiting = tracks.queue(conn)
            every = [row[0] for row in conn.execute("SELECT title FROM books")]
    except sqlite3.Error:
        return None
    rows = [dict(book, text=book["title"]) for book in waiting]
    anchor = task_matching.choose(found["after"], rows)
    if anchor.kind != "one" or task_matching.choose(found["title"], rows).kind != "none":
        return None                      # the old rules place it, or refuse the anchor
    if any(_norm(title) == _norm(found["title"]) for title in every):
        return None                      # a book he has that is not in the queue
    title = _written(found["title"].strip())
    after = anchor.row["title"]
    return Outcome(verdict=ti.Verdict(
        "ask", f"{title} isn't in your books yet. Add it to your reading list after {after}?",
        staged={"kind": "book_add", "title": title, "after": after}))


def _book_add(entry, tier):
    """The yes to the question of _book_case: add the book, then place it, as one change."""
    ti = _ti()
    title, after = entry["title"], entry["after"]
    words = f"add {title} to my reading list"
    verdict = ti.validate(ti.Intent("book_edit", title), words, tier=tier)
    if verdict.kind != "act":
        return Outcome(verdict=verdict)
    return Outcome(batch=Batch("book_edit", [(title, verdict.gate)], [], [],
                               then=((title, ti.Intent("book_edit", title, "", False, after),
                                      f"move {title} after {after}"),),
                               summary=f"adding {title} to your reading list after {after}"),
                   by_code=True)


def interpret(intent, utterance, lines, *, key, tier, today, followup=None, choice=None, waiting=False):
    """Read the intent against the table. See Outcome. waiting is True when a
    question of any kind was waiting for this turn's answer."""
    problem = check_keys(intent, lines)
    if problem is not None:
        return Outcome(verdict=problem)
    if is_vague_cancel(utterance):
        return _cancel_that(utterance, lines, key, tier, waiting=waiting or choice is not None)
    if intent is None or intent.action == "no_change" or choice is not None:
        return Outcome(intent=intent, utterance=utterance)
    if followup is not None:
        if is_acceptance(followup.answer):
            accepted = _accept_prose(intent, utterance, followup, key, tier)
            if accepted is not None:
                return accepted
        return _followup_reference(intent, utterance, followup, key, tier)
    if intent.action == "book_edit":
        book = _book_case(utterance, tier)
        if book is not None:
            return book
    # "Also add eggs" is one request: the word that opens it is not a second change.
    utterance, continued = strip_continuation(utterance)
    if len([item for item in intent.items if item[0]]) >= 2:
        return _batch(intent, utterance, lines, key, tier, continued)
    if len(intent.items) == 1 and intent.items[0][0] and not intent.target:
        only = intent.items[0]
        intent = _ti().Intent(intent.action, only[0], only[1] or intent.timing, False, intent.new_value,
                              intent.refers, (), only[2] or intent.place)
    after = _after_list(intent, utterance, key, tier, continued)
    if after is not None:
        return after
    if _needs_reference(intent, utterance):
        resolved = _resolve_reference(intent, utterance, lines, key, tier)
        if resolved.verdict is None and resolved.batch is None:
            return _loosened(resolved, tier)
        return resolved
    return _loosened(Outcome(intent=intent, utterance=utterance), tier)


def _followup_reference(intent, utterance, followup, key, tier):
    """An answer to a question the model asked ("Which one, A or B?"). An
    ordinal is counted by code against what that question named, and "both"
    is a batch of what it named."""
    ti = _ti()
    listing = _listing(key, tier)
    answer = followup.answer
    ordinal = _ORDINAL.search(answer)
    if ordinal and listing:
        index = _ORDINALS[ordinal[1].casefold()]
        if index < len(listing) and listing[index].kind == "task":
            intent = ti.Intent(intent.action, listing[index].title, intent.timing, False, intent.new_value)
        return Outcome(intent=intent, utterance=utterance)
    every = _EVERY.search(answer)
    if every and listing and intent.action in BATCHABLE:
        wanted = _EVERY_COUNT.get(" ".join(every[1].casefold().split()), len(listing))
        if wanted == len(listing) and all(ref.kind == "task" for ref in listing):
            problem = _batch_problem(intent.action, len(listing), tier)
            if problem is not None:
                return Outcome(verdict=problem)
            singles = []
            for ref in listing:
                one = ti.Intent(intent.action, ref.title, intent.timing, False, intent.new_value)
                singles.append((ref.title, one, ti._followup_command(
                    ti.FollowUp(followup.earlier, followup.question, ref.title), one)))
            return _assemble(intent.action, singles, table(key, tier), key, tier)
    return Outcome(intent=intent, utterance=utterance)


# ── Which turns get the intent step (3.2) ──

_MORE_VERBS = re.compile(
    r"\b(?:take (?:\S+ ){0,6}?off|get rid of|knock off|scratch|nix|toss|never ?mind|forget it|postpone|"
    r"push back|bump|pause|resume|unschedule)\b", re.I)
REFERENCE_WORD = re.compile(
    r"\b(?:it|that|this|them|those|one|both|all|also|too|as well|same|instead|actually)\b", re.I)


def flags(utterance, key, tier):
    """True when the turn should get the intent step although the wide check's
    own word list did not flag it: a verb that list lacks, a message that names
    one of his tasks, or a short message right after a change turn."""
    text = " ".join((utterance or "").split())
    if not text:
        return False
    if _MORE_VERBS.search(text):
        return True
    words = _norm(text).split()
    for ref in named_in(text):
        if ref.kind != "task":
            continue
        # A one word title counts only in a short message, so a long sentence
        # that happens to say "reading" stays chat.
        if len(_norm(ref.title).split()) > 1 or len(words) <= 6:
            return True
    newest = last(key, tier)
    if newest is not None and (newest.flagged or newest.changes):
        if len(words) <= 8 or REFERENCE_WORD.search(text):
            return True
    return False
