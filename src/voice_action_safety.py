"""Preflight for the shared voice brain. Scheduling writes remain offline."""

import inspect
import json
import re
import unicodedata
from dataclasses import dataclass, field
from threading import Event

from task_scheduling import same_title
from tools import Permission, ToolError, permits

GUARDED = {"task_add", "task_complete", "archive_task", "task_skip_today", "list_add", "list_check",
           "task_rename", "task_move", "task_undo", "task_repeat_edit"}
CONFIRM = "confirm_pending_action"
PARALLEL_READS = {"get_weather", "tasks_today", "list_show"}
REFUSED = "Nothing was changed. I couldn't make sense of that request. Please say it again."
ONE_CHANGE = "Nothing was changed. Please ask for one change at a time."
NOT_ASKED = "Nothing was changed. That is not the change you asked for."
NO_ACTION = "Nothing was changed. I couldn't do that. Please try again."
NOTHING_CHANGED = "Nothing was changed."
# Replies that open by saying a change was made. On a turn where no mutating
# tool ran such an opening is false, whatever the model believes. "Done" counts
# only as a whole sentence or clause, and "Set" only before an article or a
# pronoun ("Set a timer", not "Set reminders are listed below").
_CLAIM_WORDS = frozenset({"stopped", "added", "archived", "skipped", "saved", "removed", "marked",
                         "cancelled", "canceled", "deleted", "created", "completed", "finished",
                         "updated", "dismissed"})
_SET_THEN = frozenset({"a", "an", "the", "your", "my", "it", "that", "this", "up"})
_OPENING_QUOTES = " \t\r\n\"'\u201c\u201d\u2018\u2019*_`~>#-\u2014("
_FOLLOWING_WORD = re.compile(r"\s+\w")
_CUE = re.compile(r"\[[^\]]*\]\s*")


def _strip_opening(text):
    """Drop opening quotes, markdown emphasis and emoji."""
    i = 0
    while i < len(text) and (text[i] in _OPENING_QUOTES or unicodedata.category(text[i]) in ("So", "Sk")):
        i += 1
    return text[i:]


def _body(text):
    """The reply with opening marks and a leading [cue] removed."""
    body = _strip_opening(text or "")
    cue = _CUE.match(body)
    return _strip_opening(body[cue.end():]) if cue else body


def _first_word_state(text, final=False):
    """"claim", "clear" or "wait" from the first word alone. "wait" means the
    first word (or, for "Set", the second) is not complete yet. "clear" here
    only means the first word is not a claim; claim_state looks further."""
    body = _strip_opening(text)
    cue = _CUE.match(body)
    if cue:
        body = _strip_opening(body[cue.end():])
    elif body.startswith("["):
        return "clear" if final else "wait"
    first = re.match(r"[A-Za-z]+", body)
    if not first:
        return "wait" if not body and not final else "clear"
    word, rest = first[0].lower(), body[first.end():]
    if not rest and not final:
        return "wait"
    if word in _CLAIM_WORDS:
        return "claim"
    if word == "done":
        return "clear" if _FOLLOWING_WORD.match(rest) else "claim"
    if word == "set":
        following = re.match(r"\s+([A-Za-z]+)", rest)
        if not following:
            return "wait" if not rest.strip() and not final else "clear"
        if following.end() == len(rest) and not final:
            return "wait"
        return "claim" if following[1].lower() in _SET_THEN else "clear"
    return "clear"


def opens_with_claim(text):
    """Whether the first word of a reply claims a change."""
    return _first_word_state(text or "", final=True) == "claim"


# A claim can come after a lead in: "Got it, stopped Reading", "Okay, done",
# "Laundry is removed". These match the acceptance harness's own scan of the
# first sentence, so the app and the harness agree on what counts as a claim.
# "Set" and "done" need care: "set" only in a phrase that says something was
# set, "done" only when nothing follows it in its clause.
_PAST_CLAIMS = re.compile(r"\b(" + "|".join(sorted(_CLAIM_WORDS)) + r")\b", re.I)
_BARE_DONE = re.compile(r"\bdone\b(?!\s+\w)", re.I)
_SET_CLAIM = re.compile(r"\b(?:all set|i(?:'ve| have)? set|is set|are set|was set)\b", re.I)
# Negation counts only right next to the claim word, so "Nothing was stopped",
# "I haven't removed anything", "Reading isn't done" and "Reading is already
# archived" are not claims, while "No problem, I deleted it" is. The word just
# before the claim word is checked, and when that is a helper verb ("was",
# "is", "has") the word before it too. These filler words are looked past.
_NEG_WORDS = frozenset({"not", "never", "no", "nothing", "none", "already", "unable", "without",
                        "cannot", "didnt", "wasnt", "werent", "isnt", "arent", "hasnt", "havent",
                        "hadnt", "couldnt", "cant", "wont", "dont", "doesnt"})
_HELPERS = frozenset({"was", "were", "is", "are", "be", "been", "being", "has", "have", "had", "got", "get"})
_FILLER = frozenset({"yet", "even", "really", "actually", "just", "ever", "still", "also"})
_CLAUSE_BREAK = re.compile(r"[,;:\u2014\u2013]|\s-\s")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s|\n")
# A short opener that says nothing was done by itself. When the first sentence is
# one of these, the next sentence is the one judged. "Done" is in the list as the
# owner asked, but a reply that opens with it is a claim before this applies.
_LEAD_IN = re.compile(r"(?:got it|sure|okay|alright|done)[.!]?", re.I)
# A past change told as history is not a new claim: "I added that yesterday".
# Applies to the scan inside the sentence, not to a claim word that opens the reply.
_PAST_TIME = re.compile(r"\b(?:yesterday|earlier|last night|before|previously)\b", re.I)
# A first sentence this long with no end is judged as it stands, so a reply
# that never ends a sentence cannot be held forever. A claim past this point is
# not caught.
FIRST_SENTENCE_CAP = 240


def _judged_sentence(body):
    """(the sentence to judge, whether it is complete). A lead in sentence is
    skipped, and the one after it is judged."""
    parts = _SENTENCE_END.split(body, 1)
    if len(parts) == 2 and _LEAD_IN.fullmatch(parts[0].strip()):
        parts = _SENTENCE_END.split(parts[1], 1)
    return parts[0], len(parts) == 2


def _negated_before(sentence, start):
    """Whether the claim word at `start` has a negation directly before it."""
    clause = _CLAUSE_BREAK.split(sentence[:start])[-1]
    words = [w.replace("'", "").replace("\u2019", "").lower() for w in re.findall(r"[A-Za-z'\u2019]+", clause)]
    while words and words[-1] in _FILLER:
        words.pop()
    if not words:
        return False
    if words[-1] in _NEG_WORDS:
        return True
    return len(words) >= 2 and words[-1] in _HELPERS and words[-2] in _NEG_WORDS


def claims_action(text):
    """Whether the first sentence (after a lead in like "Got it.") says a change
    was made. A question is not a claim, a claim word with a negation right
    before it is not, and a sentence that places the change in the past
    ("yesterday", "earlier") is not."""
    # A claim opening always counts, even when the sentence ends in a question:
    # "Removed laundry from your list, anything else?" is still a false claim.
    if opens_with_claim(text):
        return True
    sentence, _ = _judged_sentence(_body(text))
    if not sentence or sentence.rstrip().endswith("?") or _PAST_TIME.search(sentence):
        return False
    for pattern in (_BARE_DONE, _SET_CLAIM, _PAST_CLAIMS):
        for match in pattern.finditer(sentence):
            if not _negated_before(sentence, match.start()):
                return True
    return False


def claim_state(text, final=False):
    """"claim", "clear" or "wait" for the start of a reply. A first word that
    claims decides at once. Otherwise the reply is held until the sentence to
    judge is complete (or the reply ends, or the cap is reached), because a claim
    can sit after a lead in."""
    state = _first_word_state(text, final)
    if state != "clear":
        return state
    body = _body(text)
    if not _judged_sentence(body)[1] and not final and len(body) < FIRST_SENTENCE_CAP:
        return "wait"
    return "claim" if claims_action(text) else "clear"


# CONTROL tools that only end or skip a turn, so a read only turn keeps them.
READ_ONLY_CONTROL = frozenset({"dismiss", "ignore", "stop"})


class ClaimGate:
    """Holds the start of a reply only until its first sentence shows whether it
    claims a change. A claim opening ("Stopped ...") is decided at its first
    word; anything else is held to the end of the first sentence, so "Got it,
    stopped Reading" is caught too. A claim is dropped whole, because the turn
    replaces it. Inactive, it passes everything through."""

    def __init__(self, active=True):
        self.state = "wait" if active else "clear"
        self.held = ""

    def push(self, text):
        if self.state == "clear":
            return text
        if self.state == "claim":
            return ""
        self.held += text
        self.state = claim_state(self.held)
        if self.state == "clear":
            released, self.held = self.held, ""
            return released
        return ""

    def finish(self):
        """What is still held when the reply ends."""
        if self.state != "wait":
            return ""
        self.state = claim_state(self.held, final=True)
        released, self.held = (self.held if self.state == "clear" else ""), ""
        return released


_NO_TIME = re.compile(
    r"\b(?:start\w*|begin\w*|deadline|due|by|until|through|before|after|"
    r"tomorrow|todays?|tonight|yesterday|"
    r"mon(?:day)?s?|tue(?:sday)?s?|wed(?:nesday)?s?|thu(?:rsday)?s?|fri(?:day)?s?|sat(?:urday)?s?|sun(?:day)?s?|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"morning|evening|afternoon|lunchtime|bedtime|noon|midnight|eod|cob|end of (?:day|business)|"
    r"daily|biweekly|fortnight\w*|week\w*|month\w*|year\w*|quarterly|annual\w*|alternate|everyday|recurr\w*|repeat\w*|"
    r"every|each|at|on|from|when|once|later|soon|next|twice|"
    r"in (?:\d+|\w+) (?:days?|weeks?|months?|years?|hours?|minutes?)|"
    r"in (?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|a few|several|a couple)|"
    r"(?:\d+|one|two|three|four|five|several) times? (?:a|per) (?:day|week|month))\b|\d{1,4}[-/:]\d", re.I)
_ADD_REQUEST = re.compile(
    r"^(?:(?:add|create) (?:(a daily task) (?:to |for )?|a task(?: to| for)? )?|"
    r"i need to |remind me to )(.+)$")
_OTHER_ADD = re.compile(
    r"^(?:(?:add|create) (?:an? |the )?(?:calendar event|event|appointment|reminder|timer)\b|"
    r"remind me to .+ (?:at|in|on|tomorrow|tonight)\b|i need to (?:set|start) (?:an? |my )?(?:timer|reminder)\b)")
_POLITE = re.compile(r"^(?:can|could|would|will) you (?:please )?")
_TASK_ACTION = re.compile(
    r"^(?:archive|stop tracking|check off|cross off|complete|mark|finish|"
    r"i (?:finished|completed|did|took|called|paid|got|bought))\b")
_MEDIA_TITLE = re.compile(r"(?:watch|read|listen to) friday night lights")
_COMPOUND = re.compile(
    r"\b(?:and|then)\s+(?:add|create|archive|complete|mark|stop tracking|check off|put)\b", re.I)
_PREFIX = {
    "task_complete": r"(?:mark(?: as done)?|complete|finish|i (?:finished|completed|did|took|called|paid))",
    "archive_task": r"(?:archive|stop tracking|cancel)",
    "list_add": r"(?:add|put)",
    "list_check": r"(?:check off|cross off|i (?:got|bought))",
}


def _normalized(text):
    return " ".join(text.casefold().split()).strip(" .!?,")


def _request_words(utterance):
    words = _normalized(utterance).removeprefix("please ").removesuffix(" please")
    return _POLITE.sub("", words)


def _task_request(utterance):
    text = _request_words(utterance)
    return bool(_TASK_ACTION.match(text) or re.match(r"^put .+ on .+ list$", text)
                or (_ADD_REQUEST.fullmatch(text) and not _OTHER_ADD.match(text)))


def _intent_matches(name, args, utterance):
    text = _request_words(utterance)
    if name == "task_add":
        match = _ADD_REQUEST.fullmatch(text)
        if not match or _OTHER_ADD.match(text):
            return False
        title = re.sub(r" (?:to|on|onto) (?:my|the) (?:tasks|task list|to do list|todo list|list)$", "", match[2])
        title, count = re.subn(r"\s+(?:as a daily task|every day|each day|daily)$", "", title)
        quoted = (title.startswith('"') and title.endswith('"')
                  or title.startswith("“") and title.endswith("”"))
        if quoted:
            title = title[1:-1].strip()
        return (args.get("start_date") is None
                and bool(count or match[1]) == (args.get("recurrence") == "daily")
                and same_title(title, str(args["task"]))
                and (quoted or not _NO_TIME.search(title) or _MEDIA_TITLE.fullmatch(title)))
    if name not in _PREFIX:
        # The edit tools (rename, move, undo, repeat) run only under a validated
        # intent gate; without one there is no utterance rule that allows them.
        return False
    target = _normalized(args["task"] if "task" in args else args["item"])
    if not target:
        return False
    suffix = r"(?: (?:as )?done)?" if name == "task_complete" else ""
    if name == "list_add" and _NO_TIME.search(target) and not text.endswith(" list"):
        return False
    if name.startswith("list_"):
        # Keep the existing grocery default. A nondefault list needs an explicit name.
        from lists_tasks import stored_list_name

        list_name = args.get("list_name")
        list_tail = ""
        if list_name:
            canonical = _normalized(stored_list_name(list_name))
            if not canonical:
                return False
            named = rf"(?: to| on| from| off) (?:my |the )?(?:{re.escape(canonical)} )?list"
            list_tail = rf"(?:{named})?" if canonical == "grocery" else rf"(?: to| on| from| off) (?:my |the )?{re.escape(canonical)} list"
        else:
            list_tail = r""
        suffix += list_tail
    return bool(re.fullmatch(rf"{_PREFIX[name]} (?:the |my )?{re.escape(target)}{suffix}", text))


def _valid_value(value, schema):
    kind = schema.get("type")
    if isinstance(kind, list):
        return any(_valid_value(value, {**schema, "type": item}) for item in kind)
    if "enum" in schema and not any(type(value) is type(item) and value == item for item in schema["enum"]):
        return False
    if kind == "object":
        if not isinstance(value, dict) or not set(schema.get("required", ())) <= value.keys():
            return False
        properties = schema.get("properties", {})
        return all((key in properties and _valid_value(item, properties[key]))
                   or (key not in properties and schema.get("additionalProperties") is not False)
                   for key, item in value.items())
    if kind == "array":
        return (isinstance(value, list) and len(value) >= schema.get("minItems", 0)
                and len(value) <= schema.get("maxItems", len(value))
                and all(_valid_value(item, schema.get("items", {})) for item in value))
    if kind == "string":
        return (isinstance(value, str) and len(value) >= schema.get("minLength", 0)
                and len(value) <= schema.get("maxLength", len(value))
                and ("pattern" not in schema or bool(re.search(schema["pattern"], value))))
    if kind == "boolean":
        return type(value) is bool
    if kind == "null":
        return value is None
    if kind in ("integer", "number"):
        expected = (int,) if kind == "integer" else (int, float)
        return (type(value) in expected and schema.get("minimum", value) <= value
                <= schema.get("maximum", value))
    return kind is None


def _valid_args(spec, args):
    schema = {**spec.input_schema, "additionalProperties": False}
    if not _valid_value(args, schema):
        return False
    try:
        inspect.signature(spec.func).bind(**args)
    except TypeError:
        return False
    return True


@dataclass
class TurnSafety:
    utterance: str
    cancelled: Event = field(default_factory=Event)
    allow_writes: bool = True
    expected_confirmation: bool = False
    guarded: bool = False
    # What the intent step let this turn run (task_intent.IntentGate). None only
    # for code that builds a TurnSafety without the step, as older tests do.
    gate: object = None
    flagged: bool = False
    # Whether his message could have been a change request, for the next turn's follow up check.
    possible_change: bool = False
    # (device, actor) of this turn, the key of the last exchange brain remembers.
    exchange_key: object = None
    used: bool = False
    finished: dict = field(default_factory=dict)
    workers: list = field(default_factory=list)

    @property
    def expects_action(self):
        if self.gate is not None:
            return self.gate.requires_action
        return self.expected_confirmation or _task_request(self.utterance)

    def tool_schemas(self, schemas, registry):
        """The tool definitions this turn may be offered. A mutating tool the
        gate does not offer is never shown to the model, so a turn the cheap
        check missed has no way to change anything."""
        if self.gate is None:
            return schemas
        # A read only turn is offered READ tools and the CONTROL tools that change no
        # state (so a question not meant for Nova can still be ignored), nothing else.
        read_only = getattr(self.gate, "read_only", False)
        kept = []
        for schema in schemas:
            name = schema["name"]
            permission = registry.get(name).permission if name in registry else None
            if (permission is None or permission is Permission.READ
                    or (permission is Permission.CONTROL and (not read_only or name in READ_ONLY_CONTROL))
                    or self.gate.offers(name)):
                kept.append(schema)
        return kept

    def preflight(self, blocks, registry, tier, can_confirm):
        """Decide the complete batch before any executor submission."""
        refusals = {}
        mutations = []
        seen = {}
        block_ids = set()
        for index, block in enumerate(blocks):
            try:
                spec = registry.get(block.name)
            except ToolError:
                refusals[index] = REFUSED
                mutations.append(index)
                continue
            if spec.permission is not Permission.READ:
                mutations.append(index)
            repeated_id = block.id in block_ids
            block_ids.add(block.id)
            if repeated_id:
                refusals[index] = REFUSED
            elif not permits(spec, tier):
                refusals[index] = "Nothing was changed. You don't have permission for that."
            elif not _valid_args(spec, block.input):
                refusals[index] = REFUSED
            elif (self.gate is not None and getattr(self.gate, "read_only", False)
                  and spec.permission is not Permission.READ
                  and not (spec.permission is Permission.CONTROL and block.name in READ_ONLY_CONTROL)):
                # Also enforced here, in every round: a model that names a tool it was
                # never shown, or one the history made familiar, still changes nothing.
                refusals[index] = NOT_ASKED
            elif (self.gate is not None and spec.permission in (Permission.WRITE, Permission.EXTERNAL_WRITE)
                  and not self.gate.permits(block.name, block.input)):
                # Checked in every round, before any call in the batch runs.
                refusals[index] = NOT_ASKED
        candidates = [index for index in mutations if index not in refusals]
        covered = any(blocks[index].name in GUARDED or blocks[index].name == CONFIRM for index in mutations)
        authoritative = self.gate.authoritative if self.gate is not None else self.expects_action
        self.guarded = self.guarded or covered or authoritative
        for index in candidates:
            block = blocks[index]
            key = (block.name, json.dumps(block.input, sort_keys=True))
            if block.id in self.finished or key in self.finished or key in seen:
                refusals[index] = "This action was already handled. Nothing was repeated."
            else:
                seen[key] = index
        distinct = [index for index in candidates if index not in refusals]
        # A gated turn was validated as one change, so two distinct mutations in
        # a batch are refused whole, including two calls to the same external tool.
        gated = self.gate is not None and self.gate.requires_action
        # An invalid sibling must stop all writes, while vetted independent reads may proceed.
        blocked = any(index in refusals and index not in candidates for index in mutations)
        common = REFUSED if blocked else None
        if self.used:
            common = "A new request is needed for another change."
        elif not self.allow_writes and any(
                registry.get(blocks[index].name).permission is not Permission.CONTROL
                for index in distinct):
            common = "Update Nova to send this change safely."
        elif (len(distinct) > 1 and (self.guarded or gated)) or (self.guarded and _COMPOUND.search(self.utterance)):
            common = ONE_CHANGE
        elif self.guarded and distinct:
            block = blocks[distinct[0]]
            # A tool the gate offers was already vetted, with its arguments, in the
            # first loop. Anything else on a guarded turn must be a guarded name.
            if (block.name not in GUARDED and block.name != CONFIRM
                    and not (self.gate is not None and self.gate.offers(block.name))):
                common = REFUSED
            elif (self.gate is None and block.name in GUARDED
                  and not _intent_matches(block.name, block.input, self.utterance)):
                common = REFUSED
            elif block.name == CONFIRM and not can_confirm(block.input["approved"]):
                common = "Nothing was changed. There is nothing waiting for you to confirm."
        if mutations:
            self.used = True
        if self.cancelled.is_set():
            common = "The request was cancelled."
        if common:
            for index in distinct:
                refusals[index] = common
        return refusals
