"""Offline interpretation of task scheduling. No tool registration, clock reads or writes."""

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = ("january", "february", "march", "april", "may", "june",
          "july", "august", "september", "october", "november", "december")

_WEEKDAY = r"mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?"
_MONTH = "|".join(f"{month}|{month[:3]}" for month in MONTHS)
_DAY = rf"(?:{_WEEKDAY}|today|tomorrow)"
_DATE_MARKER = rf"\b(?:{_DAY}|{_MONTH}|tonight|yesterday|week|weekend|month|year)\b|\d"
_START = re.compile(rf"\b(?:(?:starting|starts|beginning)(?: on)?|from(?= (?:(?:next|this|after|before) )?(?:{_DATE_MARKER})))\b", re.I)
_DAILY = re.compile(r"\b(?:as a daily task|every day|each day|daily)\b", re.I)
_OTHER_REPEAT = re.compile(
    rf"\b(?:(?:every|each) (?!day\b)\w+|alternate days|weekdays|weekends|weekly|fortnightly|"
    rf"biweekly|monthly|quarterly|annually|yearly|(?:{_WEEKDAY})s|"
    r"daily\s+(?:except|only)|(?:once|twice|three times) (?:a|per) (?:day|week|month)|"
    r"on the (?:first|second|third|fourth|last) of (?:each|the) (?:week|month)|"
    r"per (?:day|week|month))\b", re.I)
_WEEKDAY_LIST = re.compile(rf"\bon (?:{_WEEKDAY})\s*(?:,|and|or)\s*(?:{_WEEKDAY})\b", re.I)
_DEADLINE = re.compile(
    rf"\b(?:due(?! (?:to|diligence|process)\b)|deadline|no later than|by\s+(?:(?:{_DAY})\b|(?:this|next|"
    rf"the|end|tomorrow|tonight|then|noon|midnight|dawn|dusk|{_MONTH})\b|\d)|until|through)\b", re.I)
_CLOCK_TIME = re.compile(
    r"\b(?:\d{1,2}:\d{2}|\d{1,2}\s*[ap]\.?m\.?|noon|midnight|"
    r"at\s+(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"(?:\s+o'clock)?|(?:at )?(?:half|quarter) (?:past|to) \w+|"
    r"at (?:lunchtime|bedtime|dawn|dusk|sunrise|sunset|daybreak|nightfall|night|dinner|breakfast|lunch))\b", re.I)
# Any count a person says, so "in four days" is as visible as "in 4 days". The
# quantity is any single word, not a list of number words, so "in thirteen days"
# is seen without anyone having to list thirteen.
_COUNT = r"\d+|\w+|a few|a couple of"
_TIMING_HINT = re.compile(
    rf"\b(?:{_DAY}|(?:next|this)\s+(?:week|month|year)|soon|later|tonight|yesterday|"
    rf"morning|afternoon|evening|weekend|by|before|after|from\s+now|"
    rf"(?:when|once|as soon as) (?:i|you|we|they)\b|"
    rf"(?:in|within)\s+(?:{_COUNT})\s+(?:days?|weeks?|months?|years?|hours?|minutes?)|"
    rf"(?:{_MONTH})\s+\d{{1,2}}|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH}))\b|"
    r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}\b", re.I)
_ADD = re.compile(r"^(?:please )?(?:add|create)\b\s+(?:(?:a |the )?task(?: to| for)?\s+)?", re.I)
_DAILY_INTRO = re.compile(r"^(?:a |the )?daily task (?:to |for )", re.I)
_EDIT = re.compile(r"^(?:please )?(?:make|change|edit|move|reschedule|update)\b", re.I)
_QUOTE = re.compile(r'"([^"]+)"|“([^”]+)”')
# A title such as Watch Friday Night Lights is ordinary task text, even unquoted.
_MEDIA = re.compile(
    rf"\b(?i:watch|read|listen to) +((?i:friday night lights)|(?i:{_WEEKDAY}) "
    r"(?!(?i:due|starting|starts|by|from|after|before|at)\b)[A-Z][a-z]+ "
    r"(?!(?i:due|starting|starts|by|from|after|before|at)\b)[A-Z][a-z]+)\b")
_YEARLESS = re.compile(
    rf"(?:(?P<month>{_MONTH}) (?P<day>\d{{1,2}})(?:st|nd|rd|th)?|"
    rf"(?P<reverse_day>\d{{1,2}})(?:st|nd|rd|th)? (?P<reverse_month>{_MONTH})|"
    r"(?P<month_number>\d{1,2})/(?P<day_number>\d{1,2}))")


@dataclass(frozen=True)
class SchedulingResult:
    outcome: Literal["supported", "clarify", "reject"]
    reason: str = ""
    recurrence: str | None = None
    start_date: str | None = None
    about_timing: bool = True  # False when the reason is not about when the task runs
    # ISO weekdays a repeating task runs on (7 is Sunday), or None for every day.
    weekdays: tuple | None = None


# ── Weekday repeats (migration 052) ──
# "every Sunday", "on Thursdays", "every week on Monday", "weekdays",
# "Mondays and Thursdays". A repeat on chosen days is stored as recurrence
# 'daily' with weekdays, so the rest of the resolver reads the clause as
# "every day" and the days travel beside it.

_ONE_DAY = (r"(?:mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:r(?:s(?:day)?)?)?|fri(?:day)?|"
            r"sat(?:urday)?|sun(?:day)?)")
_DAY_LIST = rf"{_ONE_DAY}s?(?:\s*(?:,\s*(?:and\s+)?|\s+and\s+|\s+or\s+){_ONE_DAY}s?)*"
_WEEKDAY_REPEAT = re.compile(
    rf"\b(?:(?:(?:every|each)\s+week\s+on|every|each)\s+(?P<every>{_DAY_LIST})"
    rf"|on\s+(?P<on>{_DAY_LIST})"
    rf"|(?P<plural>{_ONE_DAY}s(?:\s*(?:,\s*(?:and\s+)?|\s+and\s+){_ONE_DAY}s)*)"
    r"|(?:every\s+|on\s+)?(?P<group>weekdays|weekday|weekends|weekend))\b", re.I)
_EVERY_WEEK = re.compile(r"\b(?:every|each|once a)\s+week\b|\bweekly\b", re.I)
_UNSUPPORTED_REPEAT = re.compile(
    r"\b(?:every\s+other|every\s+(?:two|2|three|3|four|4)\s+(?:weeks|days)|alternate|biweekly|"
    r"fortnight\w*|monthly|every\s+month|each\s+month|once\s+a\s+month|yearly|annually|every\s+year|"
    r"quarterly)\b", re.I)


def _day_number(word):
    word = word.casefold()
    for number, name in enumerate(WEEKDAYS, 1):
        if word.startswith(name[:3]):
            return number
    return None


def weekday_repeat(text):
    """(match, weekdays) for the first weekday repeat clause in text, or None.

    weekdays is a sorted tuple of ISO days. "on Thursday" (no "every" and no
    plural) is not a repeat: it names a single day. A list joined by
    "or" is not a repeat either, since he did not say which."""
    for found in _WEEKDAY_REPEAT.finditer(text or ""):
        if found["group"]:
            days = (1, 2, 3, 4, 5) if found["group"].casefold().startswith("weekday") else (6, 7)
            return found, days
        words = found["every"] or found["on"] or found["plural"]
        if re.search(r"\bor\b", words, re.I):
            return None
        names = re.findall(_ONE_DAY + "s?", words, re.I)
        if found["on"] and not all(name.casefold().endswith("s") for name in names):
            # "on Monday and Wednesday" may mean this week's two days, so only
            # "on Mondays and Wednesdays" (plural) or "every ..." repeats.
            continue
        days = sorted({_day_number(name) for name in names})
        if None in days:
            return None
        return found, tuple(days)
    return None


def repeat_problem(text):
    """The question for a repeat MILES cannot store, or None: every other
    week and monthly ask, and "every week" with no day asks which day."""
    if _UNSUPPORTED_REPEAT.search(text or ""):
        return "I can only repeat a task every day or on days of the week. Which days do you want?"
    if _EVERY_WEEK.search(text or "") and weekday_repeat(text) is None:
        return "Which day of the week should it repeat on?"
    return None


def as_daily(text):
    """text with its weekday repeat clause said as "every day", so the daily
    rules (the title check, extra words, start days) read it unchanged."""
    found = weekday_repeat(text)
    if found is None:
        return text
    match, _ = found
    return " ".join(f"{text[:match.start()]} every day {text[match.end():]}".split())


def repeat_words(weekdays):
    """How a repeat is said: "every day", "every Sunday", "every Monday and
    Thursday", "every weekday"."""
    if not weekdays or len(weekdays) == 7:
        return "every day"
    if tuple(weekdays) == (1, 2, 3, 4, 5):
        return "every weekday"
    if tuple(weekdays) == (6, 7):
        return "every weekend day"
    names = [WEEKDAYS[day - 1].capitalize() for day in weekdays]
    if len(names) == 1:
        return f"every {names[0]}"
    return "every " + ", ".join(names[:-1]) + " and " + names[-1]


def repeat_label(weekdays):
    """The Task object's repeat_label: "Daily", "Sundays", "Mon, Thu"."""
    if not weekdays or len(weekdays) == 7:
        return "Daily"
    if len(weekdays) == 1:
        return WEEKDAYS[weekdays[0] - 1].capitalize() + "s"
    return ", ".join(WEEKDAYS[day - 1][:3].capitalize() for day in weekdays)


# Words that say nothing about which task is meant. Short on purpose: "up",
# "out", "off" and "on" can flip a meaning ("turn on" and "turn off"), so they stay.
_FILLER = frozenset({"a", "an", "the", "to", "for", "my", "of", "our", "your", "some"})


def _stem(word):
    """A light stem so plural and tense endings do not matter. Both sides of a
    comparison go through it, so it only has to be consistent, not correct."""
    word = word.removesuffix("'s")
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "sl":
        word = word[:-1]
    return word.removesuffix("e") if len(word) > 3 else word


def content_words(text):
    """The words that carry a task's meaning, in order."""
    words = re.sub(r"[^a-z0-9' ]+", " ", (text or "").casefold().replace("\u2019", "'")).split()
    return [_stem(word) for word in words if word not in _FILLER]


def same_title(said, written):
    """True when `written` clearly means what was `said`: the same content words
    in the same order, ignoring case, punctuation, small filler words and plural
    or tense endings. Any added or dropped content word makes them differ."""
    words = content_words(said)
    return bool(words) and words == content_words(written)


def _normalize(text):
    return " ".join(text.split()).strip(" ,.;!?").casefold()


def _month_day(match, today):
    if match["month_number"]:
        month, day = int(match["month_number"]), int(match["day_number"])
    else:
        name = match["month"] or match["reverse_month"]
        month = next(i for i, item in enumerate(MONTHS, 1) if name in (item, item[:3]))
        day = int(match["day"] or match["reverse_day"])
    # Leap years are included in both directions, without coercing invalid dates.
    occurrences = []
    for year in range(max(1, today.year - 8), min(9999, today.year + 8) + 1):
        try:
            occurrences.append(date(year, month, day))
        except ValueError:
            continue
    if today in occurrences:
        return today
    if any(0 < (today - value).days <= 14 for value in occurrences):
        return SchedulingResult("clarify", "That date has just passed. Say the full date if you mean next year.")
    return next((value for value in occurrences if value > today), None)


def _resolve_first_day(phrase, today):
    if phrase == "today":
        return today
    if phrase == "tomorrow":
        return today + timedelta(days=1)
    weekday = re.fullmatch(rf"(?:(this|next) )?({_WEEKDAY})", phrase)
    if weekday:
        index = WEEKDAYS.index(next(item for item in WEEKDAYS if item.startswith(weekday[2])))
        advance = (index - today.weekday()) % 7
        qualifier = weekday[1]
        if (advance == 0 and qualifier != "next"
                or qualifier == "next" and 0 < advance < 7 - today.weekday()):
            return SchedulingResult("clarify", "I can't tell which day you mean. Say the date, like 'starting November 30'.")
        return today + timedelta(days=advance or 7)
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", phrase):
        try:
            return date.fromisoformat(phrase)
        except ValueError:
            return None
    match = _YEARLESS.fullmatch(phrase)
    return _month_day(match, today) if match else None


def resolve_task_schedule(utterance, *, title, today, recurrence=None, starts=None):
    """Return a supported plan or an explicit no-write result from one utterance."""
    original = " ".join((utterance or "").split()).strip(" ,.;!?")
    if _EDIT.match(original):
        return SchedulingResult("reject", "I can't change when an existing task repeats or starts by voice.", about_timing=False)
    command = _ADD.match(original)
    if not command or not title or not title.strip():
        return SchedulingResult("clarify", "I didn't catch the task. Say it again, like 'add call the bank'.", about_timing=False)
    # A repeat on chosen days is read as "every day" by the rules below, with
    # its days kept aside. Every other week and monthly are asked about.
    problem = repeat_problem(original[command.end():])
    if problem:
        return SchedulingResult("clarify", problem)
    repeat = weekday_repeat(original[command.end():])
    if repeat is not None:
        original = original[:command.end()] + as_daily(original[command.end():])
        command = _ADD.match(original)
        result = resolve_task_schedule(original, title=title, today=today, recurrence=recurrence,
                                       starts=as_daily(starts) if starts else starts)
        if result.outcome != "supported":
            return result
        return SchedulingResult("supported", recurrence="daily", start_date=result.start_date,
                                weekdays=repeat[1] if len(repeat[1]) < 7 else None)

    # Mask quoted names and recognized media titles before examining clauses.
    body = original[command.end():]
    intro = _DAILY_INTRO.match(body)
    if intro:
        body = body[intro.end():]
    quoted = _QUOTE.sub(lambda m: " " * len(m[0]), body)
    if any(mark in quoted for mark in ('"', "“", "”")):
        return SchedulingResult("clarify", "I couldn't read the quote marks. Say the task again without them.", about_timing=False)
    masked = _MEDIA.sub(
        lambda m: m[0][:-len(m[1])] + " " * len(m[1]), quoted)
    if _DEADLINE.search(masked):
        return SchedulingResult("reject", "I can't set a due date by voice.")
    markers = list(_START.finditer(masked))
    before_start = masked[:markers[0].start()] if markers else masked
    if (_OTHER_REPEAT.search(masked) or _WEEKDAY_LIST.search(before_start)
            or recurrence not in (None, "daily")):
        return SchedulingResult("reject", "I can only repeat a task every day.")
    if _CLOCK_TIME.search(masked):
        return SchedulingResult("reject", "I can't set a time of day for a task. I can start it on a day you name.")

    daily = list(_DAILY.finditer(masked))
    if len(daily) + bool(intro) > 1 or len(markers) > 1:
        return SchedulingResult("clarify", "I heard more than one repeat or start day. Say it once, like 'every day, starting Monday'.")
    recurrence_span = daily[0] if daily else None
    first_span = markers[0] if markers else None
    is_daily = bool(intro or recurrence_span)
    title_end = min((span.start() for span in (recurrence_span, first_span) if span), default=len(body))
    first = None
    if first_span:
        if not is_daily:
            return SchedulingResult("reject", "A start day only works for a daily task. Say 'every day' too.")
        first_end = (recurrence_span.start()
                     if recurrence_span and recurrence_span.start() > first_span.start() else len(body))
        phrase = _normalize(body[first_span.end():first_end]).removesuffix(" please")
        if re.search(r"\b(?:or|and|after|before)\b", phrase):
            return SchedulingResult("clarify", "I need one exact start day, like 'starting Monday'.")
        try:
            first = _resolve_first_day(phrase, today)
        except OverflowError:
            first = None
        if isinstance(first, SchedulingResult):
            return first
        if first is None or not 0 <= (first - today).days <= 365:
            return SchedulingResult("reject", "Pick a start day from today up to a year from now.")
        supplied = _normalize(starts or "")
        full_clause = _normalize(body[first_span.start():first_end]).removesuffix(" please")
        if supplied not in {phrase, full_clause} and (supplied or phrase != "today"):
            return SchedulingResult("clarify", "Which day should it start? Say it like 'starting Monday'.")
    elif starts or recurrence and not is_daily:
        return SchedulingResult("clarify", "I didn't catch the timing. Say 'every day', or leave it out to add it for today.")
    # Unknown tokens between scheduling clauses cannot be dropped into a default.
    if recurrence_span:
        end = (first_span.start() if first_span and first_span.start() > recurrence_span.start() else len(body))
        if _normalize(body[recurrence_span.end():end]) not in ("", "please"):
            return SchedulingResult("clarify", "I heard extra words after the timing. Say the task, then 'every day', then the start day.")
    if _TIMING_HINT.search(masked[:title_end]):
        return SchedulingResult("clarify", "I can't set that timing by voice.")
    original_title = _normalize(body[:title_end]).removesuffix(" please")
    if original_title.startswith(('"', "“")) and original_title.endswith(('"', "”")):
        original_title = _normalize(original_title[1:-1])
    if not same_title(original_title, title):
        return SchedulingResult("clarify", "I'm not sure of the task name. Say just the task, then any timing.", about_timing=False)
    return SchedulingResult("supported", recurrence="daily" if is_daily else None,
                            start_date=first.isoformat() if first and first != today else None)
