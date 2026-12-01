"""Google Calendar, as tools.

Reads cover every calendar he has selected. Writes go only to a calendar named
MILES, so anything Nova creates is easy to find, and a bad write cannot land in
a calendar someone else shares with him. Writes are also confirmed first; see
pending_action.py.

Times arrive as phrases like "monday at 3pm" and are resolved here, in code. Two
rules came from running real phrases through dateparser on Sep 13 2026:

Prefer the future. Without it "monday", said on a Sunday, resolved to the Monday
before, so "am I free monday" checked last week while "book monday" wrote to
next week.

A day with no time of day means the whole day. dateparser fills a missing time
with the current one, so "tomorrow" said at 3:52 PM meant 3:52 PM tomorrow, and a
listing starting there silently dropped the morning. Listings snap a bare day to
its start and end. A new event with no time is refused rather than invented.

Evallo guard: his primary calendar is synced two ways with Evallo, so a write
there could cancel a real tutoring session. Every delete and patch goes through
_write_delete or _write_patch, which fetch the event first and refuse, before
any API write call, if its private extended properties hold evalloEvent,
evalloSessionId or orgId. That check is independent of the MILES only rule and
covers voice edits, deletes, undo, renames, the app's tap routes and the
nightly review's move and remove. Nothing here decides which events are
Evallo's by title.

Failures raise. A swallowed exception here used to turn an expired token into
"No upcoming events found", which is Nova confidently telling him his calendar
is empty. The executor turns a raise into an is_error result instead.
"""

import datetime
import os
import re
import string
import time
from concurrent.futures import ThreadPoolExecutor

import dateparser
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from runtime_profile import headless, refuse_live

import calendar_roles
import evallo_filter
import pending_action
import task_changes
from parsing import words_for_number
from tools import Permission, tool

TOKEN_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "token.json")
_SCOPES = ["https://www.googleapis.com/auth/calendar"]
_WRITE_CALENDAR = "MILES"
# How many of his own events a listing names, and of events on calendars he
# follows. Ten of his own cut a week off at Friday morning on Sep 15 2026, after
# bills and birthdays took the slots, and said nothing about stopping.
_MAX_EVENTS = 25
_MAX_FOLLOWED = 10

# How far back a listing looks for events in the requested range that are
# already over. A day covers "the lesson I missed today" asked late at night.
_PASSED_LOOKBACK = datetime.timedelta(hours=24)

# Anything that pins a time of day. A phrase with none of these names a day.
_HAS_TIME = re.compile(
    r"\d\s*(am|pm)\b|\d:\d\d|\bnoon\b|\bmidnight\b|\bnow\b|\bhours?\b|\bminutes?\b|\dt\d",
    re.IGNORECASE)


# dateparser reads a bare number as a month. Measured Sep 16 2026 against the
# pinned version: "wednesday at 4" parsed to April 15 2027 and "5" to May, so a
# lookup searched a day in 2027 and found nothing, and a move would have proposed
# May 2027 at the event's old time. When he is talking about his day, a number
# after "at", or a phrase that is nothing but a number, is a clock time. Written
# out as one before dateparser sees it.
_BARE_HOUR_AFTER_AT = re.compile(r"\bat\s+(\d{1,2})(?![\d:]|\s*(?:am|pm))", re.I)
_BARE_HOUR_ALONE = re.compile(r"^\s*(\d{1,2})\s*$")

# Anything that says which half of the day is meant. am and pm are matched after
# a digit as well as after a space, since "4pm" has no word boundary before "pm".
_MERIDIEM = re.compile(r"(?<![a-z])(am|pm|a\.m\.?|p\.m\.?)\b|"
                       r"\b(noon|midnight|morning|afternoon|evening|tonight|night)\b", re.I)

# A clock face, once bare hours are written out. "in 30 minutes" pins a time
# too, but it has no half of the day to get wrong.
_CLOCK = re.compile(r"\b\d{1,2}:\d\d\b")


def _as_clock_time(phrase):
    """Bare hours written as clock times, so dateparser cannot read one as a month."""
    phrase = _BARE_HOUR_ALONE.sub(lambda m: f"{m.group(1)}:00", phrase)
    return _BARE_HOUR_AFTER_AT.sub(lambda m: f"at {m.group(1)}:00", phrase)


def _bare_clock(phrase):
    """Whether the phrase pins a time but never says which half of the day."""
    return bool(_CLOCK.search(_as_clock_time(phrase))) and not _MERIDIEM.search(phrase)


def _other_reading(when):
    """The same clock face twelve hours away, or None when there is only one reading."""
    return when + datetime.timedelta(hours=12) if 1 <= when.hour <= 11 else None


def _nearest_reading(when, reference):
    """Which reading of a bare time he meant, judged by the time he is moving away
    from: a 4 PM lesson moved to "3" is 3 PM, and a 9 AM class moved to "8" is 8 AM.

    A guess rather than knowledge, which is why it is allowed: the change is
    staged and read back word for word, so a wrong reading costs one sentence
    instead of landing on the calendar."""
    other = _other_reading(when)
    if other is None:
        return when
    minutes = lambda dt: dt.hour * 60 + dt.minute
    target = minutes(reference)
    return min((when, other), key=lambda candidate: abs(minutes(candidate) - target))


def _waking_reading(when):
    """A new event at a bare hour. Nothing to compare against, so 1 to 6 is the
    afternoon and 7 to 12 is the morning, which is how he says his own day. An
    addition is read back and undone with one sentence."""
    return when + datetime.timedelta(hours=12) if 1 <= when.hour <= 6 else when


# Words that make a new time relative to today rather than to the event being
# moved. Without one, "4pm" means 4pm on the event's own day.
_RELATIVE_TO_NOW = re.compile(r"\b(today|tonight|tomorrow|now|next|this|in \d+)\b",
                              re.IGNORECASE)


class WhenError(ValueError):
    """A time phrase that could not be used. Raised so Nova hears why."""


class EventLookupError(ValueError):
    """No single event matched. The message says what is there instead, so Nova
    can ask rather than guess."""


class EvalloProtectedError(EventLookupError):
    """The event belongs to Evallo and is never written. A subclass of
    EventLookupError so every caller that already reports a refused lookup
    reports this too."""


# Private extended properties Evallo's two way sync puts on the tutoring
# sessions it writes into his primary calendar. Changing or deleting such an
# event from here could cancel a real session in Evallo, so no write path may
# touch one. A second check, independent of the MILES only rule.
EVALLO_KEYS = ("evalloEvent", "evalloSessionId", "orgId")


def _visible(items):
    """Raw events through the Evallo filter, for the lookups that do not go
    through _fetch_events: another tutor's session is gone, and an uncertain one
    is an anonymous block. The same view every read path gets."""
    state = evallo_filter.load_state()
    now = evallo_filter.now_utc()
    return [v for v in (evallo_filter.view(e, state, now)[0] for e in items) if v is not None]


def _safe_title(event):
    """The title to quote about an Evallo event: his own session keeps its
    name, anything else the anonymous label, so a refusal never repeats a name
    the filter would have hidden."""
    shown = _visible([event])
    return shown[0].get("summary", "That event") if shown else evallo_filter.ANONYMOUS_TITLE


def _guard_not_evallo(calendar_id, event_id, event=None):
    """Fetch the event now and refuse, writing nothing, if it carries any
    Evallo private property. Every delete and patch goes through here before
    the API write call. An event already gone (404 or 410) has nothing to
    protect; the write itself will say so.

    Always fetched at write time. `event` is accepted so older callers keep
    working but is never trusted: a copy read earlier can be stale, or partial
    (a list result without extendedProperties), and the check is only worth
    anything against what Google holds at the moment of the write."""
    try:
        event = _service().events().get(calendarId=calendar_id, eventId=event_id).execute()
    except HttpError as exc:
        if exc.status_code in (404, 410):
            return None
        raise
    _refuse_evallo(event)
    return event


def _refuse_evallo(event):
    private = (event.get("extendedProperties") or {}).get("private") or {}
    if any(key in private for key in EVALLO_KEYS):
        raise EvalloProtectedError(
            f"{_safe_title(event)} is an Evallo tutoring session, synced "
            "two ways with Evallo, so it is never changed or deleted from here. Nothing "
            "was changed.")


class EventChanged(EventLookupError):
    """Google answered 412: the event changed between the check and the write,
    so the write did not happen."""


def _if_match(request, event):
    """Make the write conditional on the version that was checked: Google
    refuses it (412) when the event changed since, such as an Evallo property
    added by its sync after the guard read it (review, Nov 30 2026)."""
    etag = (event or {}).get("etag")
    if etag:
        request.headers["If-Match"] = etag
    return request


def _execute_write(request):
    try:
        return request.execute()
    except HttpError as exc:
        if exc.status_code == 412:
            raise EventChanged("That event changed since it was checked, so nothing was changed.") from None
        raise


def _write_patch(calendar_id, event_id, body, event=None):
    """The one place an event is patched. Guarded first, and conditional on
    the version the guard read."""
    checked = _guard_not_evallo(calendar_id, event_id, event)
    request = _service().events().patch(calendarId=calendar_id, eventId=event_id, body=body)
    _execute_write(_if_match(request, checked))


def _write_delete(calendar_id, event_id, event=None):
    """The one place an event is deleted. Guarded first, and conditional on
    the version the guard read."""
    checked = _guard_not_evallo(calendar_id, event_id, event)
    request = _service().events().delete(calendarId=calendar_id, eventId=event_id)
    _execute_write(_if_match(request, checked))


def placement_write(event_id, key, value, *, start=None, end=None, delete=False):
    """Move (start, end) or delete one placement block, only when it is provably
    that block. One read of the raw event from the MILES calendar checks both
    the placement tag (key = value) and the Evallo properties, and the write is
    conditional on that read's etag, so neither can change between the check
    and the write (review, Nov 30 2026). Returns "done", "gone" (not there) or
    "not_ours" (no exact tag), and raises EvalloProtectedError, EventChanged
    (412, nothing written) or the API's own error."""
    service = _service()
    miles_id = _miles_calendar_id(service)
    if miles_id is None:
        return "gone"
    try:
        event = service.events().get(calendarId=miles_id, eventId=event_id).execute()
    except HttpError as exc:
        if exc.status_code in (404, 410):
            return "gone"
        raise
    if not event or event.get("status") == "cancelled":
        return "gone"
    _refuse_evallo(event)
    private = (event.get("extendedProperties") or {}).get("private") or {}
    if private.get(key) != value:
        return "not_ours"
    if not event.get("etag"):
        # Without a version the write could not be made conditional.
        raise EventChanged("That event has no version to check, so nothing was changed.")
    if delete:
        request = service.events().delete(calendarId=miles_id, eventId=event_id)
    else:
        body = {"start": {"dateTime": _local(start).astimezone().isoformat()},
                "end": {"dateTime": _local(end).astimezone().isoformat()}}
        request = service.events().patch(calendarId=miles_id, eventId=event_id, body=body)
    try:
        _execute_write(_if_match(request, event))
    except HttpError as exc:
        if exc.status_code in (404, 410):
            return "gone"
        raise
    return "done"


# ── time, resolved in code ──

def parse_when(phrase, now=None):
    """(naive local datetime, whether the phrase gave a time of day).

    Naive local because every phrase he says is local; conversion to UTC
    happens once, at the API boundary."""
    now = now or datetime.datetime.now()
    # The phrase he said is kept for the error message; dateparser gets the one
    # with bare hours written out.
    said, phrase = phrase, _as_clock_time(phrase)
    parsed = dateparser.parse(phrase, settings={"PREFER_DATES_FROM": "future",
                                                "RELATIVE_BASE": now})
    if parsed is None:
        raise WhenError(f"could not read {said!r} as a time; use a day and a "
                        f"clock time, like 'monday at 3pm'")
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone().replace(tzinfo=None)
    has_time = bool(_HAS_TIME.search(phrase))

    # Today's weekday with a time still ahead means today. Just after midnight on
    # Monday Sep 14 2026, "monday at 1pm" preferred the future and became the
    # 21st, and a career fair went on the wrong week. Only with a time: a bare
    # "sunday" said on a Sunday still means next week, which is what "plan
    # through sunday" needs. A time already gone today still rolls forward.
    today_name = now.strftime("%A").lower()
    if (has_time and (parsed.date() - now.date()).days == 7
            and not re.search(r"\bnext\b", phrase, re.I)
            and re.search(rf"\b{today_name}\b", phrase, re.I)):
        same_day = parsed - datetime.timedelta(days=7)
        if same_day >= now:
            parsed = same_day
    return parsed, has_time


def _start_of_day(dt):
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


def _end_of_day(dt):
    return dt.replace(hour=23, minute=59, second=59, microsecond=0)


def _named_day_base(phrase, day, now):
    """Where a range end is read from. A bare "monday" is midnight Monday, so at
    12:49 AM on a Monday it had passed and meant the Monday after; on Sep 28 2026
    "Monday" to "Sunday" ran backwards and a plan was refused. Read from a
    minute before day began, day's own weekday is that day: the start reads from
    today, and the end from the start's day, so "monday" to "sunday" said on a
    Sunday is still the week ahead. Relative words still count from now."""
    if _RELATIVE_TO_NOW.search(phrase):
        return now
    return _start_of_day(day) - datetime.timedelta(minutes=1)


def resolve_window(time_min, time_max, now=None):
    """Start and end of a listing, as naive local datetimes. end may be None,
    meaning no upper bound."""
    now = now or datetime.datetime.now()
    start, start_has_time = (parse_when(time_min, _named_day_base(time_min, now, now))
                             if time_min else (now, True))
    if not start_has_time:
        start = _start_of_day(start)

    if time_max:
        end, end_has_time = parse_when(time_max, _named_day_base(time_max, start, now))
        if not end_has_time:
            end = _end_of_day(end)
    elif not start_has_time:
        # "what's on tomorrow" is about tomorrow, not tomorrow onward.
        end = _end_of_day(start)
    else:
        end = None

    if end is not None and end <= start:
        raise WhenError("the end of that range is not after its start; give "
                        "both ends in full, like 'monday at 9am' and 'monday at 5pm'")
    return start, end


def _utc(dt):
    return dt.astimezone(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def _spoken(dt):
    """Local and readable, so the model never converts a UTC offset in its head."""
    return dt.astimezone().strftime("%A %B %-d at %-I:%M %p")


def _clock(dt):
    """"4 PM", "4:30 PM". The minutes only when they carry information."""
    return dt.strftime("%-I:%M %p").replace(":00", "")


def _soundex(word):
    """The classic four character sound code: similar sounding names share one.

    Used only to decide when a rename has to be spelled out loud. "Charlie" and
    "Charley" are both C640, and read back as "rename Charlie to Charley" they
    sounded identical, so he could not hear what was being confirmed."""
    codes = {**dict.fromkeys("bfpv", "1"), **dict.fromkeys("cgjkqsxz", "2"),
             **dict.fromkeys("dt", "3"), "l": "4", **dict.fromkeys("mn", "5"), "r": "6"}
    letters = [ch for ch in word.lower() if ch.isalpha()]
    if not letters:
        return ""
    result, last = letters[0].upper(), codes.get(letters[0], "")
    for ch in letters[1:]:
        code = codes.get(ch, "")
        if code and code != last:
            result += code
        if ch not in "hw":
            last = code
    return (result + "000")[:4]


def _letters(text):
    return " ".join(ch.upper() for ch in text if ch.isalpha())


def _spelled_difference(old, new):
    """Only the letters that changed: "E Y instead of I E" for Charlie to Charley.

    Spelling the whole word, "C, H, A, R, L, E, Y", was more than he needed to
    hear. The shared start and end are left out; a change longer than four
    letters is spelled whole, since a description of it would be no shorter."""
    o, n = old.casefold(), new.casefold()
    start = 0
    while start < min(len(o), len(n)) and o[start] == n[start]:
        start += 1
    end = 0
    while end < min(len(o), len(n)) - start and o[len(o) - 1 - end] == n[len(n) - 1 - end]:
        end += 1
    old_mid, new_mid = old[start:len(old) - end], new[start:len(new) - end]
    if len(new_mid) > 4 or len(old_mid) > 4:
        return f"spelled {_letters(new)}"
    if not old_mid:
        return f"with an added {_letters(new_mid)}"
    if not new_mid:
        return f"without the {_letters(old_mid)}"
    return f"{_letters(new_mid)} instead of {_letters(old_mid)}"


def _spelling_note(old_title, new_title):
    """", E Y instead of I E" for each changed word that sounds like the word it
    replaced, and nothing when the change can be heard."""
    old_words, new_words = old_title.split(), new_title.split()
    notes = [_spelled_difference(old, new) for old, new in zip(old_words, new_words)
             if old.casefold() != new.casefold() and _soundex(old) == _soundex(new)]
    return "".join(f", {note}" for note in notes)


def _title(text):
    """"career fair" becomes "Career Fair". Only an all lowercase title changes;
    one he capitalized himself, like "Isaiah lesson", is his to keep."""
    return string.capwords(text) if text == text.lower() else text


def _length_words(minutes):
    """"90 minutes", but "5 hours" rather than "300 minutes", which is arithmetic
    he should not have to do by ear."""
    if minutes < 120:
        return f"{minutes} minutes"
    hours, rest = divmod(minutes, 60)
    if rest == 0:
        return f"{hours} hours"
    if rest == 30:
        return f"{hours} and a half hours"
    return f"{hours} hours {rest} minutes"


def _day_words(dt, now):
    """The shortest unambiguous name for a day, as a person would say it."""
    days = (dt.date() - now.date()).days
    if days == 0:
        return "today"
    if days == 1:
        return "tomorrow"
    if 1 < days < 7:
        return dt.strftime("%A")
    return dt.strftime("%A %B %-d")


def _on_day(dt, now):
    words = _day_words(dt, now)
    return words if words in ("today", "tomorrow") else f"on {words}"


def _ask(question):
    """What a proposal returns to the model.

    The question is built here, not left to the model. Asked to "read back the
    old and the new", it read back both in full, with dates, after already
    announcing the change before the call: a confirmation nobody wanted to sit
    through, recorded Sep 13 2026."""
    return (f"Nothing has changed yet. Ask Lethanial exactly this, with nothing "
            f"added before or after: {question} Then end your turn. When he "
            f"answers, call confirm_pending_action. If you proposed several changes "
            f"this turn, this question covers all of them; ask only the one from "
            f"your last result.")


def _event_start(event):
    """An aware datetime for sorting. All day events carry a bare date, which is
    local midnight; comparing raw strings misorders events whose offsets differ."""
    raw = event["start"].get("dateTime") or event["start"].get("date")
    return datetime.datetime.fromisoformat(raw).astimezone()


def _event_line(event, calendar_name=None):
    """One event as the model sees it.

    An all day event gets its day and nothing else. Labelled "all day", Nova
    read the label out: "David's birthday is all day". A birthday is not a block
    of time, it is a thing true of that day. The calendar name is only kept for
    calendars he follows, where "UF IEEE" is useful context; on his own calendar
    it was his email address, read aloud as noise."""
    title = event.get("summary", "Untitled")
    source = f" ({calendar_name})" if calendar_name else ""
    if "date" in event["start"]:
        return f"{_event_start(event).strftime('%A %B %-d')}: {title}{source}"
    return f"{_spoken(_event_start(event))}: {title}{source}"


def merge_busy(blocks):
    """Overlapping (start, end) blocks collapsed into one. With nine calendars,
    a class and a meeting in the same hour are two blocks for one busy hour."""
    merged = []
    for start, end in sorted(blocks):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def free_gaps(busy, start, end):
    """The complement of merged busy blocks inside [start, end]. Arithmetic, so
    it is done here rather than left to the model."""
    gaps, cursor = [], start
    for busy_start, busy_end in busy:
        if busy_start > cursor:
            gaps.append((cursor, min(busy_start, end)))
        cursor = max(cursor, busy_end)
    if cursor < end:
        gaps.append((cursor, end))
    return [(a, b) for a, b in gaps if b > a]


# ── Google ──

def _service():
    if headless():
        from dev_providers import calendar

        return calendar()
    return _live_service()


def _live_service():
    refuse_live("Google Calendar")
    if not os.path.exists(TOKEN_FILE):
        raise FileNotFoundError("no Google token; run scripts/google_auth.py")
    creds = Credentials.from_authorized_user_file(TOKEN_FILE, _SCOPES)
    return build("calendar", "v3", credentials=creds, cache_discovery=False)


# The calendar list barely changes and cost 497ms a call, every calendar question.
_CALENDAR_LIST_TTL_S = 300
_calendar_cache = {}


def _calendars(service):
    """Every calendar on his list, as {id: (name, selected, owned)}, remembered
    for a few minutes. See _fetch_calendars for what the entries mean."""
    now = time.monotonic()
    if _calendar_cache and now - _calendar_cache["at"] < _CALENDAR_LIST_TTL_S:
        return _calendar_cache["value"]
    value = _fetch_calendars(service)
    _calendar_cache.update(at=now, value=value)
    return value


def _fetch_calendars(service):
    """Every calendar on his list, paged, as {id: (name, selected, owned)}.

    owned is Google's own accessRole, not a list of names kept here. His primary
    calendar and MILES are "owner"; club and event calendars he subscribed to
    are "reader". That line is exactly the one between things he has committed
    to and things he could go to, so a new club calendar lands on the right side
    without anyone editing this file."""
    found, page = {}, None
    while True:
        result = service.calendarList().list(pageToken=page).execute()
        for item in result.get("items", []):
            selected = item.get("selected", False) or item.get("primary", False)
            owned = item.get("accessRole") == "owner"
            found[item["id"]] = (item.get("summary", "Unknown calendar"), selected, owned)
        page = result.get("nextPageToken")
        if not page:
            return found


def _selected(service):
    return {cid: name for cid, (name, selected, _) in _calendars(service).items() if selected}


class CalendarAmbiguous(EventLookupError):
    """Which calendar is MILES cannot be told for certain, so nothing is
    written anywhere (review, Nov 30 2026)."""


def _designated_miles_id():
    """The MILES calendar id he designated: MILES_CALENDAR_ID, else the one
    calendar given the role "miles" in the private roles file. None when none
    is designated. Two designated ids are refused."""
    import config
    chosen = os.environ.get("MILES_CALENDAR_ID") or None
    if chosen:
        return chosen
    marked = [cid for cid, role in config.CALENDAR_ROLES.items() if role == "miles"]
    if len(marked) > 1:
        raise CalendarAmbiguous("More than one calendar is marked as MILES, so nothing was changed.")
    return marked[0] if marked else None


def _miles_calendar_id(service):
    """The id of his MILES calendar, or None when he has none.

    By its designated id when one is set: then only that id, and only while
    he owns it. Without one, by name, but only a calendar he owns, and only
    when exactly one is named MILES: a writable shared calendar with the same
    name never wins, and two of his own raise CalendarAmbiguous instead of
    picking the first, so no write goes to the wrong calendar (review, Nov 30 2026)."""
    calendars = _calendars(service)
    designated = _designated_miles_id()
    if designated is not None:
        entry = calendars.get(designated)
        if entry is None or not entry[2]:
            raise CalendarAmbiguous("The designated MILES calendar is not one of his own calendars, "
                                    "so nothing was changed.")
        return designated
    found = [cid for cid, (name, _, owned) in calendars.items() if name == _WRITE_CALENDAR and owned]
    if len(found) > 1:
        raise CalendarAmbiguous("He has more than one calendar named MILES, so nothing was changed.")
    return found[0] if found else None


def _miles_id_for_reading(service):
    """The MILES id for a read that only marks what is editable (the app's
    week, which calendars count as busy). When MILES is ambiguous the read
    still works, with nothing editable, instead of failing whole; every write
    and every MILES only read still raises CalendarAmbiguous."""
    try:
        return _miles_calendar_id(service)
    except CalendarAmbiguous as exc:
        print(f"MILES calendar unclear: {exc}", flush=True)
        return None


def _write_calendar_id(service):
    """Created on first use by create. Edit and delete never create it: with no
    MILES calendar there is nothing of Nova's to change.

    Never while any calendar named MILES is on his list, his own or not (a
    calendar shared to him, or one the Pi's login does not own): a second MILES
    would take every new block, and the first one's blocks would be lost to
    MILES (second review, Nov 30 2026). That raises CalendarAmbiguous and
    writes nothing."""
    existing = _miles_calendar_id(service)
    if existing:
        return existing
    if any(name == _WRITE_CALENDAR for name, _, _ in _calendars(service).values()):
        raise CalendarAmbiguous("There is a calendar named MILES that isn't his own, so I didn't make "
                                "another one. Nothing was changed. Set MILES_CALENDAR_ID to the MILES "
                                "calendar to use.")
    created =service.calendars().insert(body={"summary": _WRITE_CALENDAR}).execute()["id"]
    # The remembered list does not have it yet.
    _calendar_cache.clear()
    return created


class FetchResult(list):
    """The (calendar id, items, error) triples, with `outcome`: the evallo_filter
    status of the one state this read used (active, stale, off or unreadable)."""
    outcome = None


def _fetch_events(queries, state=None):
    """Run several events().list queries at once, as (calendar id, items, error).

    Every item passes evallo_filter.keep, so no read path can see an Evallo event
    that is not his. The state is read once per call (or passed in by a caller
    that makes several reads for one answer), and the result carries its outcome.

    One after another, nine calendars took 1621ms, measured Sep 13 2026, against
    279ms for the slowest alone. The Google client is not safe to share between
    threads, because its HTTP connection is not, so each worker builds its own,
    which costs about 3ms."""
    now = evallo_filter.now_utc()
    state = state if state is not None else evallo_filter.load_state()
    outcome = evallo_filter.status(state, now)
    evallo_filter.record(outcome)

    def run(query):
        try:
            # Page through nextPageToken: a calendar with more than one page of
            # events in the window (a busy tutoring week) used to be cut at the
            # first page without a word, so busy time was quietly missing.
            service, items, token = _service(), [], None
            while True:
                page = service.events().list(**query, **({"pageToken": token} if token else {})).execute()
                items += page.get("items", [])
                token = page.get("nextPageToken")
                if not token:
                    break
            items = [v for v in (evallo_filter.view(e, state, now)[0] for e in items)
                     if v is not None]
            return query["calendarId"], items, None
        except Exception as exc:
            return query["calendarId"], None, exc

    result = FetchResult()
    result.outcome = outcome
    if not queries:
        return result
    with ThreadPoolExecutor(max_workers=min(len(queries), 10)) as pool:
        result.extend(pool.map(run, queries))
    return result


# ── the app's view ──
# Structured versions of what Nova reads, for the app's calendar screen. Edits
# made by tapping happen at once and only on the MILES calendar, the same rule
# Nova follows. They are not added to Nova's undo, which groups changes by
# conversation turn: a tap is not a turn, and a spoken undo would otherwise take
# back whatever Nova last did alongside it.

def events_for_app(start, end):
    """Every selected calendar's events in a window, soonest first, as data.

    editable is true only for the MILES calendar. unreadable names calendars
    that failed, so the app can say so rather than show a quietly short week."""
    service = _service()
    miles_id = _miles_id_for_reading(service)
    calendars = {cid: (name, owned) for cid, (name, selected, owned)
                 in _calendars(service).items() if selected}
    queries = [{"calendarId": cid, "timeMin": _utc(start), "timeMax": _utc(end),
                "singleEvents": True, "orderBy": "startTime", "maxResults": 250}
               for cid in calendars]
    events, unreadable = [], []
    for cid, items, error in _fetch_events(queries):
        name, owned = calendars[cid]
        if error is not None:
            unreadable.append(name)
            continue
        for event in items:
            first, last, all_day = _event_bounds(event)
            events.append({
                "id": event["id"],
                "calendar": name,
                "title": event.get("summary", "Untitled"),
                # An all day event is a date, not a moment; a timed one carries
                # its offset so the phone never guesses a timezone.
                "start": first.date().isoformat() if all_day else first.astimezone().isoformat(),
                "end": last.date().isoformat() if all_day else last.astimezone().isoformat(),
                "all_day": all_day,
                "mine": owned,
                "editable": cid == miles_id,
                "repeating": bool(event.get("recurringEventId")),
                # What the nightly review needs to classify an event: which
                # calendar it is on, which series it belongs to (an instance of
                # a repeating event carries its parent's id), and whether it
                # blocks time at all.
                "calendar_id": cid,
                "description": event.get("description"),
                "series_id": event.get("recurringEventId") or event["id"],
                "transparent": event.get("transparency") == "transparent",
                "declined": any(a.get("self") and a.get("responseStatus") == "declined"
                                for a in event.get("attendees", [])),
            })
    events.sort(key=lambda e: (e["start"][:10], not e["all_day"], e["start"]))
    return {"events": events, "unreadable": unreadable}


def _miles_event(service, event_id):
    """(calendar id, event) for an id on the MILES calendar, or a lookup error.

    Fetched from the MILES calendar by id, so an id from any other calendar is
    simply not found there. The write rule is enforced by where this looks."""
    miles_id = _miles_calendar_id(service)
    if miles_id is None:
        raise EventLookupError("there is no MILES calendar, so there is nothing to change")
    try:
        event = service.events().get(calendarId=miles_id, eventId=event_id).execute()
    except HttpError as exc:
        if exc.status_code in (404, 410):
            raise EventLookupError("that event is not on the MILES calendar") from exc
        raise
    shown = _visible([event])
    if not shown:
        raise EventLookupError("that event is not on the MILES calendar")
    return miles_id, shown[0]


def _local(moment):
    """A datetime from the app as naive local time, which is what every other
    time in this module is."""
    return moment.astimezone().replace(tzinfo=None) if moment.tzinfo else moment


def change_event_for_app(event_id, title=None, start=None, end=None):
    """A tap edit: a new title, start or end, at once. A new start alone keeps
    the length, the same as "move it to 4" does by voice."""
    service = _service()
    calendar_id, event = _miles_event(service, event_id)
    old_start, old_end, all_day = _event_bounds(event)
    body = {}
    if title is not None:
        if not title.strip():
            raise WhenError("a title cannot be empty")
        # As typed. _title capitalizes because transcripts arrive lowercase; a
        # title he typed is already the way he wants it.
        body["summary"] = title.strip()
    if start is not None or end is not None:
        if all_day:
            raise WhenError("that is an all day event; only its title can be changed")
        new_start = _local(start) if start is not None else old_start
        new_end = _local(end) if end is not None else new_start + (old_end - old_start)
        if new_end <= new_start:
            raise WhenError("an event has to end after it starts")
        body["start"] = {"dateTime": new_start.astimezone().isoformat()}
        body["end"] = {"dateTime": new_end.astimezone().isoformat()}
    if not body:
        raise WhenError("nothing to change; give a title, start or end")
    return _patch_event(calendar_id, event_id, body,
                        body.get("summary", event.get("summary", "Untitled")), event)


def delete_event_for_app(event_id):
    """A tap delete, at once. The app asks first, so there is no second question."""
    service = _service()
    calendar_id, event = _miles_event(service, event_id)
    return _delete_event(calendar_id, event_id, event.get("summary", "Untitled"), event)


def _words(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def _event_bounds(event):
    """(start, end, all_day) as naive local datetimes."""
    if "date" in event["start"]:
        return (datetime.datetime.fromisoformat(event["start"]["date"]),
                datetime.datetime.fromisoformat(event["end"]["date"]), True)
    local = lambda raw: datetime.datetime.fromisoformat(raw).astimezone().replace(tzinfo=None)
    return local(event["start"]["dateTime"]), local(event["end"]["dateTime"]), False


def _label(event):
    """A full description, for lookup errors the model reasons over rather than
    speaks. Spoken confirmations use the short questions instead."""
    start, end, all_day = _event_bounds(event)
    title = event.get("summary", "Untitled")
    if all_day:
        return f"'{title}' on {start.strftime('%A %B %-d')}, all day"
    label = f"'{title}' on {_spoken(start)} until {end.strftime('%-I:%M %p')}"
    if event.get("recurringEventId"):
        # Only the instance id is ever used, so only that occurrence changes.
        # Said out loud, because "delete gym monday" could mean the series.
        label += ", only that one occurrence of a repeating event"
    return label


def _find_miles_event(service, title, day, now, nearby=False):
    """The one MILES calendar event matching a title on a day.

    Searched by title and day rather than by event id, because only what Nova
    says reaches the conversation history. The ids in a listing are gone by the
    next turn, so a tool that took an id would be asking the model to invent
    one. A time in the day phrase narrows two events with the same title.

    nearby widens the search to the week around that day when nothing matches on
    it. Sep 15 2026: his Andrew lesson was on Thursday, he said Wednesday, and
    the dead end became "Andrew's lessons aren't on your MILES calendar yet",
    which sent the conversation looking for a calendar rather than a day. Only
    changes pass it. A delete stays on the day he named, because reaching a day
    he did not say to destroy something is a different risk from moving it."""
    when, has_time = parse_when(day, now)
    calendar_id = _miles_calendar_id(service)
    if calendar_id is None:
        raise EventLookupError("there is no MILES calendar yet, so there is no event Nova can change")

    items = service.events().list(
        calendarId=calendar_id, timeMin=_utc(_start_of_day(when)),
        timeMax=_utc(_end_of_day(when)), singleEvents=True, orderBy="startTime",
    ).execute().get("items", [])
    items = _visible(items)

    wanted = set(_words(title))
    matches = [e for e in items if wanted and wanted <= set(_words(e.get("summary", "")))]
    if has_time:
        # Either reading, when he never said which: "monday at 4" is as likely to
        # mean the 4 PM lesson as a 4 AM one he does not have.
        times = {when.time()}
        other = _other_reading(when) if _bare_clock(day) else None
        if other is not None:
            times.add(other.time())
        matches = [e for e in matches
                   if not _event_bounds(e)[2] and _event_bounds(e)[0].time() in times]

    if len(matches) == 1:
        return calendar_id, matches[0]

    day_name = when.strftime("%A %B %-d")
    if not matches and nearby:
        near = _matching_that_week(service, calendar_id, wanted, when)
        if len(near) == 1:
            return calendar_id, near[0]
        if near:
            options = "; ".join(_label(e) for e in near)
            raise EventLookupError(
                f"no event matching {title!r} on {day_name}, and {len(near)} that "
                f"week: {options}. If he asked for each of them to change, call again "
                f"once for each, with its day and time. Otherwise ask him which one.")
    if not matches:
        there = "; ".join(_label(e) for e in items) or "nothing"
        raise EventLookupError(
            f"no event matching {title!r} on the MILES calendar on {day_name}. "
            f"That day it has: {there}. Only MILES calendar events can be changed.")
    options = "; ".join(_label(e) for e in matches)
    raise EventLookupError(
        f"{len(matches)} events match {title!r} on {day_name}: {options}. If he "
        f"asked for each of them to change, call again once for each, with its time, "
        f"like 'monday at 3pm'. Otherwise ask him which one.")


def _matching_that_week(service, calendar_id, wanted, when):
    """Events matching the title within a week either side of the day he named."""
    items = service.events().list(
        calendarId=calendar_id,
        timeMin=_utc(_start_of_day(when - datetime.timedelta(days=7))),
        timeMax=_utc(_end_of_day(when + datetime.timedelta(days=7))),
        singleEvents=True, orderBy="startTime",
    ).execute().get("items", [])
    items = _visible(items)
    return [e for e in items if wanted <= set(_words(e.get("summary", "")))]


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday",
             "saturday", "sunday")

# An explicit date wins over a weekday: "tuesday september 22" means the 22nd.
_HAS_DATE = re.compile(
    r"\b(jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d"
    r"|\bmay\s+\d|\d{1,2}/\d{1,2}|\d{4}-\d{2}-\d{2}", re.I)


def _named_weekday(phrase):
    for index, name in enumerate(_WEEKDAYS):
        if re.search(rf"\b{name}\b", phrase, re.I):
            return index
    return None


def _same_week_day(weekday, old_start, clock, now):
    """The named weekday nearest the event, which is the one in its own week.

    Read from the event's day, dateparser's "prefer the future" sent a Thursday
    lesson moved to "wednesday" six days forward, to the Wednesday after, on
    Sep 16 2026 the day after the test the lesson was for. A person moving an
    event to "wednesday" means the one beside it. If that one has already
    passed, the next is meant."""
    ahead = (weekday - old_start.weekday()) % 7
    after = old_start.date() + datetime.timedelta(days=ahead)
    before = after - datetime.timedelta(days=7)
    nearest, other = (before, after) if 7 - ahead < ahead else (after, before)
    chosen = datetime.datetime.combine(nearest, clock)
    return chosen if chosen >= now else datetime.datetime.combine(other, clock)


def _resolve_new_start(phrase, old_start, now):
    """Where a moved event lands.

    Read relative to the event's own day unless the phrase names today,
    tomorrow and the like, so "4pm" stays on that day instead of meaning the
    next 4pm from now. A day with no time keeps the event's time, so "move it
    to tuesday" does not land at midnight."""
    relative = _RELATIVE_TO_NOW.search(phrase)
    base = now if relative else _start_of_day(old_start)
    when, has_time = parse_when(phrase, base)
    if not has_time:
        when = datetime.datetime.combine(when.date(), old_start.time())
    elif _bare_clock(phrase):
        when = _nearest_reading(when, old_start)
    weekday = _named_weekday(phrase)
    if weekday is not None and not relative and not _HAS_DATE.search(phrase):
        when = _same_week_day(weekday, old_start, when.time(), now)
    return when


# ── tools ──

_WINDOW_HELP = (
    "Give times as a day and a clock time, like 'monday at 9am'. A bare day like "
    "'tomorrow' means that whole day."
)


@tool(
    name="get_upcoming_events",
    description=(
        "Lethanial's upcoming events from now on, soonest first, with local "
        "times already worked out. His own events come first; events from club "
        "and event calendars he follows come separately and are not "
        "commitments. Call this when he asks what is on his calendar, what he "
        "has today or this week, or when something is. " + _WINDOW_HELP
    ),
    input_schema={
        "type": "object",
        "properties": {
            "time_min": {"type": "string", "description": "Optional start. Defaults to now."},
            "time_max": {"type": "string", "description": "Optional end."},
        },
        "required": [],
    },
    permission=Permission.READ,
    returns_to_model=True,
    min_tier="hokage",
)
def get_upcoming_events(time_min=None, time_max=None, now=None):
    now = now or datetime.datetime.now()
    start, end = resolve_window(time_min, time_max, now)
    # Upcoming means from now. Asked about his week at 7:34 PM, Nova passed the
    # bare date for today, which resolves to midnight, and read him the 3 PM and
    # 4:30 PM sessions he had already been to as if they were still ahead.
    # Google still returns an all day event that is under way, so today's
    # birthday survives the clamp.
    asked_from = start
    start = max(start, now)
    if end is not None and end <= start:
        return "That whole range has already passed."
    service = _service()

    mine, followed, unreadable = [], [], []
    calendars = {cid: (name, owned) for cid, (name, selected, owned)
                 in _calendars(service).items() if selected}
    # One state for the whole answer, so the note below describes exactly what
    # filtered the events listed, never a second read.
    state = evallo_filter.load_state()
    outcome = evallo_filter.status(state)
    queries = []
    for cid in calendars:
        # One more than the cap, so a listing can tell that it stopped short.
        query = {"calendarId": cid, "timeMin": _utc(start), "maxResults": _MAX_EVENTS + 1,
                 "singleEvents": True, "orderBy": "startTime"}
        if end is not None:
            query["timeMax"] = _utc(end)
        queries.append(query)
    for cid, items, error in _fetch_events(queries, state=state):
        name, owned = calendars[cid]
        if error is not None:
            # One broken shared calendar should not hide the others, but it is
            # named in the answer rather than dropped.
            unreadable.append(name)
            continue
        for event in items:
            if owned:
                mine.append((_event_start(event), _event_line(event)))
            else:
                followed.append((_event_start(event), _event_line(event, name)))

    if calendars and len(unreadable) == len(calendars):
        raise RuntimeError("could not read any calendar")

    mine.sort(key=lambda pair: pair[0])
    followed.sort(key=lambda pair: pair[0])
    lines = _already_over(calendars, asked_from, now, state=state)
    lines += ["His events:"]
    lines += [line for _, line in mine[:_MAX_EVENTS]] or ["Nothing on his own calendar."]
    if len(mine) > _MAX_EVENTS:
        lines.append(f"There are more of his events in this range than listed; "
                     f"ask again from {_spoken(mine[_MAX_EVENTS][0].replace(tzinfo=None))} "
                     f"to see the rest.")
    if followed:
        # Separated rather than dropped. He keeps club calendars so there is
        # something to go to when he wants it, not as a schedule to be read.
        lines += ["", "On calendars he follows, not commitments. Mention these only "
                      "if he asks what is going on or what he could do:"]
        lines += [line for _, line in followed[:_MAX_FOLLOWED]]
    if unreadable:
        lines.append(f"Could not read: {', '.join(unreadable)}.")
    evallo_note = evallo_filter.note(outcome)
    if evallo_note:
        lines = [evallo_note + ".", ""] + lines
    return "\n".join(lines)


def _already_over(calendars, asked_from, now, state=None):
    """His own events in the requested range that ended before now, as lines.

    The listing starts at now so a session he already went to is never read as
    ahead of him. On Sep 15 2026 that same rule hid the lesson he was asking to
    reschedule, because he had missed it earlier that evening, and Nova told him
    there was only one lesson that week. So what is over is listed, separately
    and said to be over, for at most the last day."""
    since = max(asked_from, now - _PASSED_LOOKBACK)
    if since >= now:
        return []
    queries = [{"calendarId": cid, "timeMin": _utc(since), "timeMax": _utc(now),
                "singleEvents": True, "orderBy": "startTime", "maxResults": _MAX_EVENTS}
               for cid, (_, owned) in calendars.items() if owned]
    over = []
    for _, items, error in _fetch_events(queries, state=state):
        for event in items or []:
            _, finish, all_day = _event_bounds(event)
            if not all_day and finish <= now:
                over.append((_event_start(event), _event_line(event)))
    if not over:
        return []
    over.sort(key=lambda pair: pair[0])
    return (["Already over, earlier in the range he asked about (he may want to "
             "move one he missed):"]
            + [line for _, line in over] + [""])


def reviewed_events(start, end):
    """events_for_app with each event classified by calendar_roles: its role,
    whether it counts as busy, and the mark the week view shows. What the
    nightly review reads, and what busy_blocks is built from.

    Reads the attending table, so an event he marked "I attend" is blocking."""
    import database
    with evallo_filter.collecting() as seen:
        window = events_for_app(start, end)
    # "evallo" is the status of the state that read used (not part of the app's
    # shape, which events_for_app keeps unchanged).
    return {"events": calendar_roles.annotate(window["events"], database.attending_set()),
            "unreadable": window["unreadable"], "evallo": evallo_filter.worst(seen)}


def busy_blocks(start, end, exclude_ids=()):
    """(merged busy blocks, names of calendars that could not be read) across
    every selected calendar between two local times. The blocks are aware
    datetimes. Raises when no calendar could be read, because an empty answer
    would read as a free day.

    Shared by check_calendar_freebusy and the nightly review's scheduling, so
    the two can never disagree about when he is busy. Roles apply here
    (calendar_roles.py): club events, holidays and likely cancelled classes are
    not busy unless he attends them. That changed check_calendar_freebusy on
    purpose, since a club talk he never goes to used to make him look busy.

    Built from the events themselves, not Google's freebusy answer, because a
    class on a break day has to be taken out of the busy time, and freebusy
    cannot say which event a block came from. A transparent (marked free) or
    declined event is skipped, as freebusy skipped it. exclude_ids leaves
    named events out, so a block being moved does not collide with itself.

    The list of events is the step any later filter belongs on (for example
    dropping tutoring events not in a verified set): it sits between
    reviewed_events and the blocks."""
    window = reviewed_events(start, end)
    unreadable = window["unreadable"]
    if unreadable and len(unreadable) >= len(_selected(_service())):
        raise RuntimeError("could not read any calendar")
    blocks = []
    for e in window["events"]:
        if not e["busy"] or e["id"] in exclude_ids:
            continue
        first = datetime.datetime.fromisoformat(e["start"])
        last = datetime.datetime.fromisoformat(e["end"])
        if e["all_day"]:
            first, last = first.astimezone(), last.astimezone()
        blocks.append((first, last))
    return merge_busy(blocks), unreadable


def get_miles_event(event_id):
    """One event from the MILES calendar as {id, title, start, end, all_day}
    with naive local times, or None when it is not there: never existed, was
    deleted (404 or 410) or is marked cancelled. Looks only on the MILES
    calendar, so an id from any other calendar is simply not found, and a
    block he deleted by hand reads as gone instead of as a block that exists."""
    service = _service()
    miles_id = _miles_calendar_id(service)
    if miles_id is None:
        return None
    try:
        event = service.events().get(calendarId=miles_id, eventId=event_id).execute()
    except HttpError as exc:
        if exc.status_code in (404, 410):
            return None
        raise
    if event.get("status") == "cancelled":
        return None
    shown = _visible([event])
    if not shown:
        return None
    event = shown[0]
    first, last, all_day = _event_bounds(event)
    return {"id": event["id"], "title": event.get("summary", "Untitled"),
            "start": first, "end": last, "all_day": all_day}


def move_miles_event(event_id, start, end, summary=None, description=None):
    """Change a block's time. The event must be on the MILES calendar, and the
    write goes only to the MILES calendar id; anything else raises
    EventLookupError and changes nothing."""
    service = _service()
    calendar_id, event = _miles_event(service, event_id)
    if event.get("status") == "cancelled":
        raise EventLookupError("that event is not on the MILES calendar")
    body = {"start": {"dateTime": _local(start).astimezone().isoformat()},
            "end": {"dateTime": _local(end).astimezone().isoformat()}}
    if summary:
        body["summary"] = summary
    if description:
        body["description"] = description
    _write_patch(calendar_id, event_id, body, event)


def delete_miles_event(event_id):
    """Remove a block from the MILES calendar. False when it was not there
    (already gone), so a task whose block he deleted can still be cleaned up;
    never touches another calendar."""
    service = _service()
    miles_id = _miles_calendar_id(service)
    if miles_id is None or get_miles_event(event_id) is None:
        return False
    try:
        _write_delete(miles_id, event_id)
    except HttpError as exc:
        # Gone between our look and the delete (a second tap, or he deleted it
        # in Google): the block is gone, which is what was asked.
        if exc.status_code in (404, 410):
            return False
        raise
    return True


@tool(
    name="check_calendar_freebusy",
    description=(
        "When Lethanial is busy and when he is free between two times, across "
        "every calendar he has selected, with overlapping events merged and the "
        "free gaps already computed. Call this when he asks if he is free, or "
        "before proposing a time for something new. Use the free list as given "
        "rather than working out gaps yourself. If the answer has no free list and "
        "says it cannot tell when he is free, a calendar that blocks his time "
        "could not be read: say exactly that, give only the busy times you were "
        "given, and never offer or guess free times. " + _WINDOW_HELP
    ),
    input_schema={
        "type": "object",
        "properties": {
            "time_min": {"type": "string", "description": "Start of the range."},
            "time_max": {"type": "string", "description": "End of the range."},
        },
        "required": ["time_min", "time_max"],
    },
    permission=Permission.READ,
    returns_to_model=True,
    min_tier="hokage",
)
def _unreadable_blocking(names):
    """Which of these unreadable calendars (by name) count toward busy time:
    MILES, and every calendar not classified as a club or holiday calendar."""
    if not names:
        return []
    service = _service()
    miles_id = _miles_id_for_reading(service)
    blocking = {name for cid, (name, _, _) in _calendars(service).items()
                if calendar_roles.role_of(cid, miles_id) == calendar_roles.BLOCKING}
    return [n for n in names if n in blocking]


def check_calendar_freebusy(time_min, time_max):
    start, end = resolve_window(time_min, time_max)
    busy, unreadable = busy_blocks(start, end)
    result = {
        "range": f"{_spoken(start)} to {_spoken(end)}",
        "busy": [{"from": _spoken(a), "until": _spoken(b)} for a, b in busy],
    }
    blocking_down = _unreadable_blocking(unreadable)
    if blocking_down:
        # A calendar that blocks his time could not be read, so any gap here may
        # be covered by an event nobody saw. No free list: busy only, and why.
        result["could_not_read"] = unreadable
        result["cannot_tell_free"] = (
            f"I cannot tell when he is free: {', '.join(blocking_down)} could not be read, "
            "so there may be events missing. Say that, and do not offer free times.")
        return result
    free = free_gaps(busy, start.astimezone(), end.astimezone())
    result["free"] = [{"from": _spoken(a), "until": _spoken(b)} for a, b in free]
    if unreadable:
        result["could_not_read"] = unreadable      # context only calendars: named, not blocking
    return result


@tool(
    name="create_calendar_event",
    description=(
        "Add a new event to Lethanial's MILES calendar right away. It is added "
        "immediately and read back to him word for word, and he can say undo. "
        "Say nothing before or after calling this. Call this when he asks you to "
        "schedule, book, or add something. start_time needs a day and a clock "
        "time, like 'tomorrow at 2pm'."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "Title of the event."},
            "start_time": {"type": "string", "description": "A day and a clock time."},
            "duration_minutes": {"type": "integer", "description": "Length in minutes."},
        },
        "required": ["summary", "start_time", "duration_minutes"],
    },
    permission=Permission.EXTERNAL_WRITE,
    returns_to_model=True,
    min_tier="hokage",
)
def create_calendar_event(summary, start_time, duration_minutes, now=None):
    now = now or datetime.datetime.now()
    start, has_time = parse_when(start_time, now)
    if not has_time:
        raise WhenError(f"{start_time!r} names a day but not a time; ask him what time")
    if _bare_clock(start_time):
        start = _waking_reading(start)
    if start < now:
        raise WhenError(f"{_spoken(start)} has already passed")
    if not isinstance(duration_minutes, int) or not 0 < duration_minutes <= 24 * 60:
        raise WhenError("duration_minutes must be between 1 and 1440")

    end = start + datetime.timedelta(minutes=duration_minutes)
    summary = _title(summary)
    # A time range rather than a length: "for 300 minutes" left him working out
    # when the career fair ended.
    finish = _clock(end) if end.date() == start.date() else f"{_day_words(end, now)} at {_clock(end)}"
    # Added at once since Sep 14 2026: he found a question before every addition
    # too much. Adding is the one change undo fully reverses, so moving,
    # renaming and deleting still ask.
    _insert_event(summary, start, end)
    said = f"Added {summary} {_on_day(start, now)} from {_clock(start)} to {finish}."
    pending_action.announce(said)
    return f"{said} This was read back to him word for word; he can say undo."


# What the most recent change did, so "undo that" can take it back as a whole:
# one event, every session of a plan, or several moves made at once. Each step is
# ((verb, title), reverse), the verb being what undo says it did. Additions went
# through here from Sep 14 2026; moves and deletes joined on Sep 16, when he said
# a question before each one was too much.
_UNDO_WINDOW_S = 30 * 60
_recent_changes = {}


def _record_change(verb, title, reverse):
    """Everything changed on one turn is one change, so a whole plan or batch
    undoes together while an earlier, separate change is left alone.

    The first step of a change also logs one row in the change log (task_changes,
    kind calendar), so "undo that" after a calendar change reaches this undo and
    an undo of an older task change stops at it. The row only points here: the
    steps themselves live in this process, and a restart loses them."""
    turn = pending_action.current_turn()
    if _recent_changes.get("turn") != turn:
        _recent_changes.update(turn=turn, at=time.monotonic(), steps=[], change_id=_log_change(title))
    _recent_changes["steps"].append(((verb, title), reverse))
    # Every callback that adds a step belongs to the one logged change, not just
    # the first, so a confirmation of several steps adds no summary row above it.
    task_changes.mark_logged()


def _log_change(title):
    try:
        return task_changes.log_summary("calendar", f"the calendar change to {title}", undoable=True)
    except Exception as exc:
        # The calendar write already happened; a log failure must not undo it
        # or hide it. Undo then has no row for it, which it reports as nothing
        # to undo rather than reaching past it.
        print(f"Calendar change not logged: {type(exc).__name__}", flush=True)
        return None


# What a deleted event needs to come back as itself. Not attendees or
# conference details: re-inserting those can send invitations or needs extra
# API flags, and MILES events are his own.
_RESTORABLE = ("summary", "description", "location", "start", "end",
               "colorId", "reminders", "transparency", "visibility")


def add_miles_event(summary, start, end, description=None, private=None):
    """Insert an event on the MILES calendar and return (calendar id, event id).

    The only write path for anything outside a voice turn, such as the nightly
    review's blocks. It is not added to the spoken undo, which groups changes
    by voice turn. The calendar id comes from _write_calendar_id and nowhere
    else, so this cannot write to any calendar but MILES.

    private is a dict of private extended properties (placement's tag, so a
    create whose answer was lost can be found again). An Evallo key is
    refused: nothing here may make an event look like Evallo's."""
    service = _service()
    body = {"summary": summary,
            "start": {"dateTime": start.astimezone().isoformat()},
            "end": {"dateTime": end.astimezone().isoformat()}}
    if description:
        body["description"] = description
    if private:
        if any(key in private for key in EVALLO_KEYS):
            raise ValueError("an Evallo property is never written")
        body["extendedProperties"] = {"private": {str(k): str(v) for k, v in private.items()}}
    calendar_id = _write_calendar_id(service)
    created = service.events().insert(calendarId=calendar_id, body=body).execute()
    return calendar_id, created.get("id")


def miles_event_private(event_id):
    """The private extended properties of one event on the MILES calendar, as
    a dict, or None when it is not there (never existed, deleted, cancelled,
    or on another calendar). Read only, and only from the MILES calendar."""
    service = _service()
    miles_id = _miles_calendar_id(service)
    if miles_id is None:
        return None
    try:
        event = service.events().get(calendarId=miles_id, eventId=event_id).execute()
    except HttpError as exc:
        if exc.status_code in (404, 410):
            return None
        raise
    if not event or event.get("status") == "cancelled":
        return None
    return dict((event.get("extendedProperties") or {}).get("private") or {})


def miles_events_tagged(key, value, start, end):
    """Ids of the MILES calendar events between two times whose private
    property `key` equals `value`, soonest first. The read back for a create
    whose answer was lost. Read only, and only the MILES calendar."""
    service = _service()
    miles_id = _miles_calendar_id(service)
    if miles_id is None:
        return []
    found, token = [], None
    while True:
        query = {"calendarId": miles_id, "timeMin": _utc(start), "timeMax": _utc(end),
                 "singleEvents": True, "privateExtendedProperty": f"{key}={value}"}
        page = service.events().list(**query, **({"pageToken": token} if token else {})).execute()
        for event in page.get("items", []):
            private = (event.get("extendedProperties") or {}).get("private") or {}
            # Checked here too: the filter is Google's, and the answer is only
            # trusted for what it holds.
            if event.get("status") != "cancelled" and private.get(key) == value:
                found.append(event)
        token = page.get("nextPageToken")
        if not token:
            break
    found.sort(key=lambda e: (e.get("start") or {}).get("dateTime", ""))
    return [event["id"] for event in found]


def miles_events_with_key(key, start, end):
    """{event id: (value, start)} of every MILES calendar event between two
    times that carries the private property `key`, whatever its value (start
    is an aware datetime). One read for placement to find its blocks that are
    gone and its copies that landed late. Read only, only the MILES calendar."""
    service = _service()
    miles_id = _miles_calendar_id(service)
    if miles_id is None:
        return {}
    found, token = {}, None
    while True:
        query = {"calendarId": miles_id, "timeMin": _utc(start), "timeMax": _utc(end), "singleEvents": True}
        page = service.events().list(**query, **({"pageToken": token} if token else {})).execute()
        for event in page.get("items", []):
            private = (event.get("extendedProperties") or {}).get("private") or {}
            if event.get("status") == "cancelled" or key not in private:
                continue
            raw = (event.get("start") or {}).get("dateTime")
            found[event["id"]] = (private[key], datetime.datetime.fromisoformat(raw) if raw else None)
        token = page.get("nextPageToken")
        if not token:
            break
    return found


def _insert_event(summary, start, end):
    """The actual write, remembered so it can be undone."""
    calendar_id, event_id = add_miles_event(summary, start, end)
    _record_change("Removed", summary, lambda: _write_delete(calendar_id, event_id))
    return f"Added {summary}."


_FIND_SCHEMA = {
    "title": {"type": "string",
              "description": "Words from the event's title, as he said them."},
    "day": {"type": "string",
            "description": "The day the event is on, like 'monday'. Add its time, "
                           "like 'monday at 3pm', to pick between two with the same title. "
                           "When changing an event, if it turns out not to be on that day, "
                           "the one event with that title that week is used instead."},
}


@tool(
    name="delete_calendar_event",
    description=(
        "Delete one event from Lethanial's MILES calendar, the one you create "
        "events on. It finds the event by title and day and deletes it at once; "
        "what was deleted is read back to him word for word and he can say undo. "
        "One occurrence of a repeating event is the exception: that returns a "
        "question instead, also asked for you. Say nothing before or after "
        "calling this. Call this when he asks you to delete or remove an event. "
        "Events on his other calendars cannot be changed; tell him so. If he did "
        "not say the day, find it with get_upcoming_events first. If he has "
        "already been asked about a deletion and agrees, call "
        "confirm_pending_action instead."
    ),
    input_schema={"type": "object", "properties": _FIND_SCHEMA,
                  "required": ["title", "day"]},
    permission=Permission.EXTERNAL_WRITE,
    returns_to_model=True,
    min_tier="hokage",
)
def delete_calendar_event(title, day, now=None):
    now = now or datetime.datetime.now()
    calendar_id, event = _find_miles_event(_service(), title, day, now)
    start, _, all_day = _event_bounds(event)
    name = event.get("summary", "Untitled")
    when = _on_day(start, now) if all_day else f"{_on_day(start, now)} at {_clock(start)}"
    what = f"the all day event {name}" if all_day else name

    if event.get("recurringEventId"):
        # Still asked. Undo would re-insert it as a standalone event, outside
        # its series, so this is the one delete that cannot be fully taken back.
        question = f"Delete {what} {when}{_once(event)}?"
        return _ask(pending_action.propose(question.rstrip("?"),
                                           lambda: _delete_event(calendar_id, event["id"], name, event)))

    _delete_event(calendar_id, event["id"], name, event)
    copy = {key: event[key] for key in _RESTORABLE if key in event}
    _record_change("Restored", name, lambda: _service().events().insert(
        calendarId=calendar_id, body=copy).execute())
    said = f"Deleted {what} {when}."
    pending_action.announce(said)
    return f"{said} This was read back to him word for word; he can say undo."


def _once(event):
    """Only the instance id is ever used, so only that occurrence changes. Said
    out loud, because "delete gym monday" could be heard as the whole series."""
    return ", just that one time" if event.get("recurringEventId") else ""


@tool(
    name="update_calendar_event",
    description=(
        "Change one event on Lethanial's MILES calendar: its title, its start "
        "time, its length, or any of those. It happens at once; what changed is "
        "read back to him word for word and he can say undo. Say nothing before "
        "or after calling this. Call this when he asks you to "
        "move, reschedule, rename, shorten or lengthen one event. To fix a name on "
        "every event that has it, use rename_calendar_events instead. A new time alone, "
        "like '4pm', stays on the event's day; a new day alone, like 'tuesday', "
        "keeps its time. Events on his other calendars cannot be changed."
    ),
    input_schema={
        "type": "object",
        "properties": {
            **_FIND_SCHEMA,
            "new_title": {"type": "string", "description": "Optional new title."},
            "new_start_time": {"type": "string",
                               "description": "Optional new start: a time, a day, or both."},
            "new_duration_minutes": {"type": "integer",
                                     "description": "Optional new length in minutes."},
        },
        "required": ["title", "day"],
    },
    permission=Permission.EXTERNAL_WRITE,
    returns_to_model=True,
    min_tier="hokage",
)
def update_calendar_event(title, day, new_title=None, new_start_time=None,
                          new_duration_minutes=None, now=None):
    if new_title is None and new_start_time is None and new_duration_minutes is None:
        raise WhenError("nothing to change; give a new title, start time, or duration")
    now = now or datetime.datetime.now()
    new_title = _title(new_title) if new_title else new_title
    calendar_id, event = _find_miles_event(_service(), title, day, now, nearby=True)
    start, end, all_day = _event_bounds(event)
    if all_day and (new_start_time or new_duration_minutes is not None):
        raise WhenError("that is an all day event; only its title can be changed")

    new_start = _resolve_new_start(new_start_time, start, now) if new_start_time else start
    if new_duration_minutes is not None:
        if not isinstance(new_duration_minutes, int) or not 0 < new_duration_minutes <= 24 * 60:
            raise WhenError("new_duration_minutes must be between 1 and 1440")
        new_end = new_start + datetime.timedelta(minutes=new_duration_minutes)
    else:
        # Moving keeps the length. "Move it to 4" should not also shorten it.
        new_end = new_start + (end - start)

    if not all_day and new_start != start and new_start < now:
        raise WhenError(f"{_spoken(new_start)} has already passed")

    body = {}
    if new_title and new_title != event.get("summary"):
        body["summary"] = new_title
    if not all_day and (new_start, new_end) != (start, end):
        body["start"] = {"dateTime": new_start.astimezone().isoformat()}
        body["end"] = {"dateTime": new_end.astimezone().isoformat()}
    if not body:
        raise WhenError("that is already how the event is set")

    name = event.get("summary", "Untitled")
    clauses = []
    # Only what changed is said. "Move it to 4" does not need the date read back
    # twice, and a rename does not need the time at all.
    if new_start != start:
        if new_start.date() == start.date():
            clauses.append(f"moved {name} {_on_day(start, now)} from {_clock(start)} "
                           f"to {_clock(new_start)}")
        else:
            clauses.append(f"moved {name} from {_day_words(start, now)} at {_clock(start)} "
                           f"to {_day_words(new_start, now)} at {_clock(new_start)}")
    if new_end - new_start != end - start:
        minutes = int((new_end - new_start).total_seconds() // 60)
        clauses.append(f"made it {minutes} minutes long" if clauses
                       else f"made {name} {_on_day(start, now)} {minutes} minutes long")
    if "summary" in body:
        spelled = _spelling_note(name, new_title)
        clauses.append(f"renamed it to {new_title}{spelled}" if clauses
                       else f"renamed {name} {_on_day(start, now)} to {new_title}{spelled}")

    # At once since Sep 16 2026: a move is fully reversible, so the question
    # before it cost a turn and protected nothing undo does not. What changed is
    # read back in code, so he hears the real day and time.
    _patch_event(calendar_id, event["id"], body, new_title or name, event)
    restore = {key: event[key] for key in body if key in event}
    _record_change("Put back", name, lambda: _write_patch(calendar_id, event["id"], restore, event))
    sentence = ", and ".join(clauses) + _once(event)
    said = sentence[0].upper() + sentence[1:] + "."
    pending_action.announce(said)
    return f"{said} This was read back to him word for word; he can say undo."


def _delete_event(calendar_id, event_id, name, event=None):
    """The actual delete: at once, or through confirm_pending_action for one
    occurrence of a repeating event."""
    _write_delete(calendar_id, event_id, event)
    return f"Deleted {name}."


def _patch_event(calendar_id, event_id, body, name, event=None):
    """The actual edit. patch, not update, so fields this tool never touches,
    like attendees and reminders, are left exactly as they were."""
    _write_patch(calendar_id, event_id, body, event)
    return f"Updated {name}."


def find_overlaps(events):
    """Groups of events whose times overlap, in time order.

    events are (start, end, label). Touching is not overlapping: a lesson ending
    at 4:30 and another starting at 4:30 is back to back, which he said is fine.
    A chain where A overlaps B and B overlaps C is one group, because choosing
    what to skip among the three is one decision, not three."""
    groups, current, current_end = [], [], None
    for start, end, label in sorted(events, key=lambda e: (e[0], e[1])):
        if current and start < current_end:
            current.append((start, end, label))
            current_end = max(current_end, end)
            continue
        if len(current) > 1:
            groups.append(current)
        current, current_end = [(start, end, label)], end
    if len(current) > 1:
        groups.append(current)
    return groups


def _names(labels):
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


@tool(
    name="find_schedule_conflicts",
    description=(
        "Where Lethanial's events overlap, with each overlap's time already "
        "worked out: his own events against each other and against events on "
        "club and event calendars he follows. Covers the next seven days unless "
        "given a range. Call this when he asks what conflicts, what overlaps, or "
        "what he should skip. Then suggest what to keep: his classes and his own "
        "commitments come before events on calendars he follows, which are "
        "optional. Changes nothing. " + _WINDOW_HELP
    ),
    input_schema={
        "type": "object",
        "properties": {
            "time_min": {"type": "string", "description": "Optional start. Defaults to now."},
            "time_max": {"type": "string", "description": "Optional end. Defaults to seven days later."},
        },
        "required": [],
    },
    permission=Permission.READ,
    returns_to_model=True,
    min_tier="hokage",
)
def find_schedule_conflicts(time_min=None, time_max=None, now=None):
    now = now or datetime.datetime.now()
    start, end = resolve_window(time_min, time_max, now)
    # Same reasoning as get_upcoming_events: a conflict that is already over is
    # not something he can still decide about.
    start = max(start, now)
    if end is None:
        end = start + datetime.timedelta(days=7)
    if end <= start:
        return "That whole range has already passed."
    service = _service()

    timed, unreadable = [], []
    calendars = {cid: (name, owned) for cid, (name, selected, owned)
                 in _calendars(service).items() if selected and "#holiday@" not in cid}
    queries = [{"calendarId": cid, "timeMin": _utc(start), "timeMax": _utc(end),
                "maxResults": 50, "singleEvents": True, "orderBy": "startTime"}
               for cid in calendars]
    for cid, items, error in _fetch_events(queries):
        name, owned = calendars[cid]
        if error is not None:
            unreadable.append(name)
            continue
        for event in items:
            # A birthday or a holiday is a fact about the day, not a block of
            # time, so it cannot conflict with anything.
            if "dateTime" not in event["start"]:
                continue
            whose = "his own" if owned else name
            timed.append((datetime.datetime.fromisoformat(event["start"]["dateTime"]).astimezone(),
                          datetime.datetime.fromisoformat(event["end"]["dateTime"]).astimezone(),
                          f"{event.get('summary', 'Untitled')} ({whose})"))

    if calendars and len(unreadable) == len(calendars):
        raise RuntimeError("could not read any calendar")

    lines = []
    for group in find_overlaps(timed):
        first = min(g[0] for g in group)
        last = max(g[1] for g in group)
        lines.append(f"{_spoken(first)} until {last.strftime('%-I:%M %p')}: "
                     f"{_names([g[2] for g in group])} overlap")
    if not lines:
        lines = ["No overlaps in that range."]
    if unreadable:
        lines.append(f"Could not read: {', '.join(unreadable)}.")
    return "\n".join(lines)


# ── session planner ──
#
# Placing sessions is arithmetic, so code does it. On Sep 13 2026 Nova placed
# seven tutoring lessons in her head: offered 2 PM after being told "after
# three", put one in a class he had just described, and overlapped two others.
# Here the model only turns what he said into sessions; plan_sessions_on puts
# them on the calendar and nothing it returns can break a rule it was given.

# Defaults for a session given no times. Each is overridden per request, because
# they differ by person: a student's earliest start "depends on when they get out
# of school" and the latest "depends on the kid too, but not too late".
_SCHOOL_DAY_START = datetime.time(15, 0)
_LATEST_END = datetime.time(20, 0)
# He said weekends are fine but he would rather they be mornings. Holidays are
# treated the same, since the afternoon rule exists only because of school.
_NO_SCHOOL_MORNING = (datetime.time(9, 0), datetime.time(12, 0))
_SLOT_STEP = datetime.timedelta(minutes=15)


def _time_of(phrase, default):
    if not phrase:
        return default
    when, has_time = parse_when(phrase, datetime.datetime(2000, 1, 3))
    if not has_time:
        raise WhenError(f"{phrase!r} is not a time of day")
    return when.time()


def _first_free(day, session, taken, no_school, not_before, not_after):
    length = datetime.timedelta(minutes=session["minutes"])
    if no_school and not session.get("weekends_too"):
        windows = [_NO_SCHOOL_MORNING, (_NO_SCHOOL_MORNING[1], session["latest_end"])]
    else:
        windows = [(session["earliest"], session["latest_end"])]
    for open_at, close_at in windows:
        start = datetime.datetime.combine(day, open_at)
        close = datetime.datetime.combine(day, close_at)
        if close_at <= open_at:
            # 11:30 PM to 12:30 AM. Read on one date it closed before it opened
            # and nothing fit on a school day: on Sep 28 2026 seven bedtime
            # sessions became two at 9:45 AM. The range bounds the start here,
            # because Sunday's session is Sunday's even when it ends Monday.
            close += datetime.timedelta(days=1)
            close = min(close, not_after + length)
        else:
            close = min(close, not_after)
        while start + length <= close:
            end = start + length
            # Touching is not overlapping: he tutors online, so one lesson can
            # start the minute another ends.
            if start >= not_before and all(end <= b_start or start >= b_end
                                           for b_start, b_end in taken):
                return start, end
            start += _SLOT_STEP
    return None


def plan_sessions_on(sessions, busy, days, no_school, not_before, not_after, soft_busy=()):
    """Place sessions. Pure: no Google and no clock, so every rule is testable.

    sessions are dicts of name, count, minutes, earliest and latest_end, the last
    two as datetime.time. busy is [(start, end)] he is committed to. days are the
    dates in range; no_school is the subset that are weekends or holidays.

    Returns (placed, unplaced): placed is [(name, start, end)] in time order,
    unplaced is [(name, how many did not fit)]. A session that does not fit is
    reported, never squeezed in against a rule.

    One session per name per day, which is the simplest rule that guarantees he
    never teaches the same student back to back. The sessions with the most
    repeats are placed first, because they have the least room to move.

    Each further session goes on the workable day farthest from the days that
    name already has, earliest on a tie. Spreading by fixed positions in the
    range failed on his real calendar: planned just after midnight, the range's
    last day had no usable time, the pick fell back to the next day in order, and
    two lessons for the same student landed today and tomorrow.

    soft_busy are events on calendars he follows. A session goes clear of them
    whenever any day has room, and only overlaps one when none does. He keeps
    club calendars so there is something to go to, and on Sep 14 2026 a plan
    that ignored them put lessons across a mini career fair, three info
    sessions and a workshop he might have wanted."""
    taken, placed, unplaced = sorted(busy), [], []
    soft = sorted((event[0], event[1]) for event in soft_busy)
    for session in sorted(sessions, key=lambda s: -s["count"]):
        used_days = []
        for _ in range(session["count"]):
            best = None
            # Clear of club events first; only if no day allows that, around
            # his commitments alone.
            for avoid in (taken + soft, taken):
                for day in days:
                    if day in used_days:
                        continue
                    slot = _first_free(day, session, avoid, day in no_school, not_before, not_after)
                    if slot is None:
                        continue
                    distance = min((abs((day - used).days) for used in used_days), default=0)
                    if session.get("weekends_too"):
                        # His own routine runs day after day. Spread out, seven
                        # nights over an eight day range skipped Sunday on Sep
                        # 28 2026 and put the last one on the Monday after.
                        distance = 0
                    if best is None or distance > best[0]:
                        best = (distance, day, slot)
                if best is not None:
                    break
            if best is None:
                break
            _, day, slot = best
            placed.append((session["name"], *slot))
            taken = sorted(taken + [slot])
            used_days.append(day)
        if len(used_days) < session["count"]:
            unplaced.append((session["name"], session["count"] - len(used_days)))
    return sorted(placed, key=lambda p: p[1]), unplaced


def _club_overlaps(placed, soft_busy):
    """(session name, start, club event title) for each placed session that had
    to overlap an event on a calendar he follows."""
    return [(name, start, label) for name, start, end in placed
            for s_start, s_end, label in soft_busy if start < s_end and s_start < end]


def _overlap_notes(overlaps, now):
    """One short note per session that overlaps club events, naming at most two.

    Listed one overlap at a time, a two session plan read out five notes and a
    sixty word event title before the question."""
    by_session = {}
    for name, start, label in overlaps:
        by_session.setdefault((name, start), []).append(label)
    notes = []
    for (name, start), labels in by_session.items():
        shown = labels[:2]
        named = shown[0] if len(shown) == 1 else f"{shown[0]} and {shown[1]}"
        if len(labels) > 2:
            named = f"{shown[0]}, {shown[1]} and {len(labels) - 2} more"
        notes.append(f"{name} {_day_words(start, now)} at {_clock(start)} overlaps {named}")
    return notes


def _when_words(starts, now):
    """One name's sessions, said by ear. A daily routine is a run: on Sep 28 2026
    seven nights of prayer were read out as seven days each "at 11:30 PM". Only
    back to back days collapse, so a skipped day is still heard."""
    def joined(parts):
        return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]

    same_time = len({s.time() for s in starts}) == 1
    back_to_back = all((b.date() - a.date()).days == 1 for a, b in zip(starts, starts[1:]))
    if len(starts) >= 3 and same_time and back_to_back:
        return (f"every day at {_clock(starts[0])}, {_day_words(starts[0], now)} "
                f"through {_day_words(starts[-1], now)}")
    # The same time is said once, after the days, the way a person would.
    if same_time:
        return f"{joined([_day_words(s, now) for s in starts])} at {_clock(starts[0])}"
    return joined([f"{_day_words(s, now)} at {_clock(s)}" for s in starts])


def _spoken_count(count):
    try:
        return words_for_number(count)
    except ValueError:
        return str(count)


def _times(count, more=False):
    """"twice", "four times", "one more time": how a count is said aloud."""
    if count == 1:
        return "one more time" if more else "once"
    if count == 2 and not more:
        return "twice"
    return f"{_spoken_count(count)} more times" if more else f"{_spoken_count(count)} times"


def _plan_sentence(placed, now):
    """What was added, said the way a person would: "Added Isaiah lesson twice,
    Monday and Thursday at 3 PM, and Andrew lesson Friday at 4 PM. 90 minutes
    each."

    Until Sep 28 2026 this read "Added 4 sessions: Isaiah lesson ...; Andrew
    lesson ..., all 90 minutes." Colons and semicolons organise a screen, and
    heard aloud they were a list being recited, which he described as her
    sounding incoherent. A count is said only where the days do not already
    say it: a run of every day needs none."""
    by_name = {}
    for name, start, end in placed:
        by_name.setdefault(name, []).append(start)
    groups = []
    for name, starts in by_name.items():
        when = _when_words(starts, now)
        if len(starts) == 1 or when.startswith("every day"):
            groups.append(f"{name} {when}")
        else:
            groups.append(f"{name} {_times(len(starts))}, {when}")
    said = "Added " + (groups[0] if len(groups) == 1
                       else ", ".join(groups[:-1]) + ", and " + groups[-1]) + "."
    lengths = {int((end - start).total_seconds() // 60) for _, start, end in placed}
    if len(lengths) == 1:
        length = _length_words(lengths.pop())
        said += f" {length} each." if len(placed) > 1 else f" {length}."
    return said


def _no_room(unplaced, placed):
    """What did not fit, after what did. "There wasn't room for the other two"
    when the plan was one thing; the name and count otherwise."""
    placed_names = {name for name, _, _ in placed}
    if len(unplaced) == 1 and len(placed_names) == 1 and unplaced[0][0] in placed_names:
        return f"There wasn't room for the other {_spoken_count(unplaced[0][1])}."
    parts = [f"{name} {_times(count, more=name in placed_names)}"
             if name in placed_names else f"any {name}"
             for name, count in unplaced]
    joined = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " or " + parts[-1]
    return f"There wasn't room for {joined}."


@tool(
    name="plan_sessions",
    description=(
        "Plan several sessions around Lethanial's week and propose them all as "
        "one question: tutoring lessons, study blocks, workouts, anything with a "
        "length and a number of times. Call this when he asks you to schedule or "
        "fit in several sessions. Turn what he says into the sessions list and "
        "let the code place them; never work out the times yourself. For each "
        "session give the event title, how many, how long, and when that person "
        "is available on school days if he said so. Any time of day he gave or you "
        "chose, like before bed, goes in earliest and latest_end, or the tutoring "
        "defaults of 3 to 8 PM are used instead. Anything he says is off limits "
        "that is not on his calendar, like a class or a career fair, goes in "
        "blocked, and so does any club event you know he should attend, such as a "
        "career fair or an info session with a company he wants to work for. "
        "Weekends and holidays default to mornings. It never books the same session twice in one day, avoids "
        "everything on his own calendars, and avoids club events whenever there is room. It adds "
        "them right away and reads the plan back to him word for word, and he can "
        "say undo. Say nothing before or after calling this."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "sessions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "The event title, like 'Isaiah lesson'."},
                        "count": {"type": "integer", "description": "How many in the range."},
                        "minutes": {"type": "integer", "description": "Length of each, in minutes."},
                        "earliest": {"type": "string", "description": "Optional earliest start on school days, like '3:30pm'. Defaults to 3 PM."},
                        "latest_end": {"type": "string", "description": "Optional latest end, like '7pm'. Defaults to 8 PM. May be after midnight, like '12:30am' after an earliest of '11:30pm'."},
                        "weekends_too": {"type": "boolean", "description": "True when earliest and latest_end hold every day, weekends included: his own routine, like prayer before bed or the gym. Leave out for someone's school day availability, which moves weekends to mornings."},
                    },
                    "required": ["name", "count", "minutes"],
                },
            },
            "blocked": {
                "type": "array",
                "description": "Times he said are off limits that are not on his calendar, like a class or a career fair.",
                "items": {
                    "type": "object",
                    "properties": {
                        "from": {"type": "string", "description": "Start, a day and a time, like 'monday 1pm'."},
                        "until": {"type": "string", "description": "End, like '6:30pm' for the same day."},
                    },
                    "required": ["from", "until"],
                },
            },
            "time_min": {"type": "string", "description": "Optional start of the range. Defaults to now."},
            "time_max": {"type": "string", "description": "Optional end of the range. Defaults to seven days later."},
        },
        "required": ["sessions"],
    },
    permission=Permission.EXTERNAL_WRITE,
    returns_to_model=True,
    min_tier="hokage",
)
def plan_sessions(sessions, blocked=None, time_min=None, time_max=None, now=None):
    now = now or datetime.datetime.now()
    start, end = resolve_window(time_min, time_max, now)
    start = max(start, now)
    if end is None:
        end = start + datetime.timedelta(days=7)
    if end <= start:
        raise WhenError("that whole range has already passed")

    specs = []
    for s in sessions:
        count, minutes = s.get("count"), s.get("minutes")
        if not isinstance(count, int) or count < 1 or not isinstance(minutes, int) or not 0 < minutes <= 600:
            raise WhenError(f"{s.get('name')!r} needs a count and a length in minutes")
        specs.append({"name": _title(s["name"]), "count": count, "minutes": minutes,
                      "earliest": _time_of(s.get("earliest"), _SCHOOL_DAY_START),
                      "latest_end": _time_of(s.get("latest_end"), _LATEST_END),
                      "weekends_too": bool(s.get("weekends_too"))})

    service = _service()
    calendars = _calendars(service)
    owned = [cid for cid, (_, selected, is_owned) in calendars.items() if selected and is_owned]
    holidays = [cid for cid in calendars if "#holiday@" in cid]
    followed = [cid for cid, (_, selected, is_owned) in calendars.items()
                if selected and not is_owned and cid not in holidays]
    queries = [{"calendarId": cid, "timeMin": _utc(start), "timeMax": _utc(end), "maxResults": 100,
                "singleEvents": True, "orderBy": "startTime"} for cid in owned + holidays + followed]

    busy, soft_busy, no_school = [], [], set()
    for cid, items, error in _fetch_events(queries):
        if error is not None:
            if cid in holidays or cid in followed:
                continue
            # A plan that cannot see one of his own calendars could land on top
            # of it, which is worse than no plan.
            raise RuntimeError(f"could not read {calendars[cid][0]}, so a plan could collide with it")
        for event in items:
            if cid in holidays:
                if "date" in event["start"]:
                    no_school.add(datetime.date.fromisoformat(event["start"]["date"]))
                continue
            if "dateTime" in event["start"]:
                event_start, event_end, _ = _event_bounds(event)
                if cid in followed:
                    soft_busy.append((event_start, event_end, event.get("summary", "a club event")))
                else:
                    busy.append((event_start, event_end))

    # Spoken limits that are on no calendar. On Sep 13 2026 he said "don't
    # schedule anything on Monday from 1 to 6:30, career fair", and a plan
    # built only from his calendar put three lessons in it. An end given as just
    # a time stays on the start's day, the same rule a moved event follows.
    for block in blocked or []:
        # A day named in a block includes today. Planned just after midnight on
        # a Monday, "monday 1pm" preferred the future and resolved to the Monday
        # after, so a career fair he had ruled out that very day was ignored and
        # three lessons went into it. Reading from a minute before today began
        # makes today's weekday mean today and tomorrow's mean tomorrow. A block
        # that says today, tomorrow or next is still read from now.
        base = now if _RELATIVE_TO_NOW.search(block["from"]) else (
            _start_of_day(now) - datetime.timedelta(minutes=1))
        block_start, has_time = parse_when(block["from"], base)
        if not has_time:
            block_start = _start_of_day(block_start)
        block_end = _resolve_new_start(block["until"], block_start, now)
        if block_end <= block_start:
            raise WhenError(f"the blocked time from {block['from']!r} to {block['until']!r} ends before it starts")
        busy.append((block_start, block_end))

    days = [start.date() + datetime.timedelta(days=i)
            for i in range((end.date() - start.date()).days + 1)]
    no_school |= {day for day in days if day.weekday() >= 5}
    placed, unplaced = plan_sessions_on(specs, busy, days, no_school, start, end, soft_busy)

    missing = "; ".join(f"{name}, {count} more" for name, count in unplaced)
    if not placed:
        return f"Nothing fits in that range with those rules. Tell him plainly: {missing}."

    # Added at once, like a single event, and the whole plan undoes together.
    added, failed = [], []
    for name, session_start, session_end in placed:
        try:
            _insert_event(name, session_start, session_end)
            added.append((name, session_start, session_end))
        except Exception:
            failed.append(f"{name} {_day_words(session_start, now)} at {_clock(session_start)}")

    # Everything is said by code, in one go: overlaps with club events and
    # anything that did not fit are part of what he hears, not left to Nova.
    # What happened first, then what did not. Said the other way round, the
    # first thing he heard was "Did not fit", before knowing anything was added.
    said = [_plan_sentence(added, now)] if added else []
    if unplaced:
        said.append(_no_room(unplaced, added))
    said += [note + "." for note in _overlap_notes(_club_overlaps(added, soft_busy), now)]
    if failed:
        said.append("Couldn't add " + (failed[0] if len(failed) == 1
                    else ", ".join(failed[:-1]) + " or " + failed[-1]) + ".")
    said = " ".join(said)
    pending_action.announce(said)
    return f"{said} This was read back to him word for word; he can say undo."


@tool(
    name="rename_calendar_events",
    description=(
        "Propose replacing a name or word in the title of every event on "
        "Lethanial's MILES calendar that contains it, like correcting Charlie to "
        "Charley on all of a student's lessons at once. This does not change "
        "them: it returns one short question to ask him. Call this whenever he "
        "asks to fix a name or a spelling, rather than renaming events one at a "
        "time. Say nothing before calling this. If he also wants the spelling "
        "kept from now on, call remember with the correct spelling too."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "find": {"type": "string", "description": "The word as it is now, like 'Charlie'."},
            "replace_with": {"type": "string", "description": "What it should be, like 'Charley'."},
            "time_min": {"type": "string", "description": "Optional start of the range. Defaults to now."},
            "time_max": {"type": "string", "description": "Optional end. Defaults to sixty days later."},
        },
        "required": ["find", "replace_with"],
    },
    permission=Permission.EXTERNAL_WRITE,
    returns_to_model=True,
    min_tier="hokage",
)
def rename_calendar_events(find, replace_with, time_min=None, time_max=None, now=None):
    now = now or datetime.datetime.now()
    start, end = resolve_window(time_min, time_max, now)
    start = max(start, now)
    if end is None:
        end = start + datetime.timedelta(days=60)
    service = _service()
    calendar_id = _miles_calendar_id(service)
    if calendar_id is None:
        raise EventLookupError("there is no MILES calendar yet, so there is nothing to rename")

    word = re.compile(rf"\b{re.escape(find)}\b", re.IGNORECASE)
    items = service.events().list(calendarId=calendar_id, timeMin=_utc(start), timeMax=_utc(end),
                                  singleEvents=True, orderBy="startTime", maxResults=250,
                                  ).execute().get("items", [])
    items = _visible(items)
    matches = [e for e in items if word.search(e.get("summary", ""))]
    if not matches:
        raise EventLookupError(f"no event on the MILES calendar has {find!r} in its title in that range")

    changes = [(e, word.sub(replace_with, e["summary"])) for e in matches]
    days = list(dict.fromkeys(_day_words(_event_bounds(e)[0], now) for e, _ in changes))
    when = days[0] if len(days) == 1 else ", ".join(days[:-1]) + " and " + days[-1]
    spelled = f", {_spelled_difference(find, replace_with)}" if _soundex(find) == _soundex(replace_with) else ""
    count = len(changes)
    question = (f"Rename {find} to {replace_with}{spelled}, on {count} "
                f"event{'' if count == 1 else 's'}: {when}?")

    def rename_all():
        done, failed = 0, []
        for event, new_title in changes:
            try:
                _write_patch(calendar_id, event["id"], {"summary": new_title}, event)
                done += 1
            except Exception as exc:
                # The title was captured when he was asked; the filter may have
                # turned on since, so it is judged again now, never quoted raw.
                failed.append(f"{_safe_title(event)} ({exc})")
        reply = f"Renamed {done} event{'' if done == 1 else 's'}."
        return reply + (f" Failed, not renamed: {'; '.join(failed)}." if failed else "")

    return _ask(pending_action.propose(question.rstrip("?"), rename_all))


@tool(
    name="undo_last_change",
    description=(
        "Take back the most recent change to Lethanial's calendar as a whole: an "
        "added event, every session of a plan, a move, a rename, a deletion, or "
        "several of those made at once. Call this when he says undo that, put it "
        "back, or that was wrong, right after a change. It works for thirty "
        "minutes; anything older, change it by name instead. What was undone is "
        "read back to him word for word, so say nothing after."
    ),
    input_schema={"type": "object", "properties": {}, "required": []},
    permission=Permission.EXTERNAL_WRITE,
    returns_to_model=True,
    min_tier="hokage",
)
def undo_last_change():
    change_id = _recent_changes.get("change_id")
    said = _undo_steps()
    if said is None:
        raise LookupError("nothing was changed in the last thirty minutes to undo")
    if change_id is not None:
        # Called directly by the model: its change log row is undone too, so the
        # next "undo" looks past it.
        try:
            task_changes.mark_undone(change_id)
        except Exception:
            print("Calendar undo not marked in the change log.", flush=True)
    pending_action.announce(said)
    return said


def undo_change(change_id):
    """Undo the held calendar change if it is the one the change log row names.
    None when it is not held any more (a restart, or past 30 minutes)."""
    if change_id is None or _recent_changes.get("change_id") != change_id:
        return None
    return _undo_steps()


def _undo_steps():
    """Reverse the held steps and return what was said, or None when nothing
    is held from the last thirty minutes."""
    steps = _recent_changes.get("steps") or []
    if not steps or time.monotonic() - _recent_changes.get("at", 0) > _UNDO_WINDOW_S:
        return None
    done, failed = {}, []
    # Newest first, so two changes to the same event unwind in the right order.
    for (verb, title), reverse in reversed(steps):
        try:
            reverse()
            done.setdefault(verb, []).insert(0, title)
        except Exception as exc:
            failed.append(f"{title} ({exc})")
    _recent_changes.clear()
    sentences = [f"{verb} {len(titles)} events." if len(titles) > 2
                 else f"{verb} {_names(titles)}."
                 for verb, titles in done.items()]
    if failed:
        sentences.append(f"Could not undo: {'; '.join(failed)}.")
    return " ".join(sentences)
