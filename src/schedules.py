"""Flexible schedules, the weekly grace and the weekly layout (migration 054).

Piece A2 and Amendment 2 of docs/work/pause-schedules-coach-contract.md.

A recurring task or track keeps its schedule as JSON in `schedule`:
  {"kind":"daily"}
  {"kind":"weekdays","days":[...]}
  {"kind":"every_n_days","n":2-30,"anchor":"YYYY-MM-DD"}
  {"kind":"per_week","n":1-6,"days":[...]}
`schedule` wins when set. A null schedule means what the 052 columns say
(`recurrence` daily, and `weekdays` when set), so every row that existed
before migration 054 keeps its meaning.

`presence()` is the one question every list asks: is this recurring item on
the list on day d, which day does a completion count for, is it carried from a
missed day, what is its k of n. It reads the database only through the open
connection it is handed, and never depends on a job having run (a pause is
computed from its dates).

This module imports nothing from database.py at the top (database imports
it); the few helpers that need the task clock import it late.
"""

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

KINDS = ("daily", "weekdays", "every_n_days", "per_week")
CATEGORIES = ("workout", "cardio", "reading", "other")
INTENSITIES = ("hard", "easy")
DEFAULT_GRACE_DAYS = 3
MAX_GRACE_DAYS = 6          # past a week the "newest due day" rule stops meaning anything
HARD_NOTE = "This breaks the no hard session before legs rule."
WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class ScheduleError(ValueError):
    """A schedule that cannot be stored. The text is a whole sentence."""


# ── The stored form ──

def _day_list(value):
    if (not isinstance(value, list) or not value
            or not all(type(day) is int and 1 <= day <= 7 for day in value)
            or len(set(value)) != len(value)):
        raise ScheduleError("The days must be a list of different days of the week.")
    return sorted(value)


def validate(raw):
    """The schedule cleaned, or ScheduleError. Unknown keys are refused so a
    typo never silently becomes a different rule."""
    if not isinstance(raw, dict) or raw.get("kind") not in KINDS:
        raise ScheduleError("That kind of schedule isn't supported.")
    kind = raw["kind"]
    allowed = {"daily": {"kind"}, "weekdays": {"kind", "days"},
               "every_n_days": {"kind", "n", "anchor"}, "per_week": {"kind", "n", "days"}}[kind]
    extra = set(raw) - allowed
    if extra:
        raise ScheduleError(f"That schedule has fields I don't know: {', '.join(sorted(extra))}.")
    if kind == "daily":
        return {"kind": "daily"}
    if kind == "weekdays":
        if "days" not in raw:
            raise ScheduleError("A weekdays schedule needs days.")
        return {"kind": "weekdays", "days": _day_list(raw["days"])}
    if kind == "every_n_days":
        n, anchor = raw.get("n"), raw.get("anchor")
        if type(n) is not int or not 2 <= n <= 30:
            raise ScheduleError("Every n days needs n from 2 to 30.")
        if not isinstance(anchor, str) or not _DATE.fullmatch(anchor):
            raise ScheduleError("The anchor must be a YYYY-MM-DD date.")
        try:
            date.fromisoformat(anchor)
        except ValueError:
            raise ScheduleError("The anchor is not a real date.") from None
        return {"kind": "every_n_days", "n": n, "anchor": anchor}
    n = raw.get("n")
    if type(n) is not int or not 1 <= n <= 6:
        raise ScheduleError("Times a week needs n from 1 to 6.")
    days = _day_list(raw["days"]) if "days" in raw else [1, 2, 3, 4, 5, 6, 7]
    if n > len(days):
        raise ScheduleError(f"{n} times a week doesn't fit in {len(days)} allowed "
                            f"day{'s' if len(days) != 1 else ''}.")
    return {"kind": "per_week", "n": n, "days": days}


def dumps(schedule):
    return json.dumps(validate(schedule), sort_keys=True, separators=(",", ":"))


def parse(text):
    """The stored JSON as a validated schedule, or None when absent or bad (a
    row nobody can read must behave as the old columns say, not crash)."""
    if not text:
        return None
    try:
        return validate(json.loads(text))
    except (ValueError, TypeError):
        return None


def _weekdays_list(text):
    if not text:
        return None
    try:
        return sorted(int(part) for part in text.split(","))
    except ValueError:
        return None


def _get(task, name):
    try:
        return task[name]
    except (KeyError, IndexError):
        return None


def of(task):
    """The schedule a task dict or row follows."""
    parsed = parse(_get(task, "schedule"))
    if parsed is not None:
        return parsed
    days = _weekdays_list(_get(task, "weekdays"))
    if not days or len(days) == 7:
        return {"kind": "daily"}
    return {"kind": "weekdays", "days": days}


def legacy_weekdays(schedule):
    """The 052 `weekdays` text a schedule writes beside itself, so old code
    shows a weekdays item on the right days: a comma list for weekdays, null
    otherwise (every_n_days and per_week are archived by the rollback)."""
    if schedule["kind"] == "weekdays" and len(schedule["days"]) < 7:
        return ",".join(str(day) for day in schedule["days"])
    return None


def _short_days(days):
    return " ".join(WEEKDAY_NAMES[day - 1][:3] for day in days)


def label(task):
    """The Task's repeat_label."""
    import task_scheduling
    schedule = of(task)
    kind = schedule["kind"]
    if kind == "every_n_days":
        return f"Every {schedule['n']} days"
    if kind == "per_week":
        base = f"{schedule['n']}× a week"
        return base if len(schedule["days"]) == 7 else f"{base}, {_short_days(schedule['days'])}"
    days = schedule.get("days")
    return task_scheduling.repeat_label(days if days and len(days) < 7 else None)


_SPOKEN = {n: w for w, n in (
    ("one", 1), ("two", 2), ("three", 3), ("four", 4), ("five", 5), ("six", 6), ("seven", 7), ("eight", 8),
    ("nine", 9), ("ten", 10), ("eleven", 11), ("twelve", 12), ("thirteen", 13), ("fourteen", 14),
    ("fifteen", 15), ("sixteen", 16), ("seventeen", 17), ("eighteen", 18), ("nineteen", 19), ("twenty", 20),
    ("thirty", 30))}


def _words(n):
    """A count as words, as every spoken reply says its numbers."""
    if n in _SPOKEN:
        return _SPOKEN[n]
    if 20 < n < 30:
        return "twenty " + _SPOKEN[n - 20]
    return str(n)


def spoken(schedule):
    """How a schedule is said in a reply."""
    kind = schedule["kind"]
    if kind == "every_n_days":
        return "every other day" if schedule["n"] == 2 else f"every {_words(schedule['n'])} days"
    if kind == "per_week":
        base = "twice a week" if schedule["n"] == 2 else (
            "once a week" if schedule["n"] == 1 else f"{_words(schedule['n'])} times a week")
        if len(schedule["days"]) == 7:
            return base
        names = [WEEKDAY_NAMES[day - 1] + "s" for day in schedule["days"]]
        listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        return f"{base} on {listed}"
    if kind == "weekdays":
        import task_scheduling
        return task_scheduling.repeat_words(schedule["days"])
    return "every day"


def is_stored_schedule(task):
    return _get(task, "schedule") is not None


# ── Settings ──

def grace_days(conn):
    """How many task days a missed weekly item stays on the list. One stored
    setting, default 3."""
    try:
        row = conn.execute("SELECT value FROM task_settings WHERE name = 'weekly_grace_days'").fetchone()
    except Exception:
        return DEFAULT_GRACE_DAYS
    try:
        value = int(row[0]) if row else DEFAULT_GRACE_DAYS
    except (TypeError, ValueError):
        return DEFAULT_GRACE_DAYS
    return min(max(value, 0), MAX_GRACE_DAYS)


def set_grace_days(conn, value):
    if type(value) is not int or not 0 <= value <= MAX_GRACE_DAYS:
        raise ScheduleError(f"The grace is from 0 to {MAX_GRACE_DAYS} days.")
    conn.execute("INSERT INTO task_settings (name, value) VALUES ('weekly_grace_days', ?) "
                 "ON CONFLICT(name) DO UPDATE SET value = excluded.value", (str(value),))


# ── The hard day rule and the layout ──

def _inherit(conn, task, name):
    """A task's own value, else its track's (a track's tasks mirror it, but a
    row written before the mirror still reads right)."""
    value = _get(task, name)
    if value is None and _get(task, "track_id"):
        row = conn.execute(f"SELECT {name} FROM tracks WHERE id = ?", (task["track_id"],)).fetchone()
        value = row[0] if row else None
    return value


def category_of(conn, task):
    return _inherit(conn, task, "category")


def forbidden_weekdays(conn, task):
    """Weekdays a hard item is never due on: the day before any layout day
    that holds a lower body routine. Empty for an item that isn't hard."""
    if _inherit(conn, task, "intensity") != "hard":
        return set()
    try:
        lower = [row[0] for row in conn.execute("SELECT DISTINCT weekday FROM week_plan WHERE body = 'lower'")]
    except Exception:
        return set()
    return {((day - 2) % 7) + 1 for day in lower}


def _planned_weekdays(conn, task):
    ids = [(task["id"], "task")]
    if _get(task, "track_id"):
        ids.append((task["track_id"], "track"))
    found = set()
    for item_id, kind in ids:
        for row in conn.execute("SELECT weekday FROM week_plan WHERE item_kind = ? AND item_id = ?",
                                (kind, item_id)):
            found.add(row[0])
    return found


def allowed_weekdays(conn, task, schedule):
    """(the weekdays the item may be due on, a note or None).

    The declared days (all seven for daily and every_n_days) less the days the
    hard rule removes. When that leaves none, the item shows on its planned
    day (the layout's, else the declared days) with the rule's note: it is
    never silently dropped, and never moved or rescheduled."""
    base = set(schedule.get("days") or range(1, 8))
    allowed = base - forbidden_weekdays(conn, task)
    if allowed:
        return allowed, None
    planned = _planned_weekdays(conn, task) & base
    return (planned or base), HARD_NOTE


# ── Presence ──

@dataclass
class Presence:
    shown: bool = False
    due_day: str | None = None        # the day a completion counts for
    carried_from: str | None = None   # the missed due day, when carried
    paused: bool = False
    week_count: dict | None = None
    note: str | None = None
    hidden_ok: bool = False           # per_week: a completion counts though it isn't shown


def _date(day):
    return date.fromisoformat(day) if isinstance(day, str) else day


def _skipped(conn, task_id, day):
    return conn.execute("SELECT 1 FROM task_skips WHERE task_id = ? AND date = ?",
                        (task_id, day)).fetchone() is not None


def _completed(conn, task_id, day):
    return conn.execute("SELECT 1 FROM task_completions WHERE task_id = ? AND date = ?",
                        (task_id, day)).fetchone() is not None


def _completed_on(conn, task_id, day):
    """The task day the completion for `day` was made on: `day` itself for one
    done on its own day, another day for a weekly item done late, None when
    there is no completion (Amendment 2, migration 054)."""
    row = conn.execute("SELECT completed_on FROM task_completions WHERE task_id = ? AND date = ?",
                       (task_id, day)).fetchone()
    if row is None:
        return None
    return row[0] or day


def _created_day(task):
    stamp = _get(task, "created_at")
    if not stamp:
        return ""
    import database
    try:
        return database.task_day(datetime.fromisoformat(stamp))
    except ValueError:
        return ""


def presence(conn, task, day, today=None):
    """Where a recurring item stands on `day` (a YYYY-MM-DD task day).

    `today` is the current task day: a missed weekly item is carried only onto
    days up to today, never onto a future day."""
    import pauses
    p = Presence()
    day_date = _date(day)
    day = day_date.isoformat()
    today = today or day
    start = _get(task, "start_date")
    if start and start > day:
        return p
    if pauses.paused_on(conn, task, day) is not None:
        p.paused = True
        return p
    schedule = of(task)
    kind = schedule["kind"]
    iso = day_date.isoweekday()
    if kind == "per_week":
        return _per_week(conn, task, schedule, day_date, p)
    if _skipped(conn, task["id"], day):
        return p
    allowed, note = allowed_weekdays(conn, task, schedule)
    if kind == "every_n_days":
        anchor = _date(schedule["anchor"])
        gap = (day_date - anchor).days
        if gap >= 0 and gap % schedule["n"] == 0 and iso in allowed:
            p.shown, p.due_day = True, day
        return p
    if iso in allowed:
        p.shown, p.due_day, p.note = True, day, note
        return p
    if kind == "weekdays" and day <= today:
        _carry(conn, task, allowed, day_date, p)
    return p


def _carry(conn, task, allowed, day_date, p):
    """Amendment 2: a weekly item missed on its newest due day stays on the
    list for the grace days after it, until done, skipped or paused, and never
    past its next due day (that day is the newest due day then)."""
    import pauses
    grace = grace_days(conn)
    if grace <= 0:
        return
    newest = None
    for back in range(1, 8):
        candidate = day_date - timedelta(days=back)
        if candidate.isoweekday() in allowed:
            newest = candidate
            break
    if newest is None or (day_date - newest).days > grace:
        return
    due = newest.isoformat()
    start = _get(task, "start_date")
    if due < _created_day(task) or (start and due < start):
        return
    if pauses.paused_on(conn, task, due) is not None or _skipped(conn, task["id"], due):
        return
    if _completed(conn, task["id"], due) and _completed_on(conn, task["id"], due) != day_date.isoformat():
        # Done on its day, or done late on another day: nothing to carry here.
        # Done late on this very day, it stays on this day's list, done, so
        # the day it was done counts it (review, Nov 30 2026).
        return
    p.shown, p.due_day, p.carried_from = True, due, due


def late_completion_day(conn, task, today):
    """The missed due day a weekly item was completed late for, when that
    completion still falls inside the grace (so reopening it today undoes it),
    else None."""
    schedule = of(task)
    if schedule["kind"] != "weekdays":
        return None
    day_date = _date(today)
    allowed, _note = allowed_weekdays(conn, task, schedule)
    if day_date.isoweekday() in allowed:
        return None
    for back in range(1, 8):
        candidate = day_date - timedelta(days=back)
        if candidate.isoweekday() in allowed:
            # Only a completion made late on `today` itself: an on time one
            # (done on its own day) is never reopened from a later day
            # (review, Nov 30 2026).
            if back <= grace_days(conn) and _completed_on(conn, task["id"], candidate.isoformat()) == today:
                return candidate.isoformat()
            return None
    return None


def _count(conn, task_id, first, last):
    return conn.execute("SELECT COUNT(*) FROM task_completions WHERE task_id = ? AND date BETWEEN ? AND ?",
                        (task_id, first, last)).fetchone()[0]


def week_quota(conn, task, schedule, day_date):
    """(n for this week after pauses, the allowed dates of the week, the note).

    A paused day shrinks the quota: ceil(n * unpaused allowed days / allowed
    days), never below 0. The hard rule shrinks the allowed days and keeps n,
    so a removed day never makes the quota fall."""
    import pauses
    monday = day_date - timedelta(days=day_date.isoweekday() - 1)
    allowed, note = allowed_weekdays(conn, task, schedule)
    dates = [monday + timedelta(days=i) for i in range(7) if (i + 1) in allowed]
    if not dates:
        return 0, dates, note
    unpaused = [d for d in dates if pauses.paused_on(conn, task, d.isoformat()) is None]
    n = schedule["n"]
    return max(0, -(-n * len(unpaused) // len(dates))), dates, note


def _per_week(conn, task, schedule, day_date, p):
    monday = day_date - timedelta(days=day_date.isoweekday() - 1)
    day = day_date.isoformat()
    n_eff, _dates, note = week_quota(conn, task, schedule, day_date)
    through = _count(conn, task["id"], monday.isoformat(), day)
    on_day = _completed(conn, task["id"], day)
    before = through - (1 if on_day else 0)
    p.hidden_ok = True
    p.week_count = {"done": through, "of": n_eff}
    allowed, _ = allowed_weekdays(conn, task, schedule)
    if _skipped(conn, task["id"], day):
        return p
    if day_date.isoweekday() in allowed and (before < n_eff or on_day):
        p.shown, p.due_day, p.note = True, day, note
    return p


def week_met(conn, task, day):
    """True when a per_week item already has its quota this week."""
    schedule = of(task)
    if schedule["kind"] != "per_week":
        return False
    day_date = _date(day)
    n_eff, _dates, _note = week_quota(conn, task, schedule, day_date)
    monday = day_date - timedelta(days=day_date.isoweekday() - 1)
    return _count(conn, task["id"], monday.isoformat(), (monday + timedelta(days=6)).isoformat()) >= n_eff


def due_on_calendar(task, day):
    """Whether the schedule alone makes `day` a due day, with no pause, skip,
    completion or layout looked at. The days voice reads for "next on Friday"."""
    schedule = of(task)
    kind = schedule["kind"]
    day_date = _date(day)
    if kind == "daily":
        return True
    if kind == "every_n_days":
        gap = (day_date - _date(schedule["anchor"])).days
        return gap >= 0 and gap % schedule["n"] == 0
    return day_date.isoweekday() in schedule["days"]


# ── Writing a schedule ──

def per_week_item_for_group(conn, task_id):
    """For an item in an alt_group of the layout: the per_week task of that
    group (the one whose quota the alternatives count toward), or None."""
    groups = [row[0] for row in conn.execute(
        "SELECT DISTINCT alt_group FROM week_plan WHERE alt_group IS NOT NULL AND item_kind = 'task' "
        "AND item_id = ?", (task_id,))]
    for group in groups:
        for row in conn.execute("SELECT item_id FROM week_plan WHERE alt_group = ? AND item_kind = 'task' "
                                "ORDER BY id", (group,)):
            member = conn.execute("SELECT * FROM tasks WHERE id = ? AND archived_at IS NULL",
                                  (row[0],)).fetchone()
            if member is None:
                continue
            columns = [d[0] for d in conn.execute("SELECT * FROM tasks LIMIT 0").description]
            member = dict(zip(columns, member))
            if of(member)["kind"] == "per_week":
                return member
    return None


# ── The weekly layout ──

def _plan_rows(conn):
    cursor = conn.execute("SELECT * FROM week_plan ORDER BY weekday, position, id")
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _item_name(conn, row):
    if row["item_kind"] == "hevy_routine":
        return row["routine_title"] or "a workout"
    table, column = ("tasks", "text") if row["item_kind"] == "task" else ("tracks", "name")
    found = conn.execute(f"SELECT {column} FROM {table} WHERE id = ?", (row["item_id"],)).fetchone()
    return found[0] if found else None


def week_text(conn, today):
    """"What's my week": the layout day by day, then the items that are on a
    times a week schedule with how many are done this week. Read only."""
    parts = []
    by_day = {}
    for row in _plan_rows(conn):
        name = _item_name(conn, row)
        if name:
            by_day.setdefault(row["weekday"], []).append(name + (f" ({row['body']})" if row["body"] else ""))
    for weekday in sorted(by_day):
        parts.append(f"{WEEKDAY_NAMES[weekday - 1]}: {', '.join(by_day[weekday])}")
    day_date = _date(today)
    columns = [d[0] for d in conn.execute("SELECT * FROM tasks LIMIT 0").description]
    for raw in conn.execute("SELECT * FROM tasks WHERE recurrence IS NOT NULL AND archived_at IS NULL "
                            "ORDER BY id"):
        task = dict(zip(columns, raw))
        schedule = of(task)
        if schedule["kind"] != "per_week":
            continue
        n_eff, _dates, _note = week_quota(conn, task, schedule, day_date)
        found = presence(conn, task, today, today)
        done = (found.week_count or {}).get("done", 0)
        parts.append(f"{task['text']}: {done} of {n_eff} this week")
    import metrics
    steps = metrics.weekly_line(conn, today)
    if steps:
        parts.append(steps)
    if not parts:
        return "Nothing is planned for your week."
    return "Your week. " + ". ".join(parts) + "."


def move_in_week(conn, change, task, weekday):
    """"Move Run B to Thursday": the item's layout row moves to that weekday
    (one is added when it has none) and the weekday joins its per week days.
    On conn, inside the caller's transaction and change. Returns a sentence,
    or raises ScheduleError with nothing written."""
    schedule = of(task)
    if schedule["kind"] != "per_week":
        raise ScheduleError("Only a times a week item moves to a day of the week.")
    days = sorted(set(schedule["days"]) | {weekday})
    kind, item_id = ("track", task["track_id"]) if _get(task, "track_id") else ("task", task["id"])
    rows = conn.execute("SELECT id FROM week_plan WHERE item_kind = ? AND item_id = ? ORDER BY id",
                        (kind, item_id)).fetchall()
    if rows:
        change.track("week_plan", {"id": rows[0][0]})
        position = (conn.execute("SELECT COALESCE(MAX(position), 0) + 1 FROM week_plan WHERE weekday = ?",
                                 (weekday,)).fetchone()[0])
        conn.execute("UPDATE week_plan SET weekday = ?, position = ? WHERE id = ?",
                     (weekday, position, rows[0][0]))
    else:
        position = conn.execute("SELECT COALESCE(MAX(position), 0) + 1 FROM week_plan WHERE weekday = ?",
                                (weekday,)).fetchone()[0]
        cursor = conn.execute("INSERT INTO week_plan (weekday, position, item_kind, item_id) VALUES (?, ?, ?, ?)",
                              (weekday, position, kind, item_id))
        change.inserted("week_plan", {"id": cursor.lastrowid})
    stored = json.dumps(dict(schedule, days=days), sort_keys=True, separators=(",", ":"))
    for table, key in (("tasks", task["id"]), ("tracks", task["track_id"] if _get(task, "track_id") else None)):
        if key is None:
            continue
        change.track(table, {"id": key})
        conn.execute(f"UPDATE {table} SET schedule = ? WHERE id = ?", (stored, key))
    if _get(task, "track_id"):
        for other in conn.execute("SELECT id FROM tasks WHERE track_id = ? AND id != ?",
                                  (task["track_id"], task["id"])):
            change.track("tasks", {"id": other[0]})
            conn.execute("UPDATE tasks SET schedule = ? WHERE id = ?", (stored, other[0]))
    return f"{WEEKDAY_NAMES[weekday - 1]}"


# ── Voice phrases ──

_NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_NUMBER_WORDS.update({"thirty": 30})
_NUM = r"(?:\d{1,2}|" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")"
_DAY_ONE = (r"(?:mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:r(?:s(?:day)?)?)?|fri(?:day)?|"
            r"sat(?:urday)?|sun(?:day)?)")
_DAY_LIST = rf"{_DAY_ONE}s?(?:\s*(?:,\s*(?:and\s+)?|\s+and\s+){_DAY_ONE}s?)*"
_EVERY_N = re.compile(rf"\bevery\s+(?P<n>{_NUM})\s+days\b|\bevery\s+other\s+day\b", re.I)
_PER_WEEK = re.compile(
    rf"\b(?P<n>twice|{_NUM})(?:\s+times)?\s+(?:a|per|each)\s+week(?:\s+on\s+(?P<days>{_DAY_LIST}))?\b", re.I)


def _number(word):
    word = word.casefold()
    if word.isdigit():
        return int(word)
    return _NUMBER_WORDS.get(word)


def _day_numbers(text):
    from task_scheduling import _day_number
    return sorted({_day_number(name) for name in re.findall(_DAY_ONE, text, re.I)})


def phrase(text, today):
    """(match, schedule) for "every 3 days", "every other day", "twice a
    week", "three times a week" and "2 times a week on Mondays, Wednesdays
    and Fridays", or None. today is a date (the anchor of every n days).
    "once a week" is not here: it keeps asking which day. A schedule that
    cannot be stored (7 times a week, 40 days) comes back as ScheduleError so
    the caller can refuse in words."""
    found = _EVERY_N.search(text or "")
    if found:
        n = 2 if not found["n"] else _number(found["n"])
        if n is None or n == 1:
            return None
        return found, validate({"kind": "every_n_days", "n": n, "anchor": today.isoformat()})
    found = _PER_WEEK.search(text or "")
    if found:
        word = found["n"].casefold()
        n = 2 if word == "twice" else _number(word)
        if n is None or n < 2:
            return None
        raw = {"kind": "per_week", "n": n}
        if found["days"]:
            raw["days"] = _day_numbers(found["days"])
        return found, validate(raw)
    return None
