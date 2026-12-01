"""Lists and tasks as tools: "add eggs to my grocery list", "what do I have to
do today", "I took my vitamins".

The storage is all in database.py. What lives here is the part that is about
speech: turning "my grocery list" into the list's stored name, settling which
row a spoken word means, and the sentence handed back.

Only list_show and tasks_today return to the model, because their whole point
is what comes back. The rest are fire and forget, like set_reminder: Nova's
own words alongside the call are the confirmation. Anything that did not
happen (nothing matched, several did, already on the list) is raised as a
ToolNotice instead of returned. It goes back to her like an error, so she says
it rather than "Done.", and is logged as a notice rather than an error.
"""

from datetime import date, datetime, timedelta

import looser
import schedules
import task_changes
import task_matching
import task_scheduling
from database import (
    TaskMetric,
    TaskNotStarted,
    TaskNotDue,
    TaskNothingToDo,
    TaskPaused,
    TaskSkipped,
    active_tasks_matching,
    edit_task,
    task_candidates,
    weekdays_list,
    weekdays_text,
    add_list_item,
    add_task,
    archive_task,
    check_list_item,
    complete_task,
    find_list,
    get_list_item,
    get_or_create_list,
    get_task,
    skip_task_if_due,
    task_clock,
    list_items,
    task_completed_on,
    task_day,
    tasks_today,
    unchecked_items_matching,
)
from tools import AUTHORIZED_DAY, AUTHORIZED_ITEM, AUTHORIZED_PLAN, AUTHORIZED_TASK, Permission, ToolNotice, tool


def stored_list_name(spoken):
    """The name a list is kept under, from how it was said.

    "My Grocery List", "the grocery list" and "grocery" all become grocery, so
    one list is never split in two by phrasing. Singular versus plural
    ("groceries") is left to the model, which the schema asks for one singular
    word; guessing plurals in code turns "clothes" into "clothe"."""
    name = spoken.strip().lower()
    for prefix in ("my ", "the "):
        if name.startswith(prefix):
            name = name[len(prefix):]
    if name.endswith(" list"):
        name = name[:-len(" list")]
    name = name.strip()
    if not name:
        raise ValueError("a list needs a name, like grocery")
    return name


def _one(matches, what, words):
    """The single row the matches settle on.

    database.py has already applied the rule's first half: when any row
    matches exactly, ignoring case, only the exact rows come back. So one row
    here is either the exact match or the only partial one, and both win
    outright. Several rows means several partial matches and no exact one,
    which is the only case worth a question."""
    if not matches:
        raise ToolNotice(f"No {what} matches '{words}'.")
    if len(matches) > 1:
        names = ", ".join(m[1] for m in matches)
        raise ToolNotice(f"More than one {what} matches '{words}': {names}. "
                          f"Ask which one.")
    return matches[0]


def _the_task(words):
    """(id, text, recurrence) of the task to write to. When the intent step
    validated one task id for this call, that row is used and nothing is
    resolved again; if it is no longer active, nothing is changed."""
    authorized = AUTHORIZED_TASK.get()
    if authorized is None:
        # The same scored matching the intent step uses (task_matching).
        found = task_matching.choose(words, task_candidates(_write_day()))
        if found.kind == "one":
            return found.row["id"], found.row["text"], found.row["recurrence"]
        if found.kind == "none":
            raise ToolNotice(f"No task matches '{words}'.")
        raise ToolNotice(f"{found.text} Ask which one.")
    task = get_task(authorized)
    if task is None or task["archived_at"] is not None:
        raise ToolNotice("That task is no longer active. Nothing was changed.")
    return task["id"], task["text"], task["recurrence"]


def _write_day():
    """The task day for a write: the one the intent step validated, so a
    request spoken before the 4am rollover is recorded for the day he meant,
    even when the clock has moved on. Without a validated day, today."""
    return AUTHORIZED_DAY.get() or task_day()


def written_form(words):
    """Words as they should read on a list: trimmed, first letter capitalized.

    "salt" becomes Salt and "take my vitamins" Take my vitamins, so the app
    shows what a person would have written. Only the first letter changes,
    and not at all when the first word already has a capital in it, so
    "iPhone charger" and "AA batteries" stay as said. Duplicates are compared
    ignoring case, so "Eggs" and "eggs" are still one item."""
    words = words.strip()
    first = words.split(" ", 1)[0]
    if not words or any(ch.isupper() for ch in first):
        return words
    return words[0].upper() + words[1:]


# ── Lists ──

_LIST_NAME = {
    "type": "string",
    "description": "The list's name as one singular word, without 'my' or "
                   "'list': 'grocery' for 'my grocery list' or 'groceries'.",
}


@tool(
    name="list_add",
    description=(
        "Add one item to a named list, creating the list the first time. Call "
        "this for 'add eggs to my grocery list' or 'put milk on the list'. Call "
        "it once per item when several are named, even with no 'and' or commas "
        "between them, since speech to text often drops both: 'salt chicken "
        "eggs' is three calls. Keep a name that is one thing together: 'garlic "
        "salt', 'chicken broth' and 'ice cream' are one call each. When no list "
        "is named, use grocery. "
        # Nov 2026: "add jasmine rice salt and pepper" went on the list as
        # "Pepper", which reads as a vegetable in the store. The old schema said
        # "in the words used", so the model copied the word even though the
        # sentence settled the meaning.
        "Write each item the way it should read in the store, settled by what "
        "else he said: 'salt and pepper' means the spice, so it is 'salt' and "
        "'black pepper'; 'peppers and onions for fajitas' is 'bell peppers'. "
        "Only add words the context makes clear. When it truly could be either "
        "and nothing settles it, keep his word as he said it rather than guess."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "item": {"type": "string",
                     "description": "One item, as it should read in the store: "
                                    "his words, made specific when the rest of "
                                    "the sentence makes the meaning clear"},
            "list_name": _LIST_NAME,
        },
        "required": ["item", "list_name"],
    },
    permission=Permission.WRITE,
    returns_to_model=False,
)
def list_add_tool(item, list_name):
    name = stored_list_name(list_name)
    item = written_form(item)
    # The next turn's "also add eggs" goes to this list (looser.py).
    looser.note_list(name)
    _, added = add_list_item(get_or_create_list(name), item)
    if not added:
        raise ToolNotice(f"{item} is already on the {name} list, so nothing "
                         f"was added. Say it was already there.")
    return f"Added {item} to the {name} list."


@tool(
    name="list_check",
    description=(
        "Check an item off a list because it was bought or done. Call this for "
        "'check off eggs', 'I got the milk' or 'cross bread off the grocery "
        "list'. The item stays in the list's history; nothing is deleted. Omit "
        "list_name when no list is named, and every list is searched."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "item": {"type": "string",
                     "description": "Words from the item, like 'milk'"},
            "list_name": _LIST_NAME,
        },
        "required": ["item"],
    },
    permission=Permission.WRITE,
    returns_to_model=False,
)
def list_check_tool(item, list_name=None):
    authorized = AUTHORIZED_ITEM.get()
    if authorized is not None:
        # The intent step settled which row is meant. Check that row, never
        # whichever one the words match now.
        row = get_list_item(authorized)
        if row is None or row[2] or not check_list_item(authorized):
            raise ToolNotice("That item was already checked. Nothing was changed.")
        return f"Checked off {row[1]}."
    list_id = None
    if list_name:
        name = stored_list_name(list_name)
        list_id = find_list(name)
        if list_id is None:
            raise ToolNotice(f"There is no {name} list.")
    item_id, text = _one(unchecked_items_matching(list_id, item),
                         "unchecked item", item)
    if not check_list_item(item_id):
        raise ToolNotice("That item was already checked. Nothing was changed.")
    return f"Checked off {text}."


@tool(
    name="list_show",
    description=(
        "Read what is still on a list, unchecked items only, in the order they "
        "were added. Call this for 'what's on my grocery list' or 'what do I "
        "need from the store'."
    ),
    input_schema={
        "type": "object",
        "properties": {"list_name": _LIST_NAME},
        "required": ["list_name"],
    },
    permission=Permission.READ,
    returns_to_model=True,
    # The same people who can add to a list can hear it. READ alone would open
    # it to a guest.
    min_tier="chunin",
)
def list_show_tool(list_name):
    name = stored_list_name(list_name)
    looser.note_list(name)
    list_id = find_list(name)
    if list_id is None:
        return f"There is no {name} list."
    items = [row[1] for row in list_items(list_id)]
    if not items:
        return f"The {name} list is empty."
    return f"On the {name} list: " + ", ".join(items) + "."


# ── Tasks ──
# All hokage: what he has to do is private in the way his calendar is.

_TASK_WORDS = {"type": "string",
               "description": "Words from the task, like 'vitamins'"}


@tool(
    name="task_add",
    description=(
        "Add a task to his to do list, once or every day. Call this for 'add "
        "call the bank to my tasks' or 'I need to take my vitamins every day'. "
        "Something to do every day with no time of day is a daily task, not a "
        "reminder, even when he says 'remind me'. Use set_reminder only when "
        "he gives a time to be told at."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "The task, in his words"},
            "recurrence": {"type": "string", "enum": ["daily"],
                           "description": "daily when it repeats every day; "
                                          "omit for a one time task"},
            "start_date": {"type": "string",
                           "description": "YYYY-MM-DD first day of a daily task, only when he "
                                          "said one, like 'starting Monday'; omit otherwise"},
            "weekdays": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 7},
                         "description": "ISO weekdays (1 Monday to 7 Sunday) a repeating task runs on, "
                                        "only when he named days, like 'every Sunday' [7]; with "
                                        "recurrence daily. Omit for every day."},
            "schedule": {"type": "object",
                         "description": "A stored schedule, only when he said 'every N days' or 'N times a "
                                        "week': {\"kind\":\"every_n_days\",\"n\":3,\"anchor\":\"YYYY-MM-DD\"} "
                                        "or {\"kind\":\"per_week\",\"n\":2,\"days\":[1,3,5]}; with recurrence "
                                        "daily. Omit otherwise."},
        },
        "required": ["task"],
    },
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def task_add_tool(task, recurrence=None, start_date=None, weekdays=None, schedule=None):
    task = written_form(task)
    if schedule is not None:
        if recurrence != "daily":
            raise SpokenNotice("A schedule needs a repeating task. Nothing was changed.")
        try:
            clean = schedules.validate(schedule)
        except schedules.ScheduleError as exc:
            raise SpokenNotice(f"{exc} Nothing was changed.") from None
        add_task(task, "daily", now=task_clock(), schedule=clean)
        return f"Added the repeating task: {task}, {schedules.spoken(clean)}."
    if weekdays is not None:
        try:
            days = weekdays_list(weekdays_text(weekdays))
        except ValueError:
            raise SpokenNotice("Those days are not days of the week. Nothing was changed.") from None
        if recurrence != "daily":
            raise SpokenNotice("Days of the week need a repeating task. Nothing was changed.")
        first = None
        if start_date is not None:
            first = _first_day(start_date)
        add_task(task, "daily", now=task_clock(), start_date=start_date, weekdays=weekdays)
        repeat = task_scheduling.repeat_words(days)
        starting = f", starting {first.strftime('%A, %B')} {first.day}" if first else ""
        return f"Added the repeating task: {task}, {repeat}{starting}."
    if start_date is not None:
        first = _first_day(start_date)
        if recurrence != "daily":
            raise ToolNotice("A first day needs a daily task and cannot be in the past. "
                             "Nothing was changed.")
        add_task(task, recurrence, now=task_clock(), start_date=start_date)
        return f"Added the daily task: {task}, starting {first.strftime('%A, %B')} {first.day}."
    # A one time task said aloud is for today, so it gets today's day. With no
    # day it would be in the backlog, which is not on today's list.
    captured = task_clock()
    add_task(task, recurrence, now=captured,
             scheduled_for=_write_day() if recurrence is None else None)
    if recurrence == "daily":
        return f"Added the daily task: {task}."
    return f"Added the task: {task}."



def _first_day(start_date):
    try:
        first = date.fromisoformat(start_date)
    except ValueError:
        raise ToolNotice("That first day is not a real date. Nothing was changed.") from None
    if first < date.fromisoformat(task_day()):
        raise ToolNotice("A first day needs a daily task and cannot be in the past. "
                         "Nothing was changed.")
    return first


class TaskEligibilityNotice(ToolNotice):
    """User facing explanation of a daily task's first eligible day."""


class SpokenNotice(TaskEligibilityNotice):
    """A refusal a task tool words exactly, spoken as it stands on a guarded
    turn (the executor replaces other notices with a generic line)."""


def _conn():
    import sqlite3
    import database
    conn = sqlite3.connect(database.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _through_alt_group(row, task_id, text, day):
    """A day of the weekly layout can hold alternatives (an alt_group): "I
    played Game G" counts toward the group's times a week item, once. Returns
    (row, id, text, spoken) where spoken is a sentence to say instead of
    writing (already counted), else None. An item with no alt group is not
    affected."""
    from contextlib import closing
    with closing(_conn()) as conn:
        member = schedules.per_week_item_for_group(conn, task_id)
        if row is not None and schedules.of(row)["kind"] == "per_week" and not member:
            if task_completed_on(task_id, day):
                return row, task_id, text, "Already counted today."
            return row, task_id, text, None
        if member is None:
            return row, task_id, text, None
        if schedules.week_met(conn, member, day):
            return row, task_id, text, "Already counted this week."
        if task_completed_on(member["id"], day):
            return row, task_id, text, "Already counted today."
    if member["id"] == task_id:
        return row, task_id, text, None
    return get_task(member["id"]), member["id"], member["text"], None


def _week_sentence(task_id, day):
    """"That's one of two this week." after completing a times a week item."""
    from contextlib import closing
    row = get_task(task_id)
    if row is None or row["recurrence"] is None or schedules.of(row)["kind"] != "per_week":
        return None
    with closing(_conn()) as conn:
        count = schedules.presence(conn, row, day, day).week_count
    if not count:
        return None
    return f"That's {schedules._words(count['done'])} of {schedules._words(count['of'])} this week."


@tool(
    name="task_complete",
    description=(
        "Mark a task done for today, or for good if it is a one time task. "
        "Call this for 'I took my vitamins' or 'I called the bank'."
    ),
    input_schema={
        "type": "object",
        "properties": {"task": _TASK_WORDS},
        "required": ["task"],
    },
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def task_complete_tool(task):
    task_id, text, _ = _the_task(task)
    day = _write_day()
    row = get_task(task_id)
    row, task_id, text, counted = _through_alt_group(row, task_id, text, day)
    if counted:
        return counted
    if row is not None and row.get("track_id"):
        # A track task is named by today's computed title (migration 053).
        import tracks
        text = tracks.title_for(row, day) or text
    log = {}
    try:
        done = (complete_task(task_id, day=day, log=log) if row is not None and row.get("track_id")
                else complete_task(task_id, day=day))
        if not done:
            raise ToolNotice("That task is no longer active. Nothing was changed.")
    except TaskPaused:
        raise TaskEligibilityNotice(f"{text} is paused. Nothing was marked done.") from None
    except TaskMetric:
        raise SpokenNotice("Nothing was changed. This one checks itself from your Oura ring.") from None
    except TaskNotStarted as exc:
        raise TaskEligibilityNotice(f"{text} starts {exc.start_date}. Nothing was marked done.") from None
    except TaskSkipped:
        raise TaskEligibilityNotice(f"{text} was skipped today, so it is not due. Nothing was marked done.") from None
    except TaskNothingToDo:
        raise TaskEligibilityNotice(f"There is nothing to complete for {text} right now. Nothing was marked done.") from None
    except TaskNotDue:
        raise TaskEligibilityNotice(f"{text} is not due today. Nothing was marked done.") from None
    # A track's advance can add a sentence: a new cycle, a finished book, or a
    # question about a chapter's length or the table of contents.
    note = log.get("track_note")
    said = f"Marked done: {text}. {note}" if note else f"Marked done: {text}."
    week = _week_sentence(task_id, day)
    return f"{said} {week}" if week else said


@tool(
    name="archive_task",
    description=(
        "Stop tracking a task, daily or one time, keeping its history. Call "
        "this for 'stop tracking vitamins', 'I don't need to do that anymore' "
        "or 'cancel the bank task'. Not for finishing a task; that is "
        "task_complete."
    ),
    input_schema={
        "type": "object",
        "properties": {"task": _TASK_WORDS},
        "required": ["task"],
    },
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def archive_task_tool(task):
    task_id, text, _ = _the_task(task)
    if not archive_task(task_id):
        raise ToolNotice("That task is no longer active. Nothing was changed.")
    return f"Stopped tracking: {text}."


@tool(
    name="task_skip_today",
    description=(
        "Skip today's occurrence of a daily task and nothing else: it stays "
        "active and is due again tomorrow. Call this for 'skip reading today' "
        "or 'cancel the bank task tonight'."
    ),
    input_schema={
        "type": "object",
        "properties": {"task": _TASK_WORDS},
        "required": ["task"],
    },
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def task_skip_today_tool(task):
    task_id, text, recurrence = _the_task(task)
    if recurrence is None:
        raise ToolNotice(f"{text} is a one time task, so there is no day to skip. Nothing was changed.")
    # One writer transaction checks that it is active, started, not done and not
    # already skipped, then writes, so a completion cannot slip in between.
    outcome = skip_task_if_due(task_id, _write_day())
    if outcome == "ok":
        return f"Skipped {text} for today."
    reasons = {
        "inactive": "That task is no longer active.",
        "not_daily": f"{text} is a one time task, so there is no day to skip.",
        "paused": f"{text} is paused.",
        "not_started": f"{text} has not started yet, so it is not due today.",
        "not_today": f"{text} isn't on today's list, so there is nothing to skip.",
        "done": f"{text} is already done today.",
        "already": f"{text} was already skipped today.",
    }
    raise ToolNotice(f"{reasons[outcome]} Nothing was changed.")


@tool(
    name="tasks_today",
    description=(
        "Read what is left to do today: daily tasks not done yet today and one "
        "time tasks not done yet. Call this for 'what do I have to do today' "
        "or 'what's left on my list today'."
    ),
    input_schema={"type": "object", "properties": {}},
    permission=Permission.READ,
    returns_to_model=True,
    min_tier="hokage",
)
def tasks_today_tool(voice=False):
    """voice is only ever passed by the brain's code read on the voice channel
    (A3): the short list. The text channel and the Tasks tab keep the full one."""
    import metrics
    import tracks
    metrics.refresh()
    tracks.refresh_titles()
    rows = tasks_today()
    if voice:
        return _short_list(rows)
    if not rows:
        return "Nothing left to do today."
    return "Still to do today: " + ", ".join(_listed(row) for row in rows) + "."


def _short_list(rows):
    """The voice wording of "what's on my list", counting only what is left:
    none, up to three named in full, or the count and the first three."""
    if not rows:
        return "Nothing left today."
    names = [_carried_title(row) for row in rows]
    count = schedules._words(len(rows)).capitalize() if len(rows) < 31 else str(len(rows))
    if len(rows) == 1:
        return f"{count} left today: {names[0]}."
    if len(rows) == 2:
        return f"{count} left today: {names[0]} and {names[1]}."
    if len(rows) == 3:
        return f"{count} left today: {names[0]}, {names[1]}, and {names[2]}."
    more = schedules._words(len(rows) - 3)
    return f"{count} left today: {', '.join(names[:3])}, and {more} more."


def _carried_title(row):
    """A title as spoken in the short list: a weekly item carried from a
    missed day says so ("Stretch, from Sunday")."""
    from database import carried_from
    task_id, text, recurrence = row
    if recurrence is None:
        return text
    day = carried_from(task_id)
    return f"{text}, from {date.fromisoformat(day).strftime('%A')}" if day else text


def _listed(row):
    """A title as read out, with a repeating task marked: "Reading (daily)",
    "Stretch (Sundays)", "Run B (2× a week)", "Stretch (from Sunday)"."""
    task_id, text, recurrence = row
    if recurrence is None:
        return text
    task = get_task(task_id)
    label = schedules.label(task) if task else "Daily"
    shown = label.lower() if label == "Daily" else label
    from database import carried_from
    day = carried_from(task_id)
    if day:
        shown += f", from {date.fromisoformat(day).strftime('%A')}"
    return f"{text} ({shown})"


# ── Rename, move, repeat edits and undo (migration 052) ──
# Each writes only what the intent step validated (AUTHORIZED_PLAN), and logs
# its change in the write's own transaction. A refusal is a SpokenNotice, so
# its exact words are said.

def _plan():
    return AUTHORIZED_PLAN.get() or {}


@tool(
    name="task_rename",
    description="Give one of his tasks a new title. Call this for 'rename call the bank to call the credit union'.",
    input_schema={
        "type": "object",
        "properties": {"task": _TASK_WORDS,
                       "new_title": {"type": "string", "description": "The new title, in his words"}},
        "required": ["task", "new_title"],
    },
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def task_rename_tool(task, new_title):
    task_id, text, _ = _the_task(task)
    new = _plan().get("title") or written_form(new_title)
    if not new.strip() or len(new) > 200:
        raise SpokenNotice("That name can't be used. Nothing was changed.")
    outcome, _change = edit_task(task_id, kind="task_rename", summary=f"renaming {text} to {new}", text=new)
    if outcome != "ok":
        raise SpokenNotice("That task is no longer active. Nothing was changed.")
    return f"Renamed {text} to {new}."


@tool(
    name="task_move",
    description=("Move one of his tasks to another day or to the backlog. Call this for 'move call the "
                 "bank to Friday' or 'move the essay to the backlog'. A repeating task moved to tomorrow "
                 "skips today."),
    input_schema={
        "type": "object",
        "properties": {"task": _TASK_WORDS,
                       "to": {"type": "string", "description": "The day, like 'Friday' or 'tomorrow', or "
                                                               "'the backlog', in his words"}},
        "required": ["task", "to"],
    },
    permission=Permission.EXTERNAL_WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def task_move_tool(task, to):
    import tasks_view
    from task_intent import day_words, next_scheduled_day, resolve_move_day
    task_id, text, recurrence = _the_task(task)
    today = date.fromisoformat(_write_day())
    plan = _plan()
    where = plan.get("to")
    if where is None:
        kind, day = resolve_move_day(to, today)
        if kind == "ask":
            raise SpokenNotice(f"{day} Nothing was changed.")
        where = "backlog" if kind == "backlog" else (
            "skip" if recurrence is not None and day == today + timedelta(days=1) else day.isoformat())
    if where == "skip":
        if recurrence is None:
            raise SpokenNotice(f"{text} doesn't repeat. Nothing was changed.")
        outcome = skip_task_if_due(task_id, today.isoformat())
        if outcome != "ok":
            raise SpokenNotice(f"{text} can't be skipped today. Nothing was changed.")
        after = date.fromisoformat(plan["next"]) if plan.get("next") else next_scheduled_day(get_task(task_id), today)
        return f"Skipped {text} today. It's next on {after.strftime('%A')}."
    if where == "weekday":
        return _move_in_week(task_id, text, plan["weekday"])
    if recurrence is not None:
        raise SpokenNotice(f"{text} repeats, so it can only move to tomorrow. Nothing was changed.")
    if where == "backlog":
        import nightly_review
        try:
            tasks_view.to_backlog(task_id, nightly_review._remove_block_of, nightly_review.drop_from_open_reviews)
        except tasks_view.TaskError as exc:
            if exc.status == 502:
                raise SpokenNotice("I couldn't remove its calendar block, so it stays where it was. "
                                   "Nothing was changed.") from None
            raise SpokenNotice(f"{exc.detail}. Nothing was changed.") from None
        return f"Moved {text} to the backlog."
    day = date.fromisoformat(where)
    try:
        _change, calendar, old = tasks_view.reschedule(task_id, day, f"moving {text} to {day_words(day, today)}")
    except tasks_view.TaskError:
        raise SpokenNotice("That task is no longer active. Nothing was changed.") from None
    said = f"Moved {text} to {day_words(day, today)}."
    return said + tasks_view.block_sentence(calendar, old or today, today)


@tool(
    name="task_repeat_edit",
    description=("Change the days one of his repeating tasks repeats on, or stop it repeating. Call this "
                 "for 'make reading every Sunday instead' or 'stop repeating stretch'."),
    input_schema={
        "type": "object",
        "properties": {"task": _TASK_WORDS,
                       "weekdays": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 7},
                                    "description": "ISO weekdays (1 Monday to 7 Sunday) it should repeat on"},
                       "stop": {"type": "boolean", "description": "true to stop it repeating"},
                       "schedule": {"type": "object",
                                    "description": "A stored schedule for 'every other day' or 'three times "
                                                   "a week': {\"kind\":\"every_n_days\",\"n\":2,\"anchor\":"
                                                   "\"YYYY-MM-DD\"} or {\"kind\":\"per_week\",\"n\":3}"}},
        "required": ["task"],
    },
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def task_repeat_edit_tool(task, weekdays=None, stop=False, schedule=None):
    task_id, text, recurrence = _the_task(task)
    if recurrence is None:
        raise SpokenNotice(f"{text} doesn't repeat. Nothing was changed.")
    plan = _plan()
    if plan:
        stop, weekdays = plan.get("stop", False), plan.get("weekdays")
        schedule = plan.get("schedule")
    if schedule is not None and not stop:
        return _set_schedule(task_id, text, schedule)
    if stop:
        # Stopping keeps the history: the task is archived, like "stop X for good".
        if not archive_task(task_id, kind="task_repeat", summary=f"stopping {text} repeating"):
            raise SpokenNotice("That task is no longer active. Nothing was changed.")
        return f"Stopped repeating {text}. Its history is kept."
    try:
        stored = weekdays_text(weekdays) if weekdays else None
    except ValueError:
        raise SpokenNotice("Those days are not days of the week. Nothing was changed.") from None
    words = task_scheduling.repeat_words(weekdays_list(stored))
    row = get_task(task_id)
    if row is not None and row.get("track_id"):
        # A track task's days are the track's schedule (migration 053).
        import tracks
        try:
            tracks.set_weekdays(row["track_id"], weekdays_list(stored), summary=f"making {text} repeat {words}")
        except tracks.TrackRefused as exc:
            raise SpokenNotice(exc.said) from None
        return f"{text} now repeats {words}."
    # Days chosen the 052 way clear any stored schedule: it would win.
    outcome, _change = edit_task(task_id, kind="task_repeat", summary=f"making {text} repeat {words}",
                                 weekdays=stored, schedule=None)
    if outcome != "ok":
        raise SpokenNotice("That task is no longer active. Nothing was changed.")
    return f"{text} now repeats {words}."


def _move_in_week(task_id, text, weekday):
    """"Move Run B to Thursday": its layout row and its days, one undoable change."""
    from contextlib import closing
    import database
    with closing(_conn()) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM tasks WHERE id = ? AND archived_at IS NULL", (task_id,)).fetchone()
            if row is None:
                raise SpokenNotice("That task is no longer active. Nothing was changed.")
            name = schedules.WEEKDAY_NAMES[weekday - 1]
            change = task_changes.Change(conn, "task_move", f"moving {text} to {name}")
            try:
                schedules.move_in_week(conn, change, dict(row), weekday)
            except schedules.ScheduleError as exc:
                raise SpokenNotice(f"{exc} Nothing was changed.") from None
            change.commit(database.task_clock())
    return f"Moved {text} to {name}."


def _set_schedule(task_id, text, schedule):
    """Write a stored schedule (every n days, n times a week) for a task, or
    for its track, in one undoable change."""
    try:
        clean = schedules.validate(schedule)
    except schedules.ScheduleError as exc:
        raise SpokenNotice(f"{exc} Nothing was changed.") from None
    words = schedules.spoken(clean)
    row = get_task(task_id)
    if row is not None and row.get("track_id"):
        import tracks
        try:
            tracks.set_schedule(row["track_id"], clean, summary=f"making {text} repeat {words}")
        except tracks.TrackRefused as exc:
            raise SpokenNotice(exc.said) from None
        return f"{text} now repeats {words}."
    import json
    outcome, _change = edit_task(task_id, kind="task_repeat", summary=f"making {text} repeat {words}",
                                 schedule=json.dumps(clean, sort_keys=True, separators=(",", ":")),
                                 weekdays=schedules.legacy_weekdays(clean))
    if outcome != "ok":
        raise SpokenNotice("That task is no longer active. Nothing was changed.")
    return f"{text} now repeats {words}."


@tool(
    name="task_undo",
    description=("Undo the last change he made, of any kind, within thirty minutes. Call this for 'undo "
                 "that', 'undo' or 'put it back'."),
    input_schema={"type": "object", "properties": {}},
    permission=Permission.EXTERNAL_WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def task_undo_tool():
    import tasks_view
    # "Cancel that" right after a change (looser wording 3.4) names the change
    # it means. It must still be the newest one, or nothing is undone.
    change_id = (AUTHORIZED_PLAN.get() or {}).get("change_id")
    try:
        return tasks_view.undo(change_id)["said"]
    except task_changes.UndoRefused as exc:
        raise SpokenNotice(exc.said) from None
