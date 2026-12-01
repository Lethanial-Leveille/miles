"""The Tasks tab's view of the tasks table: the Task object, the overview and the
actions behind POST /tasks, reopen and backlog. The shapes are fixed by
docs/TASKS_CONTRACT.md. Everything reads and writes through database.py and the
nightly review's guarded block removal, so a tap leaves the same rows as the
voice tools do.

Dates are plain YYYY-MM-DD strings and "today" is the 4am day (task_day)."""

import re
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout  # the builtin TimeoutError since 3.11
from datetime import date, datetime, timedelta

import pauses
import schedules
import task_changes
import task_scheduling
from database import (
    add_task, apply_task_completion, archive_task, backlog_tasks, clear_task_calendar_event,
    edit_task, get_task, scheduled_on, task_clock, task_completed_on, task_day, tasks_between,
    set_task_calendar_event, tasks_for_day, unschedule_task, upcoming_daily_tasks, weekdays_list, weekdays_text,
)


class TaskError(Exception):
    """status is the HTTP status the route answers with."""

    def __init__(self, status, detail, *, code=None, today=None, start_date=None, task=None):
        super().__init__(detail)
        self.status, self.detail = status, detail
        self.code, self.today, self.start_date = code, today, start_date
        self.task = task


def now():
    """The clock for every function here; a test replaces it. New York wall
    time, whatever zone the process runs in (see database.task_clock)."""
    return task_clock()


def track_of(task):
    """The track a task belongs to as {"id", "name", "kind"}, or None for an
    ordinary task (migration 053)."""
    if not task or not _get(task, "track_id"):
        return None
    import tracks
    return tracks.track_info(dict(task))


def current_assignment(task, today=None):
    """The stable assignment string of a track task for today (for example
    bible:c1:Acts:3 or book:12:ch4), or None for an ordinary task."""
    if not task or not _get(task, "track_id"):
        return None
    import tracks
    return tracks.assignment_for(dict(task), today or task_day(now()))


def _link(task, today):
    if not _get(task, "track_id"):
        return None
    import tracks
    return tracks.link_for(dict(task), today)


def _title(task, today):
    if not _get(task, "track_id"):
        return task["text"]
    import tracks
    return tracks.title_for(dict(task), today) or task["text"]


def _get(task, name):
    return task[name] if name in task.keys() else None


def serialize(task, today, done_on=None):
    """A task dict (from get_task or the task_for_day family) as the contract's
    Task, exactly its keys. done_on says a daily task has a completion today."""
    daily = task["recurrence"] is not None
    status = ("done" if done_on else "pending") if daily else task["status"]
    overdue = (not daily and status == "pending"
               and any(d and d < today for d in (task["scheduled_for"], task["due_date"])))
    # Piece B (migration 055): a block placed today counts as a block too, and
    # a placed item no slot was found for today carries the note.
    import placement
    placed_block, placement_note = placement.task_state(task, today)
    return {
        "id": task["id"],
        "title": _title(task, today),
        "short_title": task["short_title"],
        "notes": task["notes"],
        "daily": daily,
        "status": status,
        "must_do": bool(task["must_do"]),
        "scheduled_for": task["scheduled_for"],
        "due_date": task["due_date"],
        "start_date": task["start_date"],
        "overdue": overdue,
        "has_block": bool(task["calendar_event_id"]) or placed_block,
        "source": task["source"],
        "weekdays": weekdays_list(_weekdays(task)) if daily else None,
        "repeat_label": schedules.label(task) if daily else None,
        "track": track_of(task),
        "assignment": current_assignment(task, today),
        "link": _link(task, today),
        # Piece A (migration 054). week_count, carried_from, schedule_note and
        # paused_until are set by the list that built the dict, or by one().
        "schedule": schedules.of(task) if daily and _get(task, "schedule") else None,
        "category": _get(task, "category"),
        "intensity": _get(task, "intensity"),
        "week_count": _get(task, "week_count"),
        "carried_from": _get(task, "carried_from"),
        "schedule_note": _get(task, "schedule_note"),
        "paused_until": _get(task, "paused_until"),
        "pause_id": _get(task, "pause_id"),
        "placement_note": placement_note,
    }


def _weekdays(task):
    """The stored weekdays of a task dict or row (a row from before 052 has none)."""
    return task["weekdays"] if "weekdays" in task.keys() else None


def one(task_id, today=None):
    """The Task for an id as of today, or None when there is no active task."""
    task = get_task(task_id)
    if task is None or task["archived_at"] is not None:
        return None
    today = today or task_day(now())
    done_on = False
    if task["recurrence"] is not None:
        from contextlib import closing
        import sqlite3
        import database
        with closing(sqlite3.connect(database.DB_PATH)) as conn:
            conn.row_factory = sqlite3.Row
            found = schedules.presence(conn, task, today, today)
            late = schedules.late_completion_day(conn, task, today)
            pause = pauses.paused_on(conn, task, today)
        task = dict(task, carried_from=found.carried_from or late, week_count=found.week_count,
                    schedule_note=found.note,
                    paused_until=(pauses._end_day(pause) if pause else None),
                    pause_id=pause["id"] if pause else None)
        done_on = ((task["start_date"] is None or task["start_date"] <= today)
                   and (task_completed_on(task_id, today) or late is not None))
    return serialize(task, today, done_on)


def _day_label(day, today):
    if day == today:
        return "Today"
    return date.fromisoformat(day).strftime("%A %b %-d")


def overview(days=3):
    today = task_day(now())
    import metrics
    import tracks
    metrics.refresh(today)
    tracks.refresh_titles(today)
    first = date.fromisoformat(today)
    shown = []
    for n in range(days):
        day = (first + timedelta(days=n)).isoformat()
        if n == 0:
            rows = tasks_for_day(day, today)
        else:
            rows = tasks_between(day, day)
        tasks = [serialize(t, today, t["status"] == "done")
                 for t in rows
                 if t["status"] in ("pending", "done") and (n == 0 or t["recurrence"] is None)]
        shown.append({"date": day, "label": _day_label(day, today), "tasks": tasks})
    backlog = sorted(backlog_tasks(),
                     key=lambda t: (t["due_date"] is None, t["due_date"] or "", t["id"]))
    return {"today": today, "days": shown,
            "backlog": [serialize(t, today) for t in backlog],
            "upcoming_daily": [serialize(t, today) for t in upcoming_daily_tasks(today)],
            "paused": paused_tasks(today)}


def paused_tasks(today):
    """The Tasks tab's Paused section: every task under a running pause, as a
    Task with paused_until (the day it is back, null for no end) and pause_id
    (what POST /pauses/{id}/resume takes). A track pause lists the track's
    tasks, a group pause every active repeating task in the group."""
    import sqlite3
    from contextlib import closing
    import database
    found = []
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        for pause in pauses.listing(conn, today):
            if pause["target_kind"] == "task":
                rows = conn.execute("SELECT * FROM tasks WHERE id = ? AND archived_at IS NULL",
                                    (pause["target_id"],)).fetchall()
            elif pause["target_kind"] == "track":
                rows = conn.execute("SELECT * FROM tasks WHERE track_id = ? AND archived_at IS NULL "
                                    "ORDER BY id", (pause["target_id"],)).fetchall()
            else:
                members = pauses.group_members(pause["group_name"])
                rows = [row for row in conn.execute(
                    "SELECT * FROM tasks WHERE recurrence IS NOT NULL AND archived_at IS NULL ORDER BY id")
                    if schedules.category_of(conn, dict(row)) in members]
            for row in rows:
                task = dict(row, paused_until=pause["back_on"], pause_id=pause["id"])
                found.append(serialize(task, today))
    return found


def resume_pause(pause_id):
    """POST /pauses/{id}/resume: end the pause today. {"task": Task | None,
    "change_id": N}. 404 for an unknown pause, 409 not_paused. A pause with a
    resume action (Skill A's saved record, piece C) answers {"approval_id": N}
    and is never resumed here; 503 hevy_unavailable when Hevy can't be read
    to make that card."""
    import hevy_resume  # noqa: F401  registers the route
    try:
        route = pauses.resume_route(pause_id)
    except pauses.PauseRefused as exc:
        raise TaskError(503, exc.said, code="hevy_unavailable" if exc.code == "hevy" else exc.code) from None
    if route is not None:
        return route
    try:
        with task_changes.origin("app"):
            ended = pauses.resume(pause_id, by="him")
    except pauses.PauseRefused as exc:
        if exc.code == "unknown":
            raise TaskError(404, "No pause with that id") from None
        raise TaskError(409, exc.said, code="not_paused") from None
    task = None
    if ended["kind"] == "task":
        task = one(ended["target_id"])
    elif ended["kind"] == "track":
        row = next((t for t in tasks_for_track(ended["target_id"])), None)
        task = one(row["id"]) if row else None
    return {"task": task, "change_id": ended["change_id"]}


def tasks_for_track(track_id):
    import sqlite3
    from contextlib import closing
    import database
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(
            "SELECT * FROM tasks WHERE track_id = ? AND archived_at IS NULL ORDER BY id", (track_id,))]


def create(title, where, due_date, start_date=None, weekdays=None):
    captured = now()
    today = task_day(captured)
    daily = where in ("daily", "repeat")
    if daily and due_date is not None:
        raise TaskError(422, "A repeating task has no due date")
    if where == "repeat" and not weekdays:
        raise TaskError(422, "A repeat needs weekdays")
    if where != "repeat" and weekdays is not None:
        raise TaskError(422, "weekdays are only for where repeat")
    try:
        with task_changes.origin("app"):
            task_id = add_task(title, recurrence="daily" if daily else None, now=captured,
                               scheduled_for=today if where == "today" else None,
                               due_date=due_date, start_date=start_date,
                               weekdays=weekdays if where == "repeat" else None)
    except ValueError as exc:
        raise TaskError(422, str(exc)) from None
    return one(task_id, today=today)


def apply_completion(task_id, expected_day, *, complete, assignment=None, log=None):
    """Complete or reopen for the app. log, a dict, receives the change id.
    assignment is the one the row showed: for a track task, a different one
    is 409 assignment_changed and nothing changes (ordinary tasks ignore it)."""
    captured = now()
    today = task_day(captured)
    with task_changes.origin("app"):
        result, task = apply_task_completion(task_id, complete=complete, now=captured,
                                             today=today, expected_day=expected_day, log=log,
                                             assignment=assignment if complete else None)
    if result == "inactive":
        raise TaskError(404, "No active task with that id")
    if result == "day_changed":
        raise TaskError(409, "The day changed at 4 a.m. Nothing was changed.",
                        code="day_changed", today=today)
    if result == "paused":
        raise TaskError(409, f"{_title(task, today)} is paused. Nothing was changed.", code="paused",
                        task=one(task_id, today=today))
    if result == "metric":
        raise TaskError(409, "This one checks itself from your Oura ring.", code="metric",
                        task=one(task_id, today=today))
    if result == "not_started":
        start_date = task["start_date"]
        first_day = date.fromisoformat(start_date).strftime("%a %b %-d")
        raise TaskError(409, f"{task['text']} starts {first_day}.",
                        code="not_started", start_date=start_date)
    if result == "skipped":
        raise TaskError(409, "That task was skipped today", code="skipped")
    if result == "not_today":
        raise TaskError(409, "That task is not due today. Nothing was changed.", code="not_today")
    if result == "assignment_changed":
        raise TaskError(409, "This changed since the list loaded. Nothing was changed.",
                        code="assignment_changed", task=one(task_id, today=today))
    if result == "not_done":
        detail = "That task is not done today" if task["recurrence"] is not None else "That task is not done"
        raise TaskError(409, detail, code="not_done")
    if result == "changed_since":
        # A track task's reopen reverses that day's completion only when every
        # row it advanced is still as the completion left it.
        title = _title(task, today)
        raise TaskError(409, f"Nothing was changed. {title} changed since you checked it off; say "
                             f"'I'm on chapter N' to fix it.", code="changed_since", task=one(task_id, today=today))
    # one() also carries week_count and, for a weekly item done late, the
    # missed day it was done for (carried_from).
    return today, one(task_id, today=today) or serialize(task, today, done_on=complete)


class BlockUnread(Exception):
    """The block's details could not be read, so it must not be removed: an
    undo would have nothing to put back (F7)."""


def capture_block(task):
    """What an undo needs to put a task's MILES block back, read before the block
    is removed: {title, start, end}, {"unreadable": True} for an all day block
    (undo then says it is unknown), or None when there is none. Raises
    BlockUnread when the read itself fails or times out; the caller then leaves
    the block and the task alone (the backlog rule: 502 and nothing changed)."""
    event_id = task["calendar_event_id"]
    if not event_id:
        return None
    import calendar_tools
    try:
        event = calendar_tools.get_miles_event(event_id)
    except Exception as exc:
        raise BlockUnread(event_id) from exc
    if event is None:
        return None
    if event["all_day"]:
        return {"unreadable": True}
    return {"title": event["title"], "start": event["start"].isoformat(), "end": event["end"].isoformat()}


def restore_block(task_id, block):
    """Put a removed block back on the MILES calendar and remember its new id.
    Returns "restored", "not_restored" (Google refused) or "unknown"."""
    if block.get("unreadable"):
        return "unknown"
    import calendar_tools
    try:
        _calendar, event_id = calendar_tools.add_miles_event(
            block["title"], datetime.fromisoformat(block["start"]), datetime.fromisoformat(block["end"]))
    except Exception as exc:
        return "not_restored" if getattr(exc, "status_code", None) else "unknown"
    if not event_id:
        return "unknown"
    set_task_calendar_event(task_id, event_id, now())
    return "restored"


def restore_sentence(calendar):
    if calendar == "not_restored":
        return " Its calendar block was removed and I couldn't put it back."
    if calendar == "unknown":
        return " I couldn't confirm whether its calendar block was put back; check your calendar."
    return ""


def to_backlog(task_id, remove_block, drop_from_reviews=None, log=None):
    """remove_block is nightly_review._remove_block_of, passed in by the route:
    it deletes the block only from the MILES calendar and forgets the id."""
    task = get_task(task_id)
    if task is None or task["archived_at"] is not None:
        raise TaskError(404, "No active task with that id")
    if task["recurrence"] is not None:
        raise TaskError(409, "A daily task cannot go to the backlog")
    if task["scheduled_for"] is None:
        raise TaskError(409, "That task is already in the backlog")
    if task["status"] != "pending":
        raise TaskError(409, "Only a pending task can go to the backlog")
    try:
        block = capture_block(task)
    except BlockUnread as exc:
        raise TaskError(502, "The calendar block could not be removed") from exc
    try:
        remove_block(task, now())
    except Exception as exc:
        raise TaskError(502, "The calendar block could not be removed") from exc
    unschedule_task(task_id, now(), log=log, block=block)
    if drop_from_reviews:
        drop_from_reviews(task_id)
    return one(task_id)


# ── Editing (migration 052) ──

def _real_date(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise TaskError(422, f"{name} must be a YYYY-MM-DD date")
    try:
        date.fromisoformat(value)
    except ValueError:
        raise TaskError(422, f"{name} is not a real date") from None
    return value


_PATCH_FIELDS = frozenset({"title", "scheduled_for", "due_date", "weekdays", "repeat", "schedule"})


def validate_patch(body):
    """The whole PATCH body checked before any lookup or write. Returns it
    cleaned (title trimmed). Every problem is 422."""
    if not isinstance(body, dict) or not body:
        raise TaskError(422, "Send at least one of title, scheduled_for, due_date, weekdays, repeat")
    unknown = set(body) - _PATCH_FIELDS
    if unknown:
        raise TaskError(422, f"Unknown fields: {', '.join(sorted(unknown))}")
    clean = dict(body)
    if "repeat" in body:
        if body["repeat"] is not False:
            raise TaskError(422, "repeat only accepts false")
        if len(body) > 1:
            raise TaskError(422, "repeat false cannot be sent with other fields")
    if "title" in body:
        if not isinstance(body["title"], str) or not 1 <= len(body["title"].strip()) <= 200:
            raise TaskError(422, "title must be 1 to 200 characters")
        clean["title"] = body["title"].strip()
    if "scheduled_for" in body:
        if body["scheduled_for"] is None:
            raise TaskError(422, "scheduled_for cannot be null; use the backlog route")
        _real_date(body["scheduled_for"], "scheduled_for")
    if "due_date" in body and body["due_date"] is not None:
        _real_date(body["due_date"], "due_date")
    if "weekdays" in body and not weekdays_valid(body["weekdays"]):
        raise TaskError(422, "weekdays must be a non empty list of distinct days from 1 to 7")
    if "schedule" in body:
        if "weekdays" in body:
            raise TaskError(422, "send a schedule or weekdays, not both")
        try:
            clean["schedule"] = schedules.validate(body["schedule"])
        except schedules.ScheduleError as exc:
            raise TaskError(422, str(exc)) from None
    return clean


def weekdays_valid(days):
    """A non empty list of distinct ISO weekdays, each a real integer 1 to 7.
    Every element is typed and ranged before uniqueness is asked, so a nested
    list or an object is a plain no, never a TypeError."""
    return (isinstance(days, list) and bool(days)
            and all(type(day) is int and 1 <= day <= 7 for day in days)
            and len(set(days)) == len(days))


def _active(task_id):
    task = get_task(task_id)
    if task is None or task["archived_at"] is not None:
        raise TaskError(404, "No active task with that id")
    return task


def patch(task_id, body, block_mover=None):
    """PATCH /tasks/{id}: one change for the whole body, then the block."""
    clean = validate_patch(body)
    task = _active(task_id)
    recurring = task["recurrence"] is not None
    if ("weekdays" in clean or "repeat" in clean or "schedule" in clean) and not recurring:
        raise TaskError(409, "That task does not repeat", code="not_recurring")
    if "weekdays" in clean and schedules.of(task)["kind"] in ("every_n_days", "per_week"):
        # Those kinds have no weekdays; the days live in the schedule (A2).
        raise TaskError(409, "That task's days come from its schedule. Send a schedule instead.",
                        code="schedule_kind")
    if "schedule" in clean and track_of(task) is not None:
        import tracks
        with task_changes.origin("app"):
            try:
                change_id = tracks.set_schedule(task["track_id"], clean["schedule"])
            except tracks.TrackRefused as exc:
                raise TaskError(409, exc.said, code="track_task") from None
        return {"task": one(task_id), "change_id": change_id, "calendar": None}
    if ("scheduled_for" in clean or "due_date" in clean) and recurring:
        raise TaskError(409, "A repeating task has no day or due date", code="not_one_time")
    if track_of(task) is not None and ("title" in clean or "repeat" in clean):
        raise TaskError(409, "That title and repeat come from a track", code="track_task")
    if track_of(task) is not None and "weekdays" in clean:
        # A track task's weekdays are the track's schedule, written only by
        # the track's own writer in one transaction with its tasks.
        import tracks
        with task_changes.origin("app"):
            try:
                change_id = tracks.set_weekdays(task["track_id"], clean["weekdays"])
            except tracks.TrackRefused as exc:
                raise TaskError(409, exc.said, code="track_task") from None
        return {"task": one(task_id), "change_id": change_id, "calendar": None}
    if "schedule" in clean:
        stored = schedules.dumps(clean["schedule"])
        label = schedules.label({"schedule": stored}).lower()
        with task_changes.origin("app"):
            _outcome, change_id = edit_task(task_id, kind="task_repeat", now=now(),
                                            summary=f"making {task['text']} repeat: {label}",
                                            schedule=stored,
                                            weekdays=schedules.legacy_weekdays(clean["schedule"]))
        return {"task": one(task_id), "change_id": change_id, "calendar": None}
    log = {}
    if "repeat" in clean:
        with task_changes.origin("app"):
            archive_task(task_id, now(), kind="task_repeat", summary=f"stopping {task['text']} repeating", log=log)
        return {"task": None, "change_id": log.get("change_id"), "calendar": None}
    fields = {}
    if "title" in clean:
        fields["text"] = clean["title"]
    if "scheduled_for" in clean:
        fields["scheduled_for"] = clean["scheduled_for"]
    if "due_date" in clean:
        fields["due_date"] = clean["due_date"]
    if "weekdays" in clean:
        fields["weekdays"] = weekdays_text(clean["weekdays"])
        fields["schedule"] = None      # days chosen the 052 way: a stored schedule would win
    kind, summary = _edit_words(task, fields)
    with task_changes.origin("app"):
        _outcome, change_id = edit_task(task_id, kind=kind, summary=summary, now=now(), **fields)
    calendar = None
    if ("scheduled_for" in fields and change_id is not None and task["calendar_event_id"]
            and task["scheduled_for"] != fields["scheduled_for"]):
        calendar = (block_mover or move_block)(task["calendar_event_id"],
                                               date.fromisoformat(fields["scheduled_for"]))
    return {"task": one(task_id), "change_id": change_id, "calendar": calendar}


def _edit_words(task, fields):
    """(kind, summary) for an edit, named by what it changed."""
    title = task["text"]
    if set(fields) == {"text"}:
        return "task_rename", f"renaming {title} to {fields['text']}"
    if set(fields) == {"scheduled_for"}:
        day = date.fromisoformat(fields["scheduled_for"])
        return "task_move", f"moving {title} to {day.strftime('%A')}"
    if set(fields) - {"schedule"} == {"weekdays"}:
        words = task_scheduling.repeat_words(weekdays_list(fields["weekdays"]))
        return "task_repeat", f"making {title} repeat {words}"
    return "task_edit", f"editing {title}"


def delete(task_id):
    task = _active(task_id)
    if track_of(task) is not None:
        raise TaskError(409, "That task belongs to a track", code="track_task")
    log = {}
    with task_changes.origin("app"):
        archive_task(task_id, now(), log=log)
    return {"change_id": log.get("change_id")}


# ── Calendar blocks on move and undo ──
# The task write commits first. The block then moves through the guarded,
# MILES only path (calendar_tools.move_miles_event). If Google fails or times
# out, the event is read back once by id to tell moved from not moved.

BLOCK_TIMEOUT_S = 8.0
# How long a queued write waits for the write before it on the same event.
# Past this the earlier write is treated as lost and the queued one is dropped
# rather than sent over it; its caller was already told "unknown".
QUEUE_WAIT_S = 120.0
_INFLIGHT = {}            # event id -> the newest write queued or running for it
_INFLIGHT_LOCK = threading.Lock()


class EarlierWriteLost(Exception):
    """The write before this one never finished, so this one was not sent."""


def _write_after(earlier, event_id, start, end):
    """Runs on the worker: wait for the event's earlier write to finish, however
    it ends, then send this one. Writes to one event are therefore sent one at a
    time and in the order they were asked for, so an undo always lands after
    the move it undoes."""
    import calendar_tools
    if earlier is not None:
        try:
            earlier.result(timeout=QUEUE_WAIT_S)
        except Exception:
            # Ended with an error, this write may go. Still running: lost, so
            # this one is dropped rather than raced against it.
            if not earlier.done():
                raise EarlierWriteLost(event_id) from None
    return calendar_tools.move_miles_event(event_id, start, end)


def _forget(event_id, future):
    with _INFLIGHT_LOCK:
        if _INFLIGHT.get(event_id) is future:
            del _INFLIGHT[event_id]


def move_block(event_id, new_day, timeout=BLOCK_TIMEOUT_S):
    """Put a task's block on new_day at its same time of day. Returns "moved",
    "not_moved" or "unknown", or None when the block is not there any more.

    Only what is known is reported: "moved" when the write or the readback
    shows the block on new_day, "not_moved" only when no write for the event
    can still land (this one finished with an error and none is queued), and
    "unknown" otherwise. A write that is still running is never assumed to
    have failed (F6)."""
    import calendar_tools
    with _INFLIGHT_LOCK:
        busy = _INFLIGHT.get(event_id)
    busy = busy is not None and not busy.done()
    try:
        event = calendar_tools.get_miles_event(event_id)
    except Exception:
        # Nothing was attempted. With an earlier write still running the block
        # may yet move, so that is not known either.
        return "unknown" if busy else "not_moved"
    if event is None:
        return None
    if event["all_day"]:
        return "not_moved"
    start = datetime.combine(new_day, event["start"].time())
    end = start + (event["end"] - event["start"])
    pool = ThreadPoolExecutor(max_workers=1)
    # Check and register in one step, so two callers cannot both find the
    # event idle and send writes that race each other.
    with _INFLIGHT_LOCK:
        earlier = _INFLIGHT.get(event_id)
        if earlier is not None and earlier.done():
            earlier = None
        future = pool.submit(_write_after, earlier, event_id, start, end)
        _INFLIGHT[event_id] = future
    # The entry goes when its write ends, even after the caller has returned.
    future.add_done_callback(lambda done: _forget(event_id, done))
    pool.shutdown(wait=False)        # never wait for a write that timed out
    try:
        future.result(timeout=timeout)
        return "moved"
    except Exception:
        pass
    # Decided before the readback: a write that had ended by now cannot land
    # after it, so the readback is final for it. One still queued or running
    # may land later (the Google error itself can be a TimeoutError, so the
    # exception's type cannot tell the two apart).
    outstanding = not future.done()
    try:
        again = calendar_tools.get_miles_event(event_id)
    except Exception:
        return "unknown"
    if again is None:
        return "unknown"
    if again["start"] == start and not (outstanding and earlier is not None):
        # Behind an earlier write that has not landed yet, the block can sit
        # on new_day only until that write moves it, so that is not known.
        return "moved"
    if outstanding:
        return "unknown"
    with _INFLIGHT_LOCK:
        later = _INFLIGHT.get(event_id)
    # A newer write queued meanwhile may still move it.
    return "unknown" if later is not None and later is not future and not later.done() else "not_moved"


def block_sentence(calendar, old_day, today):
    """The reply's words about the block, after the move sentence."""
    if calendar == "not_moved":
        return f" Its calendar block is still on {_spoken_day(old_day, today)}; I couldn't move it."
    if calendar == "unknown":
        return " I couldn't confirm whether its calendar block moved; check your calendar."
    return ""


def _spoken_day(day, today):
    from task_intent import day_words
    return day_words(day, today)


def reschedule(task_id, new_day, summary, block_mover=None):
    """Move a one time task to new_day: the task first, then its block.
    Returns (change id, calendar outcome, the old day or None)."""
    task = _active(task_id)
    _outcome, change_id = edit_task(task_id, kind="task_move", summary=summary, now=now(),
                                    scheduled_for=new_day.isoformat())
    calendar = None
    if change_id is not None and task["calendar_event_id"]:
        calendar = (block_mover or move_block)(task["calendar_event_id"], new_day)
    old = date.fromisoformat(task["scheduled_for"]) if task["scheduled_for"] else None
    return change_id, calendar, old


# ── Undo ──

def undo(change_id=None, block_mover=None, block_restorer=None):
    """Reverse a change: the newest (voice) or the one named (the app). Returns
    {"said", "task", "calendar"}. Raises task_changes.UndoRefused when nothing
    is changed."""
    change = task_changes.undo(change_id)
    if change["kind"] == "calendar":
        return {"said": _undo_calendar(change), "task": None, "calendar": None}
    task_id, calendar, said = None, None, f"Undid {change['summary']}."
    for record in change["records"]:
        if record["table"] == "tasks":
            task_id = record["key"]["id"]
            before, after = record["before"], record["after"]
            if (change["kind"] in ("task_move", "task_edit") and before and after
                    and before.get("calendar_event_id") and before.get("scheduled_for")
                    and before["scheduled_for"] != after.get("scheduled_for")):
                old = date.fromisoformat(after["scheduled_for"])
                calendar = (block_mover or move_block)(before["calendar_event_id"],
                                                       date.fromisoformat(before["scheduled_for"]))
                said += block_sentence(calendar, old, date.fromisoformat(task_day(now())))
            break
    if change["kind"] == "task_backlog" and task_id:
        block = next((r["before"] for r in change["records"] if r["table"] == "calendar_block"), None)
        if block:
            calendar = (block_restorer or restore_block)(task_id, block)
            said += restore_sentence(calendar)
    return {"said": said, "task": one(task_id) if task_id else None, "calendar": calendar}


def _undo_calendar(change):
    """Hand a calendar change to the calendar's own undo, which holds it in
    memory for 30 minutes. A restart loses it; then nothing is changed."""
    import calendar_tools
    said = calendar_tools.undo_change(change["id"])
    if said is None:
        raise task_changes.UndoRefused(
            "calendar_gone", "Nothing was changed. I no longer hold that calendar change, so I can't "
                             "undo it. Change the event by name instead.")
    task_changes.mark_undone(change["id"])
    return said
