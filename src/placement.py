"""Optional calendar placement (migration 055, piece B of
docs/work/pause-schedules-coach-contract.md).

An item (a task or a track) with placed=1 gets a block on the MILES calendar
on each day it is due, today and the next two days. reconcile(day) is the one
function that decides and writes. It never re-creates:

- it works out the target, the (item, slot) pairs the rules choose;
- an active placement already at its slot is left alone;
- one at another slot is moved;
- one whose item no longer qualifies (done, paused, archived, unplaced,
  removed, sent to the backlog, or no slot left) is deleted and marked
  removed;
- a qualifying item with no placement gets a new block.

A run that finds nothing to do writes nothing, to Google or to the database.

Calendar safety. Every write goes through the guarded MILES only path in
calendar_tools (add_miles_event, move_miles_event, delete_miles_event), one
write at a time per event. Before a move or a delete the event is read from
the MILES calendar and must carry this module's tag for this exact item and
day (TAG), so an event that is not provably a block placed here is never
touched: Evallo sessions and every other event are only ever read, as busy
time. The Evallo guard in calendar_tools still runs on every write.

The rules for the slot:
- the item's window, else 07:00 to 21:00 for workout and cardio; other kinds
  have no default and are not placed until he gives one;
- busy: every busy event on his calendars (calendar_tools.busy_blocks, with
  its roles and the Evallo filter), his sleep and the wind down before bed
  (config), and the other workout and cardio blocks;
- the earliest free slot of the item's length, on a five minute mark;
- never two workout or cardio blocks less than 60 minutes apart, and never a
  hard item ending less than 3 hours before bedtime;
- an item whose layout row has after_position goes right after that row's
  block that day (a placed item, or a calendar event titled with the
  routine's name), when that slot is free; otherwise it is placed normally;
- runs during the day place only slots that start after now plus 15 minutes.
  A block of today that starts before then is left as it is, whatever
  happens to its item: it is under way or about to be, and it is his record.

Outcomes. A create or delete that fails or times out is read back (the event
id, or the tag for a create whose answer was lost) and recorded as created,
not_created, removed, not_removed or unknown. A move records moved, not_moved
or unknown, as a task block's move does. A write that may still land is never
recorded as failed; an unknown placement is read back and retried by the
next run. Database writes never wait on Google, and a Google failure never
undoes them: the setting write (schedule, unschedule) commits first and the
run happens after, in the background.

When it runs: after a change to a placed item, the layout or a pause (the
pause seam pauses.AFTER_CHANGE, the change log's seam
task_changes.AFTER_WRITE, and the REST routes), at the 04:00 task day and
after a calendar change to a non-MILES event (tick, from the sessions timer).
MILES events are left out of that check, so its own writes never trigger it.

Placement runs never write task_changes rows, so they never block his undo.
"""

import fcntl
import hashlib
import json
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

import config
import pauses
import schedules
import task_changes

KINDS = ("task", "track")
DAYS_AHEAD = 2
LEAD = timedelta(minutes=15)
STEP_MIN = 5
WORKOUT = ("workout", "cardio")
WORKOUT_GAP = timedelta(minutes=60)
HARD_BEFORE_BED = timedelta(hours=3)
MIN_DURATION, MAX_DURATION = 5, 480
# A claimed create younger than this may still be running in another process.
IN_FLIGHT = timedelta(minutes=5)
# How long a create that timed out keeps its claim while its tag is not found.
# Past it the claim goes and the item is made again; a copy that lands later
# still is found by its tag and deleted (_sweep).
LATE_GRACE = timedelta(minutes=15)
# How long one Google write may take before it is read back.
WRITE_TIMEOUT_S = 8.0
TAG = "milesPlacement"
NO_SLOT_NOTE = "Couldn't find a time today."
DESCRIPTION = "Placed by MILES. Say 'unschedule {title}' to stop."


class PlacementRefused(Exception):
    """A setting write that changed nothing. said is the whole sentence."""

    def __init__(self, said, code="refused"):
        super().__init__(said)
        self.said, self.code = said, code


def _refuse(text, code="refused"):
    raise PlacementRefused(f"Nothing was changed. {text}", code)


# ── Clock and connections ──

def _zone():
    import database
    return database.TASK_ZONE


def _now():
    """Now as an aware New York datetime."""
    import database
    return database.task_clock().replace(tzinfo=_zone())


def _today(now=None):
    import database
    return database.task_day((now or _now()).replace(tzinfo=None))


def _connect():
    import database
    conn = sqlite3.connect(database.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _hhmm(text):
    hours, minutes = (int(part) for part in text.split(":"))
    return time(hours, minutes)


def _at(day, hhmm):
    return datetime.combine(date.fromisoformat(day), _hhmm(hhmm), tzinfo=_zone())


def _shift(day, n):
    return (date.fromisoformat(day) + timedelta(days=n)).isoformat()


def bedtime(day):
    """The bedtime of the night that starts on `day`. A bedtime before noon is
    after midnight, so it falls on the next date."""
    clock = _hhmm(config.PLACEMENT_BEDTIME)
    on = day if clock.hour >= 12 else _shift(day, 1)
    return datetime.combine(date.fromisoformat(on), clock, tzinfo=_zone())


def sleep_blocks(day):
    """Last night's sleep until the wake time of `day`, and tonight's from the
    wind down before bed until tomorrow's wake time."""
    wind = timedelta(minutes=config.PLACEMENT_WIND_DOWN_MIN)
    return [(bedtime(_shift(day, -1)) - wind, _at(day, config.PLACEMENT_WAKE)),
            (bedtime(day) - wind, _at(_shift(day, 1), config.PLACEMENT_WAKE))]


def _iso(moment):
    return moment.astimezone(_zone()).isoformat()


def _parse(text):
    return datetime.fromisoformat(text).astimezone(_zone())


def _aware(moment):
    """A naive local time from calendar_tools (the process's own zone) as aware."""
    return moment.astimezone() if moment.tzinfo is None else moment


def _round_up(moment):
    whole = moment.replace(second=0, microsecond=0)
    if whole < moment:
        whole += timedelta(minutes=1)
    return whole + timedelta(minutes=(-whole.minute) % STEP_MIN)


def tag(kind, item_id, day):
    return f"{kind}:{item_id}:{day}"


# ── The items ──

@dataclass
class Want:
    """One qualifying item on one day."""
    kind: str
    id: int
    title: str
    task: dict
    category: str | None
    intensity: str | None
    duration: timedelta
    window: tuple
    layout: dict | None = None
    order: tuple = field(default_factory=tuple)

    @property
    def key(self):
        return (self.kind, self.id)

    @property
    def workout(self):
        return self.category in WORKOUT


def _table(kind):
    return "tasks" if kind == "task" else "tracks"


def _title(kind, row):
    return row["text"] if kind == "task" else row["name"]


def _rows(conn, sql, args=()):
    return [dict(row) for row in conn.execute(sql, args).fetchall()]


def placed_items(conn):
    """(kind, row) for every active item with placed=1."""
    found = [("task", row) for row in _rows(
        conn, "SELECT * FROM tasks WHERE placed = 1 AND archived_at IS NULL ORDER BY id")]
    found += [("track", row) for row in _rows(
        conn, "SELECT * FROM tracks WHERE placed = 1 AND archived_at IS NULL ORDER BY id")]
    return found


def task_of(conn, kind, row):
    """The task that stands for the item on the list: the task itself, or a
    track's main task. None when there is none."""
    if kind == "task":
        return row
    found = _rows(conn, "SELECT * FROM tasks WHERE track_id = ? AND track_role = 'main' "
                        "AND archived_at IS NULL ORDER BY id LIMIT 1", (row["id"],))
    return found[0] if found else None


def category_of(conn, kind, row):
    if kind == "track":
        return row.get("category")
    return schedules.category_of(conn, row)


def intensity_of(conn, kind, row, task):
    value = row.get("intensity")
    if value is None and task is not None and kind == "task" and task.get("track_id"):
        found = conn.execute("SELECT intensity FROM tracks WHERE id = ?", (task["track_id"],)).fetchone()
        value = found[0] if found else None
    return value


def window_of(row, category):
    """("HH:MM", "HH:MM") or None: his window, else the workout default."""
    if row.get("window_start") and row.get("window_end"):
        return row["window_start"], row["window_end"]
    if category in WORKOUT:
        return config.PLACEMENT_DEFAULT_WINDOW
    return None


def _completed(conn, task_id, day):
    return conn.execute("SELECT 1 FROM task_completions WHERE task_id = ? AND date = ?",
                        (task_id, day)).fetchone() is not None


def _skipped(conn, task_id, day):
    return conn.execute("SELECT 1 FROM task_skips WHERE task_id = ? AND date = ?",
                        (task_id, day)).fetchone() is not None


def due(conn, task, day, today):
    """Whether the task is on the list and still to do on `day`."""
    if task.get("archived_at") is not None:
        return False
    if task["recurrence"] is not None:
        found = schedules.presence(conn, task, day, today)
        if not found.shown or found.paused:
            return False
        if _completed(conn, task["id"], day) or _skipped(conn, task["id"], day):
            return False
        if found.due_day and found.due_day != day and _completed(conn, task["id"], found.due_day):
            return False
        return True
    # A one time task: pending, dated that day (today also holds the overdue
    # ones), and not already blocked by the nightly review's own block.
    if task["status"] != "pending" or not task["scheduled_for"] or task.get("calendar_event_id"):
        return False
    if (task["scheduled_for"] > day) if day == today else (task["scheduled_for"] != day):
        return False
    return pauses.paused_on(conn, task, day) is None


def _layout_row(layout, kind, row, task):
    """The weekly layout row of this item that day, or None."""
    ids = {("task", task["id"])} if task else set()
    if kind == "track":
        ids.add(("track", row["id"]))
    elif task and task.get("track_id"):
        ids.add(("track", task["track_id"]))
    for plan in layout:
        if (plan["item_kind"], plan["item_id"]) in ids:
            return plan
    return None


def wants(conn, day, today):
    """Every qualifying item on `day`, as Want, in the order they are placed:
    the layout's order, items placed after another last."""
    layout = _rows(conn, "SELECT * FROM week_plan WHERE weekday = ? ORDER BY position, id",
                   (date.fromisoformat(day).isoweekday(),))
    found = []
    for kind, row in placed_items(conn):
        if not row.get("duration_min"):
            continue
        task = task_of(conn, kind, row)
        if task is None or not due(conn, task, day, today):
            continue
        category = category_of(conn, kind, row)
        window = window_of(row, category)
        if window is None:
            continue
        plan = _layout_row(layout, kind, row, task)
        after = plan is not None and plan["after_position"] is not None
        found.append(Want(kind, row["id"], _title(kind, row), task, category,
                          intensity_of(conn, kind, row, task), timedelta(minutes=row["duration_min"]),
                          window, plan, (after, plan["position"] if plan else 10 ** 6, kind, row["id"])))
    found.sort(key=lambda want: want.order)
    return found, layout


# ── Slots ──

def _overlaps(slot, blocks):
    return any(slot[0] < end and start < slot[1] for start, end in blocks)


def _bounds(want, day, cutoff):
    lo, hi = _at(day, want.window[0]), _at(day, want.window[1])
    if cutoff is not None:
        lo = max(lo, cutoff)
    if want.intensity == "hard":
        hi = min(hi, bedtime(day) - HARD_BEFORE_BED)
    return lo, hi


def _blocked(want, day, busy, workouts):
    import calendar_tools
    blocks = list(busy) + sleep_blocks(day)
    if want.workout:
        blocks += [(start - WORKOUT_GAP, end + WORKOUT_GAP) for start, end in workouts]
    return calendar_tools.merge_busy(sorted(blocks))


def choose(want, day, busy, workouts, cutoff=None, start_at=None):
    """The earliest free slot of the item's length, or the slot starting at
    start_at when that one is free ("after"). None when nothing fits."""
    import calendar_tools
    lo, hi = _bounds(want, day, cutoff)
    blocks = _blocked(want, day, busy, workouts)
    if start_at is not None:
        slot = (start_at, start_at + want.duration)
        if lo <= slot[0] and slot[1] <= hi and not _overlaps(slot, blocks):
            return slot
        return None
    if hi <= lo:
        return None
    for start, end in calendar_tools.free_gaps(blocks, lo, hi):
        first = _round_up(start)
        if first + want.duration <= end:
            return first, first + want.duration
    return None


def _routine_end(events, title):
    """The end of the first calendar event that day titled with the routine's
    name (not one of MILES's own placements), or None."""
    wanted = " ".join((title or "").casefold().split())
    if not wanted:
        return None
    for event in events:
        if event.get("all_day"):
            continue
        name = " ".join((event.get("title") or "").casefold().split())
        if name == wanted or re.search(rf"(?<![a-z0-9]){re.escape(wanted)}(?![a-z0-9])", name):
            return _parse(event["end"])
    return None


# ── Reading his calendar ──

class CalendarUnclear(Exception):
    """A calendar that blocks his time could not be read, so free time is not known."""


def _busy(day, exclude_ids):
    import calendar_tools
    start = _at(day, "00:00")
    busy, unreadable = calendar_tools.busy_blocks(start, start + timedelta(days=1), exclude_ids)
    if unreadable and calendar_tools._unreadable_blocking(unreadable):
        raise CalendarUnclear(day)
    return [(_aware(a), _aware(b)) for a, b in busy]


def _events(day, exclude_ids):
    import calendar_tools
    start = _at(day, "00:00")
    window = calendar_tools.events_for_app(start, start + timedelta(days=1))
    return [e for e in window["events"] if e["id"] not in exclude_ids]


# ── Google writes, one at a time, read back when they fail ──

class _Late(Exception):
    """The write did not answer in time; it may still land."""


def _bounded(fn, *args, **kwargs):
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn, *args, **kwargs)
    pool.shutdown(wait=False)
    try:
        return future.result(timeout=WRITE_TIMEOUT_S)
    except TimeoutError:
        # Our wait ran out, or Google's own call timed out (the client raises
        # a TimeoutError too): either way the write may still land.
        raise _Late() from None


def _day_window(day):
    start = _at(day, "00:00")
    return start, start + timedelta(days=1, hours=6)


def _create(want, day, slot):
    """(outcome, event id). created, not_created or unknown."""
    import calendar_tools
    marker = tag(want.kind, want.id, day)
    late = False
    try:
        _calendar, event_id = _bounded(calendar_tools.add_miles_event, want.title, slot[0], slot[1],
                                       DESCRIPTION.format(title=want.title), {TAG: marker})
        if event_id:
            return "created", event_id
    except _Late:
        late = True
    except Exception as exc:
        print(f"Placement create failed: {type(exc).__name__}", flush=True)
    try:
        found = calendar_tools.miles_events_tagged(TAG, marker, *_day_window(day))
    except Exception:
        return "unknown", None
    if found:
        for extra in found[1:]:
            _delete_event(extra, want.kind, want.id, day)
        return "created", found[0]
    # A write that timed out may still land, so it is not known to have failed.
    return ("unknown" if late else "not_created"), None


def _delete_event(event_id, kind, item_id, day):
    """removed, not_removed, not_ours or unknown. Never touches an event that
    is not this item's block on that day: the tag and the Evallo properties
    are checked on one read, and the delete is conditional on its etag
    (calendar_tools.placement_write)."""
    import calendar_tools
    late = False
    try:
        outcome = _bounded(calendar_tools.placement_write, event_id, TAG, tag(kind, item_id, day), delete=True)
        if outcome == "gone":
            return "removed"              # already gone: he deleted it, or it never landed
        if outcome == "not_ours":
            return "not_ours"
        return "removed"
    except calendar_tools.EvalloProtectedError:
        return "not_ours"                 # the guard refused before any write: never retried
    except calendar_tools.EventChanged:
        return "not_removed"              # changed since the check: nothing written, the next run reads it again
    except _Late:
        late = True
    except Exception as exc:
        print(f"Placement delete failed: {type(exc).__name__}", flush=True)
    try:
        still = calendar_tools.get_miles_event(event_id)
    except Exception:
        return "unknown"
    if still is None:
        return "removed"
    return "unknown" if late else "not_removed"


def _move_event(event_id, kind, item_id, day, slot):
    """moved, not_moved, gone, not_ours or unknown. The tag and the Evallo
    properties are checked on one read, and the move is conditional on its
    etag (calendar_tools.placement_write)."""
    import calendar_tools
    late = False
    try:
        outcome = _bounded(calendar_tools.placement_write, event_id, TAG, tag(kind, item_id, day),
                           start=slot[0], end=slot[1])
        if outcome == "gone":
            return "gone"
        if outcome == "not_ours":
            return "not_ours"
        return "moved"
    except calendar_tools.EvalloProtectedError:
        return "not_ours"
    except calendar_tools.EventChanged:
        return "not_moved"
    except _Late:
        late = True
    except Exception as exc:
        print(f"Placement move failed: {type(exc).__name__}", flush=True)
    try:
        again = calendar_tools.get_miles_event(event_id)
    except Exception:
        return "unknown"
    if again is None:
        return "unknown"
    if _aware(again["start"]) == slot[0] and _aware(again["end"]) == slot[1]:
        return "moved"
    return "unknown" if late else "not_moved"


# ── The database side, each write its own short transaction ──

def _write(fn):
    with closing(_connect()) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            return fn(conn)


def _claim(want, day, slot, now):
    """Insert the active row before the create, so two runs never both create
    one. None when another run holds it."""
    stamp = now.isoformat()

    def insert(conn):
        try:
            return conn.execute(
                "INSERT INTO placements (item_kind, item_id, day, event_id, starts_at, ends_at, state, "
                "outcome, created_at, updated_at) VALUES (?, ?, ?, NULL, ?, ?, 'active', 'pending', ?, ?)",
                (want.kind, want.id, day, _iso(slot[0]), _iso(slot[1]), stamp, stamp)).lastrowid
        except sqlite3.IntegrityError:
            return None
    return _write(insert)


def _update(row_id, now, **values):
    values["updated_at"] = now.isoformat()
    names = ", ".join(f"{name} = ?" for name in values)
    _write(lambda conn: conn.execute(f"UPDATE placements SET {names} WHERE id = ?",
                                     (*values.values(), row_id)))


def _drop(row_id):
    _write(lambda conn: conn.execute("DELETE FROM placements WHERE id = ?", (row_id,)))


def _set_miss(kind, item_id, day, missed):
    """Record or clear "no slot that day", writing only when it changes."""
    def apply(conn):
        there = conn.execute("SELECT 1 FROM placement_misses WHERE item_kind = ? AND item_id = ? AND day = ?",
                             (kind, item_id, day)).fetchone() is not None
        if missed and not there:
            conn.execute("INSERT INTO placement_misses (item_kind, item_id, day) VALUES (?, ?, ?)",
                         (kind, item_id, day))
        elif there and not missed:
            conn.execute("DELETE FROM placement_misses WHERE item_kind = ? AND item_id = ? AND day = ?",
                         (kind, item_id, day))
    with closing(_connect()) as conn:
        there = conn.execute("SELECT 1 FROM placement_misses WHERE item_kind = ? AND item_id = ? AND day = ?",
                             (kind, item_id, day)).fetchone() is not None
    if there != bool(missed):
        _write(apply)


# ── One run ──

@contextmanager
def _run_lock():
    """One reconcile at a time across the server, voice and the timer."""
    import database
    with open(f"{database.DB_PATH}.placement.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _active(conn, day):
    return _rows(conn, "SELECT * FROM placements WHERE day = ? AND state = 'active' ORDER BY id", (day,))


def _slot(row):
    return _parse(row["starts_at"]), _parse(row["ends_at"])


KEEP = "keep"


def _sweep(day, now, cutoff, active, frozen, skip, report):
    """One read of every tagged block of the day (review, Nov 30 2026):
    - a row whose block is not there any more (he deleted it) is forgotten,
      so the item is placed again instead of passing as unchanged;
    - a second tagged copy of a row's block (a create that landed after its
      claim was given up and the item was made again) is deleted, tag checked.
    Frozen rows and the keys still in flight are left alone, and so is a
    tagged event no active row's key names. When the read fails nothing is
    changed. Returns the active rows that remain."""
    import calendar_tools
    try:
        tagged = calendar_tools.miles_events_with_key(TAG, *_day_window(day))
    except Exception:
        return active
    held = {r["event_id"] for r in active}
    rows_by_tag = {tag(r["item_kind"], r["item_id"], day): r for r in active}
    in_flight = {tag(*key, day) for key in skip}
    kept = []
    for row in active:
        key = (row["item_kind"], row["item_id"])
        if key in frozen or row["event_id"] in tagged:
            kept.append(row)
            continue
        # Not among the tagged blocks: gone, or an event without this tag.
        try:
            private = calendar_tools.miles_event_private(row["event_id"])
        except Exception:
            kept.append(row)
            continue
        if private is not None and private.get(TAG) != tag(*key, day):
            kept.append(row)              # not ours: the delete or move step says so, writing nothing
            continue
        if private is not None:
            kept.append(row)
            continue
        _update(row["id"], now, state="removed", outcome="gone")
        report.append(("verify", *key, "gone"))
    for event_id, (value, starts) in tagged.items():
        if event_id in held or value in in_flight or value not in rows_by_tag:
            continue
        if cutoff is not None and starts is not None and _aware(starts) <= cutoff:
            continue                      # under way: never deleted
        row = rows_by_tag[value]
        outcome = _delete_event(event_id, row["item_kind"], row["item_id"], day)
        report.append(("duplicate", row["item_kind"], row["item_id"], outcome))
    return kept


def reconcile(day, now=None):
    """Bring the MILES blocks of `day` in line with the rules. Returns the
    writes it made as (action, kind, item id, outcome); empty when there was
    nothing to do, in which case nothing was written anywhere."""
    now = now or _now()
    with _run_lock():
        return _reconcile(day, now)


def _reconcile(day, now):
    today = _today(now)
    if day < today:
        return []
    cutoff = now + LEAD if day == today else None
    report = []
    with closing(_connect()) as conn:
        wanted, layout = wants(conn, day, today)
        active = _active(conn, day)
        categories = {}
        for row in active:
            key = (row["item_kind"], row["item_id"])
            item = _rows(conn, f"SELECT * FROM {_table(key[0])} WHERE id = ?", (key[1],))
            categories[key] = category_of(conn, key[0], item[0]) if item else None
    by_key = {want.key: want for want in wanted}

    # Creates whose answer was lost: read back by the tag, unless another run
    # may still be making them.
    skip = set()
    settled = []
    for row in active:
        key = (row["item_kind"], row["item_id"])
        if row["event_id"]:
            settled.append(row)
            continue
        if row["outcome"] == "pending" and _parse(row["updated_at"]) > now - IN_FLIGHT:
            skip.add(key)
            continue
        import calendar_tools
        try:
            found = calendar_tools.miles_events_tagged(TAG, tag(*key, day), *_day_window(day))
        except Exception:
            skip.add(key)
            continue
        if found:
            for extra in found[1:]:
                _delete_event(extra, *key, day)
            _update(row["id"], now, event_id=found[0], outcome="created")
            settled.append(dict(row, event_id=found[0], outcome="created"))
            report.append(("adopt", *key, "created"))
        elif row["outcome"] in ("pending", "unknown") and _parse(row["updated_at"]) > now - LATE_GRACE:
            # A create that timed out may still be on its way (its thread runs
            # on after _bounded gave up): keep the claim, so no second insert
            # goes out beside it (review, Nov 30 2026).
            skip.add(key)
        else:
            _drop(row["id"])
            report.append(("forget", *key, "not_created"))
    active = settled

    frozen = {(r["item_kind"], r["item_id"]): r for r in active
              if cutoff is not None and _slot(r)[0] <= cutoff}
    active = _sweep(day, now, cutoff, active, frozen, skip, report)
    open_keys =[w.key for w in wanted if w.key not in frozen and w.key not in skip]
    busy, events, unclear = [], None, False
    if open_keys:
        moving = {r["event_id"] for r in active if (r["item_kind"], r["item_id"]) not in frozen}
        try:
            busy = _busy(day, moving)
        except Exception as exc:
            print(f"Placement could not read the calendar: {type(exc).__name__}", flush=True)
            unclear = True

    workouts = [_slot(r) for key, r in frozen.items() if categories.get(key) in WORKOUT]
    existing = {(r["item_kind"], r["item_id"]): r for r in active
                if (r["item_kind"], r["item_id"]) not in frozen}
    targets = {}
    for want in wanted:
        if want.key in skip:
            continue
        if want.key in frozen:
            targets[want.key] = _slot(frozen[want.key])
            continue
        if unclear:
            targets[want.key] = KEEP
            continue
        start_at = None
        if want.layout is not None and want.layout["after_position"] is not None:
            before = next((p for p in layout if p["position"] == want.layout["after_position"]), None)
            if before is not None and before["item_kind"] in KINDS:
                earlier = next((w for w in wanted if w.layout is not None and w.layout["id"] == before["id"]),
                               None)
                slot = targets.get(earlier.key) if earlier else None
                start_at = slot[1] if slot and slot != KEEP else None
            elif before is not None and before["item_kind"] == "hevy_routine":
                if events is None:
                    try:
                        events = _events(day, {r["event_id"] for r in active})
                    except Exception:
                        events = []
                start_at = _routine_end(events, before["routine_title"])
        slot = choose(want, day, busy, workouts, cutoff, start_at) if start_at is not None else None
        if slot is None:
            slot = choose(want, day, busy, workouts, cutoff)
            held = existing.get(want.key)
            if held is not None:
                # A block still free where it is stays there unless an earlier
                # slot opened. Without this, "now plus 15 minutes" creeping
                # forward would move a block a little later on every run.
                stay = choose(want, day, busy, workouts, cutoff, _slot(held)[0])
                if stay is not None and (slot is None or slot[0] >= stay[0]):
                    slot = stay
        targets[want.key] = slot
        if slot is not None:
            busy = busy + [slot]
            if want.workout:
                workouts.append(slot)

    # Where each block is now. The plan freed every movable block's slot up
    # front, so a block is only moved or made into a slot no other block
    # still holds: when a move fails, the block stays where it was and nothing
    # is put on top of it (review, Nov 30 2026). The next run plans again.
    occupied = {(r["item_kind"], r["item_id"]): _slot(r) for r in active}

    def taken(slot, key):
        return any(other != key and _overlaps(slot, [held]) for other, held in occupied.items())

    placed = set()
    moves = []
    for row in active:
        key = (row["item_kind"], row["item_id"])
        if key in frozen:
            placed.add(key)
            continue
        target = targets.get(key) if key in by_key else None
        if target == KEEP or (target is not None and target == _slot(row)):
            placed.add(key)
            continue
        if target is None:
            outcome = _delete_event(row["event_id"], *key, day)
            if outcome in ("removed", "not_ours"):
                _update(row["id"], now, state="removed", outcome=outcome)
                occupied.pop(key, None)
            elif outcome != row["outcome"]:
                _update(row["id"], now, outcome=outcome)
            report.append(("delete", *key, outcome))
            continue
        moves.append((row, key, target))

    progress = True
    while moves and progress:
        progress, waiting = False, []
        for row, key, target in moves:
            if taken(target, key):
                waiting.append((row, key, target))
                continue
            progress = True
            outcome = _move_event(row["event_id"], *key, day, target)
            if outcome == "moved":
                _update(row["id"], now, starts_at=_iso(target[0]), ends_at=_iso(target[1]), outcome="moved")
                occupied[key] = target
                placed.add(key)
            elif outcome in ("gone", "not_ours"):
                # The block is not there any more (or not ours): forget it, and a
                # new one is made below.
                _update(row["id"], now, state="removed", outcome=outcome)
                occupied.pop(key, None)
            else:
                if outcome != row["outcome"]:
                    _update(row["id"], now, outcome=outcome)
                if outcome == "unknown":
                    # It may be at either slot: neither is given to another block.
                    occupied[(key, "maybe")] = target
                placed.add(key)
            report.append(("move", *key, outcome))
        moves = waiting
    for row, key, target in moves:
        # Its new slot is still held by a block that did not move: it stays put.
        placed.add(key)
        report.append(("move", *key, "deferred"))

    for want in wanted:
        target = targets.get(want.key)
        if want.key in placed or want.key in skip or target in (None, KEEP):
            continue
        if taken(target, want.key):
            report.append(("create", *want.key, "deferred"))
            continue
        row_id = _claim(want, day, target, now)
        if row_id is None:
            continue
        outcome, event_id = _create(want, day, target)
        if outcome == "created":
            _update(row_id, now, event_id=event_id, outcome="created")
        elif outcome == "not_created":
            _drop(row_id)
        else:
            _update(row_id, now, outcome="unknown")
        report.append(("create", *want.key, outcome))

    if not unclear:
        missed = {want.key for want in wanted if want.key not in skip and targets.get(want.key) is None}
        with closing(_connect()) as conn:
            noted = {(r["item_kind"], r["item_id"]) for r in conn.execute(
                "SELECT item_kind, item_id FROM placement_misses WHERE day = ?", (day,))}
        for key in missed | noted:
            _set_miss(*key, day, key in missed)
    return report


def days(now=None):
    today = _today(now)
    return [_shift(today, n) for n in range(DAYS_AHEAD + 1)]


def reconcile_all(now=None):
    """reconcile for today and the next two days. A day that fails is logged
    and never stops the others."""
    now = now or _now()
    report = []
    for day in days(now):
        try:
            report += reconcile(day, now)
        except Exception as exc:
            print(f"Placement run for {day} failed: {type(exc).__name__}", flush=True)
    return report


# ── When it runs ──

def has_work(conn=None):
    """Anything placed, or any block still to clean up. Cheap, and False on a
    database before migration 055."""
    if conn is None:
        with closing(_connect()) as own:
            return has_work(own)
    try:
        return conn.execute(
            "SELECT EXISTS (SELECT 1 FROM tasks WHERE placed = 1) OR EXISTS (SELECT 1 FROM tracks WHERE placed = 1) "
            "OR EXISTS (SELECT 1 FROM placements WHERE state = 'active' AND day >= ?)",
            (_today(),)).fetchone()[0] == 1
    except sqlite3.Error:
        return False


# How a requested run is started. None: a daemon thread, so no reply waits on
# Google. Tests set a callable that runs it at once.
RUNNER = None
_QUEUE_LOCK = threading.Lock()
_QUEUED = {"waiting": False}


def _in_thread(fn):
    with _QUEUE_LOCK:
        if _QUEUED["waiting"]:
            return                        # a run that has not started yet will see this change too
        _QUEUED["waiting"] = True

    def body():
        with _QUEUE_LOCK:
            _QUEUED["waiting"] = False
        fn()
    threading.Thread(target=body, daemon=True, name="placement").start()


def _run_requested():
    try:
        reconcile_all()
    except Exception as exc:
        print(f"Placement run failed: {type(exc).__name__}", flush=True)


def request(reason=""):
    """Ask for a run after a change. Nothing happens when nothing is placed.
    Never raises: a change he made is never undone by a placement problem."""
    try:
        if not has_work():
            return False
        (RUNNER or _in_thread)(_run_requested)
        return True
    except Exception as exc:
        print(f"Placement request failed: {type(exc).__name__}", flush=True)
        return False


def _after_pause(kind, target, started):
    request("pause")


def _after_write():
    request("change")


def register():
    """Join the seams. Safe to call more than once."""
    if _after_pause not in pauses.AFTER_CHANGE:
        pauses.AFTER_CHANGE.append(_after_pause)
    if _after_write not in task_changes.AFTER_WRITE:
        task_changes.AFTER_WRITE.append(_after_write)


register()


# ── The timer: the 04:00 task day and calendar changes ──

def _setting(conn, name):
    row = conn.execute("SELECT value FROM task_settings WHERE name = ?", (name,)).fetchone()
    return row[0] if row else None


def _store(name, value):
    _write(lambda conn: conn.execute(
        "INSERT INTO task_settings (name, value) VALUES (?, ?) "
        "ON CONFLICT(name) DO UPDATE SET value = excluded.value", (name, value)))


def calendar_fingerprint(now=None):
    """A hash of every event that is not on the MILES calendar, today to two
    days ahead: its id, times and whether it blocks time. MILES events (its
    own blocks among them) are left out, so its own writes never change it.
    Only the hash is stored, never an event."""
    import calendar_tools
    first = days(now)[0]
    start = _at(first, "00:00")
    window = calendar_tools.events_for_app(start, start + timedelta(days=DAYS_AHEAD + 1))
    if window["unreadable"]:
        raise CalendarUnclear("unreadable")
    seen = sorted((e["calendar_id"], e["id"], e["start"], e["end"], e["transparent"], e["declined"])
                  for e in window["events"] if not e["editable"])
    return hashlib.sha256(json.dumps(seen).encode()).hexdigest()


def tick(now=None):
    """What the sessions timer runs. Reconciles when the task day turned,
    when a non-MILES event changed, or when a placement waits for a retry.
    Returns the reasons, or [] when it did nothing."""
    now = now or _now()
    if now.tzinfo is None:
        now = now.replace(tzinfo=_zone())
    if not has_work():
        return []
    today = _today(now)
    with closing(_connect()) as conn:
        last_day = _setting(conn, "placement_day")
        last_print = _setting(conn, "placement_calendar")
        retry = conn.execute("SELECT EXISTS (SELECT 1 FROM placements WHERE state = 'active' AND day >= ? "
                             "AND (event_id IS NULL OR outcome IN ('unknown', 'not_moved', 'not_removed')))",
                             (today,)).fetchone()[0] == 1
    reasons = []
    if last_day != today:
        reasons.append("day")
    try:
        printed = calendar_fingerprint(now)
    except Exception:
        printed = None
    if printed is not None and printed != last_print:
        reasons.append("calendar")
    if retry:
        reasons.append("retry")
    if not reasons:
        return []
    reconcile_all(now)
    if last_day != today:
        _store("placement_day", today)
    if printed is not None and printed != last_print:
        _store("placement_calendar", printed)
    return reasons


# ── What a Task shows ──

def task_state(task, today):
    """(has an active placement today, placement_note) for a task dict."""
    keys = [("task", task["id"])]
    track_id = task["track_id"] if "track_id" in task.keys() else None
    role = task["track_role"] if "track_role" in task.keys() else None
    if track_id and role == "main":
        keys.append(("track", track_id))
    import database
    try:
        with closing(sqlite3.connect(database.DB_PATH)) as conn:
            has = any(conn.execute("SELECT 1 FROM placements WHERE item_kind = ? AND item_id = ? AND day = ? "
                                   "AND state = 'active'", (*key, today)).fetchone() for key in keys)
            missed = any(conn.execute("SELECT 1 FROM placement_misses WHERE item_kind = ? AND item_id = ? "
                                      "AND day = ?", (*key, today)).fetchone() for key in keys)
    except sqlite3.Error:
        return False, None
    return has, (NO_SLOT_NOTE if missed and not has else None)


# ── The setting: "schedule X" and "unschedule X" ──

def _item(conn, kind, item_id):
    found = _rows(conn, f"SELECT * FROM {_table(kind)} WHERE id = ? AND archived_at IS NULL", (item_id,))
    if not found:
        _refuse("That isn't on your list any more.", "unknown")
    return found[0]


def settings(kind, item_id):
    """The stored placement fields of an item, or None."""
    with closing(_connect()) as conn:
        found = _rows(conn, f"SELECT * FROM {_table(kind)} WHERE id = ?", (item_id,))
    if not found:
        return None
    row = found[0]
    return {"placed": bool(row.get("placed")), "duration_min": row.get("duration_min"),
            "window_start": row.get("window_start"), "window_end": row.get("window_end"),
            "title": _title(kind, row)}


def set_item(kind, item_id, duration_min, window=None, now=None):
    """Place an item: placed=1 with its duration, and its window when one is
    given (None keeps the stored one). One writer transaction with its
    undoable change row. The run that puts the blocks on the calendar comes
    after, and never undoes this."""
    import database
    if type(duration_min) is not int or not MIN_DURATION <= duration_min <= MAX_DURATION:
        _refuse("A block is from five minutes to eight hours.", "duration")
    with closing(_connect()) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = _item(conn, kind, item_id)
            title = _title(kind, row)
            start, end = window if window else (row.get("window_start"), row.get("window_end"))
            change = task_changes.Change(conn, "place_set", f"scheduling {title}")
            change.track(_table(kind), {"id": item_id})
            conn.execute(f"UPDATE {_table(kind)} SET placed = 1, duration_min = ?, window_start = ?, "
                         f"window_end = ? WHERE id = ?", (duration_min, start, end, item_id))
            change_id = change.commit(now or database.task_clock())
    request("schedule")
    return {"title": title, "change_id": change_id}


def clear_item(kind, item_id, now=None):
    """Unschedule: placed=0, the duration and window kept for next time. The
    run after it removes the future blocks."""
    import database
    with closing(_connect()) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = _item(conn, kind, item_id)
            title = _title(kind, row)
            if not row.get("placed"):
                _refuse(f"{title} isn't on your calendar.", "not_placed")
            change = task_changes.Change(conn, "place_clear", f"unscheduling {title}")
            change.track(_table(kind), {"id": item_id})
            conn.execute(f"UPDATE {_table(kind)} SET placed = 0 WHERE id = ?", (item_id,))
            change_id = change.commit(now or database.task_clock())
    request("unschedule")
    return {"title": title, "change_id": change_id}
