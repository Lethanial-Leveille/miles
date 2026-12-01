"""Daily steps from Oura: the `metric` track kind (Amendment 1 of
docs/work/pause-schedules-coach-contract.md, migration 054).

A metric track has source `oura_steps` and a `target` in tracks.state. Its one
task is titled "Steps: <latest> of <target>" ("Steps: no reading yet" without
one) from the last stored reading, never from the network, so building a title
inside a writer transaction never waits on Oura. refresh() is what reads Oura:
the Tasks list, the voice list and the timer call it, at most once per 15
minutes per track and day (a failed attempt counts, so a dead ring is not asked
every list build), and a failure keeps the last stored value.

A reading at or above the target completes the task for that day itself: a
system write (task_completions plus one track_log row holding the reading), not
in his undo log. Reaching it again writes nothing. He cannot complete or reopen
it by hand (409 `metric`).

The evening nudge: from 19:00 task time, once a day (metric_notices), one
suggestion when the reading is under 75% of the target and recent, or one line
that the ring has not synced. Skipped after a completed cardio item (or a
workout planned as a run or a game), on a paused day, and when the sync time
is unknown.

This module imports tracks late, because tracks imports it.
"""

import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta

import database
import pauses

SOURCE = "oura_steps"
MIN_TARGET, MAX_TARGET = 1000, 50000
CACHE_S = 15 * 60
NUDGE_HOUR = 19
NUDGE_FRACTION = 0.75
STALE_HOURS = 3
MANUAL_REFUSAL = "This one checks itself from your Oura ring."
NO_READING = "Steps: no reading yet"

_RUNLIKE = re.compile(r"\b(?:run|jog|game)\b", re.I)


def fetch(day):
    """One Oura read: {"steps", "as_of"} or None. A test replaces this."""
    import oura_tools
    return oura_tools.steps_reading(day)


def _now():
    return database.task_clock()


def _conn():
    conn = sqlite3.connect(database.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def words(n):
    return f"{n:,}"


def clock_words(value):
    return value.strftime("%-I:%M %p")


def target_of(track):
    target = (track.get("state") or {}).get("target")
    return target if isinstance(target, int) and not isinstance(target, bool) else None


def stored(conn, track_id, day):
    """The last stored reading for the day as {"steps", "as_of" (datetime or
    None), "fetched_at", "attempted_at"}, or None when none has a value."""
    row = conn.execute("SELECT * FROM metric_readings WHERE track_id = ? AND day = ?",
                       (track_id, day)).fetchone()
    if row is None or row["value"] is None:
        return None
    return {"steps": row["value"], "as_of": datetime.fromisoformat(row["as_of"]) if row["as_of"] else None,
            "fetched_at": row["fetched_at"], "attempted_at": row["attempted_at"]}


def title(conn, track, day):
    reading = stored(conn, track["id"], day)
    if reading is None:
        return NO_READING
    target = target_of(track)
    if target is None:
        return f"Steps: {words(reading['steps'])}"
    return f"Steps: {words(reading['steps'])} of {words(target)}"


def metric_tracks(conn):
    found = []
    cursor = conn.execute("SELECT * FROM tracks WHERE kind = 'metric' AND archived_at IS NULL ORDER BY id")
    names = [d[0] for d in cursor.description]
    for row in cursor.fetchall():
        track = dict(zip(names, row))
        track["state"] = json.loads(track["state"]) if track.get("state") else {}
        found.append(track)
    return found


# ── Reading Oura, with the cache ──

def _attempt(track_id, day, reading, now):
    stamp = now.isoformat()
    with closing(_conn()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT OR IGNORE INTO metric_readings (track_id, day, attempted_at) VALUES (?, ?, ?)",
                     (track_id, day, stamp))
        if reading is None:
            conn.execute("UPDATE metric_readings SET attempted_at = ? WHERE track_id = ? AND day = ?",
                         (stamp, track_id, day))
        else:
            as_of = reading["as_of"].isoformat() if reading.get("as_of") else None
            conn.execute("UPDATE metric_readings SET value = ?, as_of = ?, fetched_at = ?, attempted_at = ? "
                         "WHERE track_id = ? AND day = ?", (reading["steps"], as_of, stamp, stamp, track_id, day))


def _fresh(conn, track_id, day, now):
    row = conn.execute("SELECT attempted_at FROM metric_readings WHERE track_id = ? AND day = ?",
                       (track_id, day)).fetchone()
    if row is None:
        return False
    return now - datetime.fromisoformat(row["attempted_at"]) < timedelta(seconds=CACHE_S)


def refresh(day=None, *, force=False):
    """Read Oura for each active metric track that is not paused today (when
    its last attempt is older than 15 minutes), then complete the ones at their
    target. Never raises: a failure keeps what was stored."""
    now = _now()
    day = day or database.task_day(now)
    try:
        with closing(_conn()) as conn:
            found = metric_tracks(conn)
            todo = [t for t in found if not pauses.is_paused("track", t["id"], day, conn)]
            due = [t for t in todo if force or not _fresh(conn, t["id"], day, now)]
    except sqlite3.Error as exc:
        print(f"Steps not refreshed: {type(exc).__name__}", flush=True)
        return
    for track in due:
        try:
            reading = fetch(day)
        except Exception as exc:
            print(f"Oura steps unavailable: {type(exc).__name__}", flush=True)
            reading = None
        try:
            _attempt(track["id"], day, reading, now)
        except sqlite3.Error as exc:
            print(f"Steps reading not stored: {type(exc).__name__}", flush=True)
    for track in todo:
        try:
            complete_if_met(track["id"], day)
        except sqlite3.Error as exc:
            print(f"Steps not completed: {type(exc).__name__}", flush=True)


# ── Completing itself ──

def complete_if_met(track_id, day):
    """Mark the track's task done for `day` when the stored reading has reached
    the target. A system write: no task_changes row. True when it wrote."""
    with closing(_conn()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT * FROM tracks WHERE id = ? AND kind = 'metric' AND archived_at IS NULL",
                           (track_id,)).fetchone()
        if row is None:
            return False
        track = dict(row)
        track["state"] = json.loads(track["state"]) if track["state"] else {}
        target = target_of(track)
        reading = stored(conn, track_id, day)
        if target is None or reading is None or reading["steps"] < target:
            return False
        if pauses.is_paused("track", track_id, day, conn):
            return False
        task = conn.execute("SELECT * FROM tasks WHERE track_id = ? AND track_role = 'main' "
                            "AND archived_at IS NULL ORDER BY id LIMIT 1", (track_id,)).fetchone()
        if task is None:
            return False
        if pauses.is_paused("task", task["id"], day, conn):
            # The task itself paused (its own pause, its track's or its
            # group's), read inside this transaction (review, Nov 30 2026).
            return False
        if conn.execute("SELECT 1 FROM task_completions WHERE task_id = ? AND date = ?",
                        (task["id"], day)).fetchone():
            return False
        if conn.execute("SELECT 1 FROM task_skips WHERE task_id = ? AND date = ?", (task["id"], day)).fetchone():
            return False
        if conn.execute("SELECT 1 FROM track_log WHERE track_id = ? AND role = 'main' AND day = ?",
                        (track_id, day)).fetchone():
            return False
        now = _now()
        database._record_task_completion(conn, task["id"], day, now)
        conn.execute(
            "INSERT INTO track_log (day, track_id, role, label, task_id, item, at) "
            "VALUES (?, ?, 'main', ?, ?, ?, ?)",
            (day, track_id, f"Steps: {words(reading['steps'])} of {words(target)}", task["id"],
             reading["steps"], now.isoformat()))
        return True


# ── Reading it back ──

def spoken_reading(day=None):
    """"You're at 5,200 of 8,000 steps as of 6:40 PM." for "how many steps
    today", or why there is none. Read only."""
    day = day or database.task_day(_now())
    refresh(day)
    with closing(_conn()) as conn:
        found = metric_tracks(conn)
        if not found:
            return "You don't have a steps track."
        track = found[0]
        reading = stored(conn, track["id"], day)
    if reading is None:
        return "I don't have a step reading from your ring yet today."
    target = target_of(track)
    of = f" of {words(target)}" if target else ""
    when = (f" as of {clock_words(reading['as_of'])}" if reading["as_of"]
            else ", though I can't tell when your ring last synced")
    return f"You're at {words(reading['steps'])}{of} steps{when}."


def weekly_line(conn, today):
    """The daily average of the last 7 readings (one a day) for "what's my
    week", or None."""
    parts = []
    for track in metric_tracks(conn):
        values = [r[0] for r in conn.execute(
            "SELECT value FROM metric_readings WHERE track_id = ? AND day <= ? AND value IS NOT NULL "
            "ORDER BY day DESC LIMIT 7", (track["id"], today))]
        if values:
            parts.append(f"Steps: averaging {words(round(sum(values) / len(values)))} a day over your last "
                         f"{len(values)} reading{'s' if len(values) != 1 else ''}")
    return ". ".join(parts) if parts else None


# ── The evening nudge ──

def _after_nudge_hour(now):
    return now.hour >= NUDGE_HOUR or now.hour < database.DAY_STARTS_AT_HOUR


def _did_cardio(conn, day):
    for row in conn.execute(
            "SELECT t.* FROM tasks t JOIN task_completions c ON c.task_id = t.id "
            "WHERE c.date = ? AND t.archived_at IS NULL", (day,)):
        task = dict(row)
        import schedules
        category = schedules.category_of(conn, task)
        if category == "cardio":
            return True
        if category == "workout":
            if _RUNLIKE.search(task["text"] or ""):
                return True
            if conn.execute("SELECT 1 FROM week_plan WHERE item_kind = 'task' AND item_id = ? "
                            "AND alt_group IS NOT NULL", (task["id"],)).fetchone():
                return True
    return False


def nudge_text(now=None):
    """The one nudge due now, or None. Not marked: the caller marks it with
    mark_nudge once it was delivered."""
    now = now or _now()
    if not _after_nudge_hour(now):
        return None
    day = database.task_day(now)
    refresh(day)
    with closing(_conn()) as conn:
        if conn.execute("SELECT 1 FROM metric_notices WHERE day = ? AND kind = 'steps_nudge'", (day,)).fetchone():
            return None
        for track in metric_tracks(conn):
            target = target_of(track)
            reading = stored(conn, track["id"], day)
            if target is None or reading is None or reading["as_of"] is None:
                continue
            if pauses.is_paused("track", track["id"], day, conn) or _did_cardio(conn, day):
                continue
            if reading["steps"] >= NUDGE_FRACTION * target:
                continue
            if now - reading["as_of"] > timedelta(hours=STALE_HOURS):
                return f"Your ring hasn't synced since {clock_words(reading['as_of'])}."
            return (f"You're at {words(reading['steps'])} of {words(target)} steps as of "
                    f"{clock_words(reading['as_of'])}. A 20 minute walk would close most of it.")
    return None


def mark_nudge(now=None):
    now = now or _now()
    with closing(_conn()) as conn, conn:
        conn.execute("INSERT OR IGNORE INTO metric_notices (day, kind, delivered_at) VALUES (?, 'steps_nudge', ?)",
                     (database.task_day(now), now.isoformat()))


def claim_nudge(now=None):
    """Take today's nudge before delivering it: True only for the one caller
    that wrote the row, so the evening push and a reply racing it never both
    say it (review, Nov 30 2026). A delivery that fails gives it back."""
    now = now or _now()
    with closing(_conn()) as conn, conn:
        return conn.execute(
            "INSERT OR IGNORE INTO metric_notices (day, kind, delivered_at) VALUES (?, 'steps_nudge', ?)",
            (database.task_day(now), now.isoformat())).rowcount == 1


def release_nudge(now=None):
    now = now or _now()
    with closing(_conn()) as conn, conn:
        conn.execute("DELETE FROM metric_notices WHERE day = ? AND kind = 'steps_nudge'", (database.task_day(now),))


def daily(now=None, notify=None):
    """The timer's part: refresh, and at 19:00 push the nudge when push is set
    up. The reply path says it too when this has not."""
    try:
        refresh()
        text = nudge_text(now)
        if text is None:
            return
        if notify is None:
            import push
            if not push.configured():
                return
            notify = push.notify
        if not claim_nudge(now):
            return
        try:
            sent = notify("Steps", text, kind="pause", collapse_id=f"steps-{database.task_day(now or _now())}")
        except BaseException:
            release_nudge(now)
            raise
        if not sent:
            release_nudge(now)
    except Exception as exc:
        print(f"Steps nudge failed: {type(exc).__name__}", flush=True)
