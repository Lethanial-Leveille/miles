"""Pause and resume (migration 054, piece A1 of
docs/work/pause-schedules-coach-contract.md).

An item is paused on day d when a pause covers it: start_day <= d, and either
no resume day or d < resume_day. That is computed from the dates alone, so an
item is back on its resume day whether or not any job ran. A pause ended early
keeps its row with the resume day set to the day it ended, so the days it did
cover still read as paused (a weekly quota counts them).

A pause targets one task, one track (its tasks follow) or a group of
categories (`workouts` is workout and cardio). Item and group pauses are
independent: ending one never ends the other.

Every write here is one writer transaction with its task_changes row
(task_changes.Change), so "undo that" reverses it. What was already said about
a pause (the heads up, the check in) lives in pause_notices, never on the
pause row, so recording it cannot make an undo see a changed row.

Blocks on the calendar belong to piece B. AFTER_CHANGE is the seam: B appends
a callable here and it is told which item's pause changed. It never runs
inside the database transaction and its outcome never undoes a pause.
"""

import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta

import schedules
import task_changes

GROUPS = {"workouts": ("workout", "cardio")}
MAX_DAYS_AHEAD = 365
CHECK_IN_LEAD_DAYS = 3

# Piece B registers callables here: fn(kind, target_id_or_group, started) where
# started is True when a pause began (remove future blocks) and False when it
# ended (place them again).
AFTER_CHANGE = []


class PauseRefused(Exception):
    """A pause write that changed nothing. said is the whole sentence."""

    def __init__(self, said, code="refused"):
        super().__init__(said)
        self.said, self.code = said, code


def _refuse(text, code="refused"):
    raise PauseRefused(f"Nothing was changed. {text}", code)


# ── Reading ──

def _rows(conn, sql, args=()):
    cursor = conn.execute(sql, args)
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def all_rows(conn):
    return _rows(conn, "SELECT * FROM pauses ORDER BY id")


def open_rows(conn):
    return _rows(conn, "SELECT * FROM pauses WHERE resumed_at IS NULL ORDER BY id")


def _end_day(row):
    """The first day the pause no longer covers, or None when it has no end."""
    if row["resume_day"]:
        return row["resume_day"]
    if row["resumed_at"]:
        import database
        from datetime import datetime
        return database.task_day(datetime.fromisoformat(row["resumed_at"]))
    return None


def covers(row, day):
    end = _end_day(row)
    return row["start_day"] <= day and (end is None or day < end)


def group_members(name):
    return GROUPS.get(name, (name,))


def paused_on(conn, task, day, rows=None):
    """The pause row covering this task dict on `day`, or None. A task pause,
    its track's pause and a group pause of its category all count."""
    rows = all_rows(conn) if rows is None else rows
    track_id = task["track_id"] if "track_id" in task.keys() else None
    category = None
    for row in rows:
        if not covers(row, day):
            continue
        if row["target_kind"] == "task" and row["target_id"] == task["id"]:
            return row
        if row["target_kind"] == "track" and track_id is not None and row["target_id"] == track_id:
            return row
        if row["target_kind"] == "group":
            if category is None:
                category = schedules.category_of(conn, task) or ""
            if category in group_members(row["group_name"]):
                return row
    return None


def _task_dict(conn, task_id):
    rows = _rows(conn, "SELECT * FROM tasks WHERE id = ?", (task_id,))
    return rows[0] if rows else None


def is_paused(kind, target_id, day, conn=None):
    """The one check: is this task or track paused on `day`. For a task it
    counts the task's own pause, its track's and its group's."""
    if conn is None:
        import database
        with closing(sqlite3.connect(database.DB_PATH)) as own:
            return is_paused(kind, target_id, day, own)
    if kind == "group":
        return is_group_paused(target_id, day, conn)
    if kind == "task":
        task = _task_dict(conn, target_id)
        return task is not None and paused_on(conn, task, day) is not None
    track = _rows(conn, "SELECT * FROM tracks WHERE id = ?", (target_id,))
    if not track:
        return False
    probe = {"id": -1, "track_id": target_id, "category": track[0]["category"]}
    return paused_on(conn, probe, day) is not None


def is_group_paused(group, day, conn=None):
    if conn is None:
        import database
        with closing(sqlite3.connect(database.DB_PATH)) as own:
            return is_group_paused(group, day, own)
    return any(row["target_kind"] == "group" and row["group_name"] == group and covers(row, day)
               for row in all_rows(conn))


def title_of(conn, row):
    if row["target_kind"] == "group":
        return f"your {row['group_name']}"
    if row["target_kind"] == "track":
        found = _rows(conn, "SELECT name FROM tracks WHERE id = ?", (row["target_id"],))
    else:
        found = _rows(conn, "SELECT text FROM tasks WHERE id = ?", (row["target_id"],))
    return next(iter(found[0].values())) if found else "that item"


def name_day(day, today):
    """A day as said: Friday for this week, Friday, December 4 beyond."""
    target = date.fromisoformat(day)
    first = date.fromisoformat(today)
    name = target.strftime("%A")
    if 0 <= (target - first).days < 7:
        return name
    return f"{name}, {target.strftime('%B')} {target.day}"


def full_day(day):
    target = date.fromisoformat(day)
    return f"{target.strftime('%A')}, {target.strftime('%B')} {target.day}"


def listing(conn, today):
    """The open pauses still to come or running, as dicts with the item's
    title and the day it comes back (None when it has no resume day)."""
    found = []
    for row in open_rows(conn):
        end = _end_day(row)
        if end is not None and end <= today:
            continue                      # over by its dates; the job will close it
        found.append(dict(row, title=title_of(conn, row), back_on=end))
    return found


def said_list(conn, today):
    """"What's paused": each item and the day it comes back."""
    items = listing(conn, today)
    if not items:
        return "Nothing is paused."
    parts = []
    for item in items:
        if item["back_on"]:
            parts.append(f"{item['title']}, back {name_day(item['back_on'], today)}")
        else:
            parts.append(f"{item['title']}, until you resume it")
    return "Paused: " + "; ".join(parts) + "."


# ── Writing ──

def _connect():
    import database
    conn = sqlite3.connect(database.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _now():
    import database
    return database.task_clock()


def _today():
    import database
    return database.task_day(_now())


def _settle(conn, today, now=None):
    """Close, for the record, every open pause whose resume day has come.
    Inside a writer transaction, so a new pause is never blocked by an old
    one that is over by its dates."""
    stamp = (now or _now()).isoformat()
    return conn.execute(
        "UPDATE pauses SET resumed_at = ?, resumed_by = 'auto' "
        "WHERE resumed_at IS NULL AND resume_day IS NOT NULL AND resume_day <= ?",
        (stamp, today)).rowcount


def auto_resume(now=None):
    """The job: at or after 04:00 on the resume day (the task day rolls at
    04:00) set resumed_at and resumed_by='auto'. It only records what the
    dates already did, and catches up on a late run. Returns how many closed.
    Not in the undo log: an automatic resume can't be undone, pausing again
    is the way back."""
    now = now or _now()
    import database
    today = database.task_day(now)
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        return _settle(conn, today, now)


def _check_days(today, start_day, resume_day):
    if resume_day is None:
        return
    if resume_day <= start_day:
        _refuse("That day is not after today.")
    if date.fromisoformat(resume_day) > date.fromisoformat(today) + timedelta(days=MAX_DAYS_AHEAD):
        _refuse("That is more than a year away.")


def _target_row(conn, kind, target_id, group_name):
    """(title, a sentence's subject) for a live target, else a refusal."""
    if kind == "group":
        if group_name not in GROUPS:
            _refuse(f"I don't have a group called {group_name}.")
        return f"your {group_name}"
    if kind == "track":
        found = _rows(conn, "SELECT name, archived_at FROM tracks WHERE id = ?", (target_id,))
        if not found or found[0]["archived_at"] is not None:
            _refuse("That track is no longer active.")
        return found[0]["name"]
    found = _rows(conn, "SELECT text, recurrence, archived_at FROM tasks WHERE id = ?", (target_id,))
    if not found or found[0]["archived_at"] is not None:
        _refuse("That task is no longer active.")
    if found[0]["recurrence"] is None:
        _refuse(f"{found[0]['text']} doesn't repeat, so there is nothing to pause.")
    return found[0]["text"]


def _same_target(kind, target_id, group_name):
    return ("target_kind = ? AND COALESCE(target_id, -1) = ? AND COALESCE(group_name, '') = ?",
            (kind, target_id if target_id is not None else -1, group_name or ""))


def find_open(conn, kind, target_id=None, group_name=None, today=None):
    """The open pause on exactly this target that has not run out by its dates."""
    where, args = _same_target(kind, target_id, group_name)
    rows = _rows(conn, f"SELECT * FROM pauses WHERE resumed_at IS NULL AND {where}", args)
    for row in rows:
        end = _end_day(row)
        if today is None or end is None or end > today:
            return row
    return None


def start(kind, target_id=None, group_name=None, *, resume_day=None, check_in_day=None,
          check_in_question=None, reason_private=None, start_day=None, now=None):
    """Pause a target from `start_day` (today) until `resume_day` (the day it
    is back; None for no end). Returns {"id", "title", "start_day",
    "resume_day", "change_id"}. Raises PauseRefused with nothing written."""
    now = now or _now()
    import database
    today = database.task_day(now)
    start_day = start_day or today
    if start_day < today:
        _refuse("That day has passed.")
    _check_days(today, start_day, resume_day)
    with closing(_connect()) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            _settle(conn, today, now)
            title = _target_row(conn, kind, target_id, group_name)
            existing = find_open(conn, kind, target_id, group_name, today)
            if existing is not None:
                end = _end_day(existing)
                until = f"until {name_day(end, today)}" if end else "until you resume it"
                _refuse(f"{title} is already paused {until}. Say 'pause {title} until …' to change it.",
                        "already_paused")
            change = task_changes.Change(conn, "pause", f"pausing {title}")
            cursor = conn.execute(
                "INSERT INTO pauses (target_kind, target_id, group_name, start_day, resume_day, "
                "check_in_day, check_in_question, reason_private, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (kind, target_id, group_name, start_day, resume_day, check_in_day, check_in_question,
                 reason_private, now.isoformat()))
            change.inserted("pauses", {"id": cursor.lastrowid})
            change_id = change.commit(database.task_clock())
    _after(kind, target_id if kind != "group" else group_name, True)
    return {"id": cursor.lastrowid, "title": title, "start_day": start_day, "resume_day": resume_day,
            "change_id": change_id}


def change_end(kind, target_id=None, group_name=None, *, resume_day, check_in_day=None, now=None):
    """"Pause X until …" on an item that is already paused: edit the open
    pause. The new check in day replaces the old one (None keeps none)."""
    now = now or _now()
    import database
    today = database.task_day(now)
    _check_days(today, today, resume_day)
    with closing(_connect()) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            _settle(conn, today, now)
            title = _target_row(conn, kind, target_id, group_name)
            row = find_open(conn, kind, target_id, group_name, today)
            if row is None:
                _refuse(f"{title} isn't paused.", "not_paused")
            change = task_changes.Change(conn, "pause_edit", f"changing the pause on {title}")
            change.track("pauses", {"id": row["id"]})
            conn.execute("UPDATE pauses SET resume_day = ?, check_in_day = ? WHERE id = ?",
                         (resume_day, check_in_day, row["id"]))
            change_id = change.commit(database.task_clock())
    return {"id": row["id"], "title": title, "resume_day": resume_day, "change_id": change_id}


def resume(pause_id, *, by="him", now=None):
    """End a pause today. The row stays, its resume day set to today, so the
    days it covered still read as paused. Returns {"id", "title", "kind",
    "target_id", "group", "change_id"}. PauseRefused (code not_paused) when it
    isn't open."""
    now = now or _now()
    import database
    today = database.task_day(now)
    with closing(_connect()) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            _settle(conn, today, now)
            found = _rows(conn, "SELECT * FROM pauses WHERE id = ?", (pause_id,))
            if not found:
                raise PauseRefused("Nothing was changed. No pause with that id.", "unknown")
            row = found[0]
            title = title_of(conn, row)
            if row["resumed_at"] is not None:
                _refuse(f"{title} isn't paused.", "not_paused")
            change = task_changes.Change(conn, "pause_resume", f"resuming {title}")
            change.track("pauses", {"id": pause_id})
            end = row["resume_day"]
            new_end = today if end is None or end > today else end
            conn.execute("UPDATE pauses SET resumed_at = ?, resumed_by = ?, resume_day = ? WHERE id = ?",
                         (now.isoformat(), by, new_end, pause_id))
            change_id = change.commit(database.task_clock())
    _after(row["target_kind"], row["target_id"] if row["target_kind"] != "group" else row["group_name"], False)
    return {"id": pause_id, "title": title, "kind": row["target_kind"], "target_id": row["target_id"],
            "group": row["group_name"], "change_id": change_id}


def resume_target(kind, target_id=None, group_name=None, *, by="him", now=None):
    now = now or _now()
    import database
    today = database.task_day(now)
    with closing(_connect()) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            _settle(conn, today, now)
            title = _target_row(conn, kind, target_id, group_name)
            row = find_open(conn, kind, target_id, group_name, today)
    if row is None:
        _refuse(f"{title} isn't paused.", "not_paused")
    return resume(row["id"], by=by, now=now)


def end_for_archived(conn, change, kind, target_id):
    """Archiving a paused item ends its pause (resumed_by 'him'), in the
    archive's own transaction and change, so undoing the archive puts the
    pause back too. Returns the number ended."""
    import database
    where, args = _same_target(kind, target_id, None)
    ended = 0
    today = database.task_day(database.task_clock())
    for row in _rows(conn, f"SELECT * FROM pauses WHERE resumed_at IS NULL AND {where}", args):
        change.track("pauses", {"id": row["id"]})
        end = row["resume_day"]
        conn.execute("UPDATE pauses SET resumed_at = ?, resumed_by = 'him', resume_day = ? WHERE id = ?",
                     (database.task_clock().isoformat(), today if end is None or end > today else end,
                      row["id"]))
        ended += 1
    return ended


# Piece C registers a callable here: fn(pause_id) -> a dict like
# {"approval_id": N} when that pause resumes through an approval (Skill A),
# else None. A pause with such a route is never resumed directly.
RESUME_ROUTES = []


def resume_route(pause_id):
    for hook in list(RESUME_ROUTES):
        routed = hook(pause_id)
        if routed is not None:
            return routed
    return None


def _after(kind, target, started):
    for hook in list(AFTER_CHANGE):
        try:
            hook(kind, target, started)
        except Exception as exc:
            print(f"Pause hook failed: {type(exc).__name__}", flush=True)


# ── Resolving a spoken name ──

def resolve(conn, target, day):
    """(kind, id, group, title, None) for the single item or group the words
    name, else (None, None, None, None, question or refusal text). A track
    and a task with the same name ask which one."""
    import task_matching
    import tracks
    words = " ".join((target or "").split())
    if re.fullmatch(r"(?:(?:all )?(?:of )?(?:my|the) |all )?workouts?", words, re.I):
        return "group", None, "workouts", "your workouts", None
    import database
    rows = [row for row in database.task_candidates(day) if row["recurrence"] is not None and not row.get("track_id")]
    task_found = task_matching.choose(words, rows) if words else task_matching.Match("none")
    track_found = tracks.match_track(conn, words, day) if words else task_matching.Match("none")
    if task_found.kind in ("ask", "many") or track_found.kind in ("ask", "many"):
        bad = task_found if task_found.kind in ("ask", "many") else track_found
        return None, None, None, None, bad.text
    if task_found.kind == "one" and track_found.kind == "one":
        return (None, None, None, None,
                f"Do you mean the task {task_found.row['text']} or the track {track_found.row['track']['name']}?")
    if task_found.kind == "one":
        row = task_found.row
        return "task", row["id"], None, row["text"], None
    if track_found.kind == "one":
        track = track_found.row["track"]
        return "track", track["id"], None, track["name"], None
    return None, None, None, None, f"No task matches '{words}'."


# ── Said once: the heads up and the check in ──

def _notice_done(conn, pause_id, kind):
    return conn.execute("SELECT 1 FROM pause_notices WHERE pause_id = ? AND kind = ?",
                        (pause_id, kind)).fetchone() is not None


def mark_notice(pause_ids, kind, now=None):
    now = now or _now()
    import database
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        for pause_id in pause_ids:
            conn.execute("INSERT OR IGNORE INTO pause_notices (pause_id, kind, delivered_at) VALUES (?, ?, ?)",
                         (pause_id, kind, now.isoformat()))


def claim_notice(pause_ids, kind, now=None):
    """Take the right to deliver these notices, before delivering them: the
    ids this call wrote the row for. Another reply or the push that races it
    finds the row and says nothing, so a notice is never delivered twice
    (review, Nov 30 2026). A delivery that fails gives it back (release_notice)."""
    now = now or _now()
    import database
    won = []
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        for pause_id in pause_ids:
            if conn.execute("INSERT OR IGNORE INTO pause_notices (pause_id, kind, delivered_at) VALUES (?, ?, ?)",
                            (pause_id, kind, now.isoformat())).rowcount == 1:
                won.append(pause_id)
    return won


def release_notice(pause_ids, kind):
    """A claimed notice that was not delivered (cut off, a push nobody took):
    said again next time."""
    import database
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        for pause_id in pause_ids:
            conn.execute("DELETE FROM pause_notices WHERE pause_id = ? AND kind = ?", (pause_id, kind))


def _list_words(titles):
    if len(titles) == 1:
        return titles[0]
    return ", ".join(titles[:-1]) + " and " + titles[-1]


def back_today(conn, today, kind):
    """The pauses whose resume day is today and whose heads up of this kind
    has not been delivered: [(pause id, title)]."""
    found = []
    for row in all_rows(conn):
        if row["resume_day"] == today and row["start_day"] < today and not _notice_done(conn, row["id"], kind):
            if row["resumed_by"] == "him":
                continue                  # he ended it himself, he knows
            found.append((row["id"], title_of(conn, row)))
    return found


def headsup_reply(conn, today):
    """("Back on your list today: X.", pause ids) or None."""
    found = back_today(conn, today, "headsup_reply")
    if not found:
        return None
    return f"Back on your list today: {_list_words([title for _id, title in found])}.", [i for i, _t in found]


def next_check_in(conn, today):
    """(question, pause id) for the first pause due a check in: still paused
    today, its check in day come, and not yet asked."""
    for row in open_rows(conn):
        day = row["check_in_day"]
        if day and day <= today and covers(row, today) and not _notice_done(conn, row["id"], "check_in"):
            title = title_of(conn, row)
            return (row["check_in_question"] or f"Is {title} ready to come back?"), row["id"]
    return None


def check_in_pause(conn, reply, today):
    """The open pause whose check in question the last reply ended with, and
    that question was delivered, else None. This is how a bare "yes" or "not
    yet" is known to answer it."""
    text = " ".join((reply or "").split())
    for row in open_rows(conn):
        if not _notice_done(conn, row["id"], "check_in") or not covers(row, today):
            continue
        title = title_of(conn, row)
        question = row["check_in_question"] or f"Is {title} ready to come back?"
        if text.endswith(" ".join(question.split())):
            return row
    return None


def set_next_end(pause_id, resume_day, now=None):
    """The answer to "Until when?" after "not yet": the new resume day, and a
    new check in three days before it (none when that is not after today)."""
    now = now or _now()
    import database
    today = database.task_day(now)
    _check_days(today, today, resume_day)
    check_in = (date.fromisoformat(resume_day) - timedelta(days=CHECK_IN_LEAD_DAYS)).isoformat()
    if check_in <= today:
        check_in = None
    with closing(_connect()) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            found = _rows(conn, "SELECT * FROM pauses WHERE id = ?", (pause_id,))
            if not found or found[0]["resumed_at"] is not None:
                _refuse("That isn't paused any more.", "not_paused")
            title = title_of(conn, found[0])
            change = task_changes.Change(conn, "pause_edit", f"changing the pause on {title}")
            change.track("pauses", {"id": pause_id})
            conn.execute("UPDATE pauses SET resume_day = ?, check_in_day = ? WHERE id = ?",
                         (resume_day, check_in, pause_id))
            conn.execute("DELETE FROM pause_notices WHERE pause_id = ? AND kind = 'check_in'", (pause_id,))
            change_id = change.commit(database.task_clock())
    return {"id": pause_id, "title": title, "resume_day": resume_day, "change_id": change_id}


# ── The 08:00 push and the daily run ──

PUSH_HOUR = 8


def push_headsup(now, notify):
    """At or after 08:00 task time, once per pause: a push that the item is
    back today. Written to pause_notices only when Apple took it for at least
    one phone, so a failed push tries again on the next run."""
    import database
    if now.hour < PUSH_HOUR:
        return 0
    today = database.task_day(now)
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        found = back_today(conn, today, "headsup_push")
    if not found:
        return 0
    won = set(claim_notice([i for i, _t in found], "headsup_push", now))
    found = [(i, title) for i, title in found if i in won]
    if not found:
        return 0
    body = f"Back on your list today: {_list_words([title for _i, title in found])}."
    try:
        sent = notify("Back on your list", body, kind="pause", collapse_id=f"pause-{today}")
    except BaseException:
        release_notice([i for i, _t in found], "headsup_push")
        raise
    if sent:
        return len(found)
    release_notice([i for i, _t in found], "headsup_push")
    return 0


def daily(now=None, notify=None):
    """What the sessions tick runs: close pauses whose day has come, then the
    push. A failure is logged and never stops the work around it."""
    now = now or _now()
    try:
        auto_resume(now)
    except Exception as exc:
        print(f"Pause auto resume failed: {type(exc).__name__}", flush=True)
    try:
        if notify is None:
            import push
            if not push.configured():
                return
            notify = push.notify
        push_headsup(now, notify)
    except Exception as exc:
        print(f"Pause push failed: {type(exc).__name__}", flush=True)
