"""The change log behind "undo that" (migration 052, task_changes).

Every user visible write leaves one row here, in the same transaction as the
write when the write is a task: the rows it touched, each with its before and
after image. Undo reverses the newest row that is not undone yet, and only
when every row it lists still equals its after image, so an undo can never
overwrite something changed since. A write this module cannot reverse (a list
item, a timer, a memory) is still logged, with undoable 0 and a summary, so
"undo" stops at it instead of reaching past it to an older change.

The one write seam is Change: open it on the writer's connection, track each
row before writing it, and commit it before the transaction ends. Piece B
(tracks and books) adds its tables to TABLE_KEYS and uses the same seam.

The approved rules are in docs/work/tasks-editing-reading-contract.md.

This module imports nothing from database.py at the top, because database.py
imports it: the functions that need their own connection import it late.
"""

import json
import sqlite3
from contextlib import closing, contextmanager
from contextvars import ContextVar
from datetime import timedelta

# Where a change came from, for the origin column. A turn sets voice or chat,
# the REST routes set app. The default only applies to code with no turn, such
# as the nightly review's session engine.
ORIGINS = ("voice", "chat", "app")
ORIGIN: ContextVar = ContextVar("change_origin", default="chat")

UNDO_WINDOW = timedelta(minutes=30)
ROW_DAYS = 7

# The tables a change may list, and the columns that name one row. A table not
# here cannot be logged or reversed, so undo only ever writes these.
TABLE_KEYS = {
    "tasks": ("id",),
    "task_completions": ("task_id", "date"),
    "task_skips": ("task_id", "date"),
    # Piece B (migration 053): tracks, books and what a completion advanced.
    "tracks": ("id",),
    "books": ("id",),
    "book_chapters": ("book_id", "chapter"),
    "bible_order": ("cycle", "position"),
    "track_log": ("id",),
    "book_categories": ("id",),
}


# Record tables that carry facts about something outside the database. Undo
# neither checks nor writes them; the caller of undo reads them.
EXTERNAL_RECORDS = frozenset({"calendar_block"})


@contextmanager
def origin(value):
    """Run the block with this origin for every change it logs."""
    if value not in ORIGINS:
        raise ValueError(f"unknown change origin {value!r}")
    token = ORIGIN.set(value)
    try:
        yield
    finally:
        ORIGIN.reset(token)


# ── What the executor learns about one tool call ──
# A tool that logs its own change (the task tools, a calendar write) marks the
# call, so the executor does not log a second, summary only row for it. A tool
# that only staged a proposal changed nothing yet, so it is not logged either;
# the confirmation that runs it is.

class _Call:
    __slots__ = ("logged", "proposed", "pending", "recorded")

    def __init__(self):
        self.logged = False
        self.proposed = False
        self.pending = None      # the operation record written before dispatch, status pending
        self.recorded = None     # the done row a local write committed with itself (record_in)


_CALL: ContextVar = ContextVar("change_call", default=None)


@contextmanager
def tool_call(write=None):
    """Track one tool call. Yields the record the executor reads afterward.

    write, (name, args) of a mutating tool that does not log its own change,
    writes its operation record before the tool runs, with status 'pending'.
    If that record cannot be saved the tool does not run (ToolNotice, nothing
    changed). Then (F8, N1):
    - a local write (a list item) calls record_in inside its own transaction,
      which swaps the pending record for a done one there, so the write and
      its record commit together or not at all;
    - any other write (a timer, a reminder, a calendar) gets its record marked
      done by log_tool_write once it returns, as a fresh row, so the record
      sits after anything another task committed meanwhile; if the tool
      raises, the record is marked 'failed'.
    Undo and history read only 'done' rows, so a write that never ran, failed,
    or never finished is never reported or stopped at. The record is dropped
    when the tool logged its own change, only proposed one, or raised a
    ToolNotice (nothing was changed)."""
    call = _Call()
    if write is not None:
        call.pending = _begin_tool_write(*write)
    token = _CALL.set(call)
    try:
        yield call
    except BaseException as exc:
        from tools import ToolNotice
        try:
            if isinstance(exc, ToolNotice):
                _discard(call)
            elif call.pending is not None:
                _set_status(call.pending, "failed")
        except Exception as problem:
            print(f"Change record not settled: {type(problem).__name__}", flush=True)
        raise
    finally:
        _CALL.reset(token)


def _begin_tool_write(name, args):
    if name in SELF_LOGGING:
        return None
    from tools import ToolNotice
    try:
        return _insert_summary(name, summary_for(name, args))
    except Exception as exc:
        # No record, no write: an unlogged write would let undo reach past it.
        print(f"Change not logged for {name}: {type(exc).__name__}; not running it", flush=True)
        raise ToolNotice("I couldn't save a record of that change, so I didn't make it. "
                         "Nothing was changed.") from None


def _set_status(change_id, status):
    import database
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("UPDATE task_changes SET status = ? WHERE id = ? AND status = 'pending'", (status, change_id))


def _swap_for_done(conn, pending):
    """On conn, inside its transaction: replace the pending record with a done
    row of the same kind and summary, stamped now and numbered after every row
    committed so far. Returns the new id, or None when the record is gone."""
    import database
    row = conn.execute("SELECT kind, summary, origin FROM task_changes WHERE id = ? AND status = 'pending'",
                       (pending,)).fetchone()
    if row is None:
        return None
    conn.execute("DELETE FROM task_changes WHERE id = ?", (pending,))
    cursor = conn.execute(
        "INSERT INTO task_changes (at, origin, kind, summary, undoable, records, status) "
        "VALUES (?, ?, ?, ?, 0, '[]', 'done')",
        (database.task_clock().isoformat(), row[2], row[0], row[1]))
    return cursor.lastrowid


def record_in(conn):
    """Called by a local write (a list item) on its own connection, before it
    commits: the running tool call's record becomes done in that same
    transaction. Raises if the record cannot be written, so the write rolls
    back with it. Does nothing outside a tool call with a pending record (a
    REST route, a script)."""
    call = _CALL.get()
    if call is None or call.pending is None:
        return None
    new = _swap_for_done(conn, call.pending)
    if new is None:
        raise RuntimeError("the change record for this write is missing")
    call.pending, call.recorded = None, new
    return new


def _discard(call):
    pending, call.pending = call.pending, None
    if pending is None:
        return
    import database
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("DELETE FROM task_changes WHERE id = ? AND status = 'pending'", (pending,))


def _insert_summary(kind, summary):
    """The operation record written before a tool runs, status pending."""
    import database
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        return conn.execute(
            "INSERT INTO task_changes (at, origin, kind, summary, undoable, records, status) "
            "VALUES (?, ?, ?, ?, 0, '[]', 'pending')",
            (database.task_clock().isoformat(), ORIGIN.get(), kind, summary)).lastrowid


def mark_logged():
    """The running tool call's change is already in the log (a step joined one)."""
    _mark_logged()


def _mark_logged():
    call = _CALL.get()
    if call is not None:
        call.logged = True


def note_proposal():
    """A confirm first tool staged a change and wrote nothing."""
    call = _CALL.get()
    if call is not None:
        call.proposed = True


# Tools that log their own change in the write's transaction, or that are an
# undo (which marks a row instead of adding one), or a confirmation (which logs
# each change it runs). The executor never adds a summary row for these.
SELF_LOGGING = frozenset({
    "task_add", "task_complete", "archive_task", "task_skip_today", "task_rename", "task_move",
    "task_repeat_edit", "task_undo", "confirm_pending_action", "undo_last_change",
    # Piece B: every track, book and category tool logs its own change, and
    # recommend only stages a pick in memory, so it changes nothing.
    "track_edit", "book_edit", "category_edit", "recommend", "recommend_accept",
})


def _words(args, name, default):
    value = args.get(name)
    return str(value).strip() if isinstance(value, (str, int)) and str(value).strip() else default


_SUMMARIES = {
    "list_add": lambda a: f"adding {_words(a, 'item', 'an item')} to the {_words(a, 'list_name', 'grocery')} list",
    "list_check": lambda a: f"checking off {_words(a, 'item', 'an item')}",
    "set_timer": lambda a: "setting a timer",
    "set_reminder": lambda a: "setting a reminder",
    "cancel_reminder": lambda a: "cancelling a reminder",
    "remember": lambda a: "saving something to remember",
    "review_pending_memory": lambda a: "reviewing a saved memory",
    "lower_access": lambda a: "lowering access",
}


def summary_for(name, args):
    """How a summary only change is named in "The last change was ..."."""
    make = _SUMMARIES.get(name)
    if make is not None:
        return make(args or {})
    return f"a {name.replace('_', ' ')} change"


def log_tool_write(name, args, call):
    """After a mutating tool call that succeeded: a summary row unless the tool
    logged its own, only staged a proposal, or is one of SELF_LOGGING. Never
    raises: the write already happened, and a log failure must not hide it."""
    if call.recorded is not None:
        return call.recorded    # committed with the write itself (record_in)
    if name in SELF_LOGGING or call.logged or call.proposed:
        if call.pending is not None:
            try:
                _discard(call)
            except Exception as exc:
                print(f"Change record not dropped for {name}: {type(exc).__name__}", flush=True)
        return None
    if call.pending is not None:
        # The write is done: its pending record becomes a done row now.
        import database
        try:
            with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                done = _swap_for_done(conn, call.pending)
            call.pending = None
            return done
        except Exception as exc:
            print(f"Change record not finished for {name}: {type(exc).__name__}", flush=True)
            return None
    try:
        return log_summary(name, summary_for(name, args))
    except Exception as exc:
        print(f"Change not logged for {name}: {type(exc).__name__}", flush=True)
        return None


# ── Reading and writing one row by its key ──

def _check_table(table):
    if table not in TABLE_KEYS:
        raise ValueError(f"{table} is not a logged table")
    return TABLE_KEYS[table]


def snapshot(conn, table, key):
    """The row as a dict of every column, or None when it is not there."""
    columns = _check_table(table)
    where = " AND ".join(f"{column} = ?" for column in columns)
    cursor = conn.execute(f"SELECT * FROM {table} WHERE {where}", [key[c] for c in columns])
    row = cursor.fetchone()
    if row is None:
        return None
    return {description[0]: value for description, value in zip(cursor.description, row)}


def _keys_where(conn, table, column, value):
    columns = _check_table(table)
    rows = conn.execute(f"SELECT {', '.join(columns)} FROM {table} WHERE {column} = ?", (value,))
    return [dict(zip(columns, row)) for row in rows]


class Change:
    """One change, built inside the writer's own transaction.

    track() each row before it is written (an insert is tracked by its key
    after the insert, with inserted()). commit() reads every after image and
    writes the task_changes row on the same connection, so the change and its
    log commit or roll back together. A change that touched nothing writes no
    row and has no id."""

    def __init__(self, conn, kind, summary, *, undoable=True):
        self.conn, self.kind, self.summary, self.undoable = conn, kind, summary, undoable
        self._rows = []
        self._seen = set()
        self._notes = []
        self.id = None

    def _remember(self, table, key, before):
        ident = (table, json.dumps(key, sort_keys=True))
        if ident in self._seen:
            return
        self._seen.add(ident)
        self._rows.append((table, dict(key), before))

    def track(self, table, key):
        self._remember(table, key, snapshot(self.conn, table, key))

    def track_where(self, table, column, value):
        """Every row of `table` whose `column` is `value`, before a write that
        may delete any of them (reopen deletes all of a task's completions)."""
        for key in _keys_where(self.conn, table, column, value):
            self.track(table, key)

    def inserted(self, table, key):
        self._remember(table, key, None)

    def note(self, table, key, details):
        """Facts an undo needs that are not a row of ours, such as the calendar
        block removed with a task (EXTERNAL_RECORDS). Kept only with a change
        that also changed a row; nothing verifies or reverses them here."""
        self._notes.append({"table": table, "key": dict(key), "before": details, "after": None})

    def commit(self, at):
        records = []
        for table, key, before in self._rows:
            after = snapshot(self.conn, table, key)
            if before != after:
                records.append({"table": table, "key": key, "before": before, "after": after})
        if not records:
            return None
        records += self._notes
        self.id = _insert(self.conn, at, self.kind, self.summary, self.undoable, records)
        return self.id


def _insert(conn, at, kind, summary, undoable, records, mark=True):
    cursor = conn.execute(
        "INSERT INTO task_changes (at, origin, kind, summary, undoable, records) VALUES (?, ?, ?, ?, ?, ?)",
        (at.isoformat(), ORIGIN.get(), kind, summary, int(bool(undoable)), json.dumps(records)))
    if mark:
        _mark_logged()
    return cursor.lastrowid


def log_summary(kind, summary, *, undoable=False, now=None):
    """A row for a write that lists no rows: undoable 0 (a list add, a timer),
    or a calendar change that undo hands to the calendar's own undo."""
    import database
    at = now or database.task_clock()
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        return _insert(conn, at, kind, summary, undoable, [])


# ── Undo ──

class UndoRefused(Exception):
    """code is the REST error code; said is the sentence voice speaks."""

    def __init__(self, code, said, status=409):
        super().__init__(said)
        self.code, self.said, self.status = code, said, status


def _row(conn, change_id):
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM task_changes WHERE id = ?", (change_id,)).fetchone()
    return dict(row) if row else None


def newest_open(conn):
    """The newest change not undone, or None."""
    conn.row_factory = sqlite3.Row
    # Only done rows: a pending record (a write that never ran or never
    # finished) or a failed one is not a change.
    row = conn.execute("SELECT * FROM task_changes WHERE undone_at IS NULL AND status = 'done' "
                       "ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def get(change_id):
    import database
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        return _row(conn, change_id)


def _title_of(records):
    for table, column in (("tasks", "text"), ("tracks", "title"), ("books", "title"),
                          ("book_categories", "name")):
        for record in records:
            if record["table"] == table:
                image = record["after"] or record["before"]
                if image and image.get(column):
                    return image[column]
    return "it"


def _reverse(conn, records):
    """Put every row back to its before image. The caller checked the after images."""
    for record in reversed(records):
        if record["table"] in EXTERNAL_RECORDS:
            continue
        table, key, before = record["table"], record["key"], record["before"]
        columns = _check_table(table)
        where = " AND ".join(f"{column} = ?" for column in columns)
        key_values = [key[c] for c in columns]
        if before is None:
            conn.execute(f"DELETE FROM {table} WHERE {where}", key_values)
        elif record["after"] is None:
            names = list(before)
            conn.execute(f"INSERT INTO {table} ({', '.join(names)}) VALUES ({', '.join('?' for _ in names)})",
                         [before[n] for n in names])
        else:
            names = [n for n in before if n not in columns]
            conn.execute(f"UPDATE {table} SET {', '.join(f'{n} = ?' for n in names)} WHERE {where}",
                         [before[n] for n in names] + key_values)


def undo(change_id=None, *, now=None, newest_only=True):
    """Reverse one change and mark it undone, in one writer transaction.

    change_id None means the newest change not undone (voice). With an id (the
    app), the change must be that newest one. Returns the change row as it was,
    with "records" decoded. Raises UndoRefused for every case that writes
    nothing. A calendar change is not reversed here: the caller hands it to the
    calendar undo and then calls mark_undone."""
    import database
    now = now or database.task_clock()
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            newest = newest_open(conn)
            if change_id is None:
                change = newest
                if change is None or _older_than_window(change, now):
                    raise UndoRefused("expired", "Nothing was changed. There's nothing to undo from the "
                                                 "last 30 minutes.", status=410)
            else:
                change = _row(conn, change_id)
                if change is None or change.get("status", "done") != "done":
                    raise UndoRefused("not_found", "No change with that id.", status=404)
                if change["undone_at"] is not None:
                    raise UndoRefused("already_undone", "Nothing was changed. That was already undone.")
                if _older_than_window(change, now):
                    raise UndoRefused("expired", "Nothing was changed. That change is more than 30 "
                                                 "minutes old.", status=410)
                if newest_only and newest is not None and newest["id"] != change["id"]:
                    raise UndoRefused("not_newest", "Nothing was changed. Only the newest change can be "
                                                    "undone.")
            change["records"] = json.loads(change["records"])
            if not change["undoable"]:
                raise UndoRefused("not_undoable", f"Nothing was changed. The last change was "
                                                  f"{change['summary']}, and I can't undo that.")
            if change["kind"] == "calendar":
                return change
            for record in change["records"]:
                if record["table"] in EXTERNAL_RECORDS:
                    continue
                if snapshot(conn, record["table"], record["key"]) != record["after"]:
                    raise UndoRefused("changed_since", f"Nothing was changed. That can't be undone because "
                                                       f"{_title_of(change['records'])} changed since.")
            try:
                _reverse(conn, change["records"])
            except sqlite3.IntegrityError:
                # Reversing would break a unique index: something with the same
                # key was made since. Nothing is written.
                raise UndoRefused("changed_since", f"Nothing was changed. That can't be undone because "
                                                   f"{_title_of(change['records'])} changed since.") from None
            conn.execute("UPDATE task_changes SET undone_at = ? WHERE id = ?", (now.isoformat(), change["id"]))
    return change


def mark_undone(change_id, now=None):
    import database
    now = now or database.task_clock()
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        return conn.execute("UPDATE task_changes SET undone_at = ? WHERE id = ? AND undone_at IS NULL",
                            (now.isoformat(), change_id)).rowcount > 0


def _older_than_window(change, now):
    from datetime import datetime
    return datetime.fromisoformat(change["at"]) < now - UNDO_WINDOW


def expire(now=None):
    """Delete change rows older than seven days. Returns how many went."""
    import database
    now = now or database.task_clock()
    cutoff = (now - timedelta(days=ROW_DAYS)).isoformat()
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        return conn.execute("DELETE FROM task_changes WHERE at < ?", (cutoff,)).rowcount
