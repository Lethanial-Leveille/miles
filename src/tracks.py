"""Tracks: the routines whose task titles are computed (migration 053).

A track is a stored row with a name, a kind, a title, a current item and a
schedule. Nothing about any one track is hardcoded; only the logic of the
built in kinds is (Proverbs numbering, the Bible chapter table, chapters of
the main book). Each track with a task owns one recurring task (track_role
'main'); the Bible track also owns its overview task ('overview'). The title
of a track task is computed whenever a list is built, so a track change shows
in today's title at once, and a day already completed shows the title logged
in track_log for that day.

Every write here runs in one writer transaction with its task_changes row
(task_changes.Change), so each is undoable, and a completion's advance is
part of the completion's own change, so reopen and undo reverse it exactly.

The rules are in docs/work/tasks-editing-reading-contract.md (Tracks, Main
book, Passive book, Editing tracks, Read history, Book categories, Media and
links, Follow the latest episode).
"""

import hashlib
import json
import random
import re
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import date, timedelta

import bible
import database
import media_links
import metrics
import pauses
import schedules
import task_changes
import task_matching
import task_scheduling

KINDS = ("proverbs", "bible", "book", "series", "simple", "passive", "metric")
# Kinds whose logic is built in: their title cannot be swapped for another show.
BUILT_IN = ("proverbs", "bible", "book", "passive", "metric")

SHORT_PAGES = 12
UNKNOWN_MAX_CHAPTER = 200

TOC_QUESTION = ("What page does each chapter start on? Read them off the table of contents, and the "
                "last page. Or say skip.")
RECOMMEND_QUESTION = "Want a recommendation for your next book?"

APP_LINKS = {
    "books": ("ibooks://", "Open Books"),
    "kindle": ("kindle://", "Open Kindle"),
    "libby": ("libby://", "Open Libby"),
}
APP_NAMES = {"books": "Apple Books", "kindle": "Kindle", "libby": "Libby", "physical": "a physical copy"}
LINK_LABELS = {"youtube": "Watch on YouTube", "apple_podcasts": "Open in Apple Podcasts"}

# The shuffle for a new Bible cycle. A test replaces it with a seeded one.
RANDOM = random.Random()


class TrackRefused(Exception):
    """A write that changed nothing. said is the whole sentence spoken."""

    def __init__(self, said, code="refused"):
        super().__init__(said)
        self.said, self.code = said, code


def _refuse(text, code="refused"):
    raise TrackRefused(f"Nothing was changed. {text}", code)


# ── Connections ──

@contextmanager
def _reader():
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        yield conn


@contextmanager
def _writer():
    """One writer transaction: BEGIN IMMEDIATE, commit on success."""
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            yield conn


def _now():
    return database.task_clock()


def _today():
    return database.task_day(_now())


# ── Reading rows ──

def _track_dict(row):
    if row is None:
        return None
    track = dict(row)
    track["state"] = json.loads(track["state"]) if track.get("state") else {}
    return track


def get_track(conn, track_id):
    return _track_dict(conn.execute("SELECT * FROM tracks WHERE id = ?", (track_id,)).fetchone())


def active_tracks(conn):
    return [_track_dict(row) for row in conn.execute(
        "SELECT * FROM tracks WHERE archived_at IS NULL ORDER BY id")]


def _book(conn, book_id):
    row = conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()
    return dict(row) if row else None


def reading_book(conn, role="main"):
    row = conn.execute("SELECT * FROM books WHERE role = ? AND status = 'reading' ORDER BY id LIMIT 1",
                       (role,)).fetchone()
    return dict(row) if row else None


def queue(conn):
    return [dict(row) for row in conn.execute(
        "SELECT * FROM books WHERE role = 'main' AND status = 'queued' "
        "ORDER BY position IS NULL, position, id")]


def _chapters(conn, book_id):
    return {row["chapter"]: dict(row) for row in conn.execute(
        "SELECT * FROM book_chapters WHERE book_id = ? ORDER BY chapter", (book_id,))}


def _pages(conn, book_id, chapter):
    row = conn.execute("SELECT pages FROM book_chapters WHERE book_id = ? AND chapter = ?",
                       (book_id, chapter)).fetchone()
    return row["pages"] if row else None


def _log_for(conn, track_id, role, day):
    return [dict(row) for row in conn.execute(
        "SELECT * FROM track_log WHERE track_id = ? AND role = ? AND day = ? ORDER BY id",
        (track_id, role, day))]


def _done_on(conn, task_id, day):
    return conn.execute("SELECT 1 FROM task_completions WHERE task_id = ? AND date = ?",
                        (task_id, day)).fetchone() is not None


def _bible_book(conn, state):
    row = conn.execute("SELECT book FROM bible_order WHERE cycle = ? AND position = ?",
                       (state.get("cycle", 1), state.get("position", 1))).fetchone()
    return row["book"] if row else None


def _cycle_length(conn, cycle):
    return conn.execute("SELECT COUNT(*) FROM bible_order WHERE cycle = ?", (cycle,)).fetchone()[0]


# ── Titles, assignments and links ──

def _series_title(track):
    if track["item"] is None:
        return track["title"]
    if track["season"] is not None:
        return f"{track['title']} season {track['season']} {track['item_label'] or 'episode'} {track['item']}"
    return f"{track['title']} {track['item_label'] or 'episode'} {track['item']}"


def _book_title(conn, book):
    chapter = book["current_chapter"] or 1
    title = f"Read {book['title']} chapter {chapter}"
    count = book["chapter_count"]
    has_next = count is None or chapter + 1 <= count
    current, following = _pages(conn, book["id"], chapter), _pages(conn, book["id"], chapter + 1)
    short = any(pages is not None and pages < SHORT_PAGES for pages in (current, following))
    if has_next and short:
        title += f" (plus chapter {chapter + 1} if you have time)"
    return title


def current_title(conn, track, role="main", day=None):
    """The title of the track's task for its current assignment, or None when
    the track has no task to show (passive, no reading book, no overview)."""
    kind = track["kind"]
    if kind == "proverbs":
        return f"Proverbs {date.fromisoformat(day or _today()).day}"
    if kind == "bible":
        state = track["state"]
        if role == "overview":
            book = state.get("overview_book")
            return f"Watch BibleProject overview: {book}" if book else None
        book = _bible_book(conn, state)
        return f"Read {book} {state.get('chapter', 1)}" if book else None
    if kind == "book":
        book = reading_book(conn)
        return _book_title(conn, book) if book else None
    if kind == "series":
        return _series_title(track)
    if kind == "simple":
        return track["title"]
    if kind == "metric":
        return metrics.title(conn, track, day or _today())
    return None


def _current_assignment(conn, track, role, day, feeds=None):
    kind = track["kind"]
    if kind == "proverbs":
        return f"proverbs:{date.fromisoformat(day).day}"
    if kind == "bible":
        state = track["state"]
        if role == "overview":
            book = state.get("overview_book")
            return f"bible_overview:c{state.get('cycle', 1)}:{book}" if book else None
        return f"bible:c{state.get('cycle', 1)}:{_bible_book(conn, state)}:{state.get('chapter', 1)}"
    if kind == "book":
        book = reading_book(conn)
        return f"book:{book['id']}:ch{book['current_chapter'] or 1}" if book else None
    if kind == "series":
        return _series_assignment(track, track["item"], track["season"],
                                  _content_token(conn, track, _series_title(track), feeds))
    if kind == "simple":
        return f"simple:{track['id']}:{_content_token(conn, track, track['title'], feeds)}"
    if kind == "metric":
        return f"metric:{track['id']}:{day}"
    return None


def _hash_token(text):
    return "h-" + hashlib.sha1(" ".join((text or "").casefold().split()).encode()).hexdigest()[:8]


def _content_token(conn, track, title, feeds=None):
    """What the owner is asked to complete, as a short token ending the
    assignment of a simple or series track: the video id of the followed
    playlist's newest unlogged episode (v-<id>), else a hash of the shown title
    (h-<hash>). A swap to another show changes it, so a tap on the old row is
    assignment_changed."""
    if track["follow"] == "latest" and track["link"]:
        entry, _reason = latest_unlogged(conn, track, feeds)
        if entry:
            return f"v-{entry[0]}"
    return _hash_token(title)


def _series_assignment(track, item, season, token):
    if item is None:
        return f"series:{track['id']}:{token}"
    if season is not None:
        return f"series:{track['id']}:s{season}e{item}:{token}"
    return f"series:{track['id']}:e{item}:{token}"


def _logged_token(entry):
    """The token a logged completion had, read from the row alone: a video id
    when it was logged as one, else the hash of the logged title. The track's
    current settings (a swap, following turned on or off) never change what a
    done day was (F3)."""
    if entry.get("label_kind") == "video":
        return f"v-{entry['label']}"
    return _hash_token(entry["label"])


def _logged_assignment(track, entry):
    """The assignment a logged completion was for, rebuilt from its row."""
    kind = track["kind"]
    if kind == "proverbs":
        return f"proverbs:{date.fromisoformat(entry['day']).day}"
    if kind == "bible":
        if entry["role"] == "overview":
            return f"bible_overview:c{entry['season']}:{entry['label'].split(': ', 1)[-1]}"
        book = re.sub(r"^Read | \d+$", "", entry["label"])
        return f"bible:c{entry['season']}:{book}:{entry['item']}"
    if kind == "book":
        return f"book:{entry['book_id']}:ch{entry['item']}"
    if kind == "metric":
        return f"metric:{track['id']}:{entry['day']}"
    token = _logged_token(entry)
    if kind == "series":
        return _series_assignment(track, entry["item"], entry["season"], token)
    return f"simple:{track['id']}:{token}"


def _task_track(conn, task):
    track_id = task.get("track_id") if isinstance(task, dict) else None
    if not track_id:
        return None
    return get_track(conn, track_id)


def _role(task):
    return task.get("track_role") or "main"


def _logged_title(track, entry):
    if entry.get("label_kind") == "video":
        # A followed slot logs the video id; its title stays the slot's.
        return track["title"]
    return entry["label"]


def title_for(task, day):
    """The title a track task shows on `day`: the logged one when that day is
    done, else the computed current one. None for an ordinary task, or a
    track task with nothing to show."""
    with _reader() as conn:
        track = _task_track(conn, task)
        if track is None:
            return None
        if _done_on(conn, task["id"], day):
            entries = _log_for(conn, track["id"], _role(task), day)
            if entries:
                return _logged_title(track, entries[0])
        return current_title(conn, track, _role(task), day)


def assignment_in(conn, task, day, feeds=None):
    """assignment_for on an open connection. Inside a writer transaction pass
    feeds (from prefetch_feeds, read before it opened): the followed episode is
    then verified from that snapshot and the database only, and the network is
    never read while the writer slot is held (F4)."""
    track = _task_track(conn, task)
    if track is None:
        return None
    if _done_on(conn, task["id"], day):
        entries = _log_for(conn, track["id"], _role(task), day)
        if entries:
            return _logged_assignment(track, entries[0])
    return _current_assignment(conn, track, _role(task), day, feeds)


def assignment_for(task, day):
    """The stable assignment string of a track task on `day`, or None."""
    with _reader() as conn:
        return assignment_in(conn, task, day)


def track_info(task):
    """{"id", "name", "kind"} for a track task, else None."""
    with _reader() as conn:
        track = _task_track(conn, task)
        if track is None:
            return None
        return {"id": track["id"], "name": track["name"], "kind": track["kind"]}


def link_for(task, day):
    """The Task's link: {"url", "kind", "label"} or None.

    A series or simple track task carries its track link; a followed playlist
    links the newest episode not yet logged. The main book task carries the
    reading book's app (never a specific book). Everything else is None."""
    with _reader() as conn:
        track = _task_track(conn, task)
        if track is None:
            return None
        if track["kind"] in ("proverbs", "bible"):
            # Links come from the assignment, never from the title (A4).
            return bible.link_for_assignment(assignment_in(conn, task, day))
        if track["kind"] == "book":
            book = reading_book(conn)
            app = book["app"] if book else None
            if app not in APP_LINKS:
                return None
            url, label = APP_LINKS[app]
            return {"url": url, "kind": "app", "label": label}
        if track["kind"] not in ("series", "simple") or not track["link"]:
            return None
        if track["follow"] == "latest":
            return _latest_link(conn, track, task, day)
        return {"url": track["link"], "kind": track["link_kind"], "label": LINK_LABELS[track["link_kind"]]}


def _logged_videos(conn, track_id):
    return {row["label"] for row in conn.execute("SELECT label FROM track_log WHERE track_id = ?", (track_id,))}


def prefetch_feeds(task_id):
    """{playlist id: entries or None} for a followed playlist's feed (cached for
    an hour), read before a writer transaction opens, so the transaction never
    waits on the network. Empty when the task follows no playlist. A playlist
    that changes after this read is not in the snapshot, so inside the
    transaction it reads as a failed feed and a tap naming an episode is
    assignment_changed, never a fresh fetch."""
    with _reader() as conn:
        row = conn.execute("SELECT track_id FROM tasks WHERE id = ?", (task_id,)).fetchone()
        track = get_track(conn, row[0]) if row and row[0] else None
    if track and track["follow"] == "latest" and track["link"]:
        playlist = media_links.playlist_id(track["link"])
        if playlist:
            return {playlist: media_links.feed_entries(playlist)}
    return {}


def latest_unlogged(conn, track, feeds=None):
    """(entry, reason): the newest feed entry not yet logged for this track, or
    None with "not_out" or "failed". feeds, when given, is the snapshot read
    before a writer transaction; the network is then not read."""
    playlist = media_links.playlist_id(track["link"])
    if not playlist:
        entries = None
    elif feeds is not None:
        entries = feeds.get(playlist)
    else:
        entries = media_links.feed_entries(playlist)
    if entries is None:
        return None, "failed"
    logged = _logged_videos(conn, track["id"])
    for entry in entries:
        if entry[0] not in logged:
            return entry, None
    return None, "not_out"


def _latest_link(conn, track, task, day):
    if _done_on(conn, task["id"], day):
        entries = _log_for(conn, track["id"], "main", day)
        if entries and entries[0].get("label_kind") == "video":
            return {"url": media_links.watch_url(entries[0]["label"]), "kind": "youtube",
                    "label": track["title"][:60]}
    entry, reason = latest_unlogged(conn, track)
    if entry is not None:
        return {"url": media_links.watch_url(entry[0]), "kind": "youtube", "label": entry[1][:60]}
    label = "Couldn't check for a new episode" if reason == "failed" else "Latest episode not out yet"
    return {"url": track["link"], "kind": "youtube", "label": label}


def visible(task, day):
    """Whether a track task belongs on `day`'s list. An ordinary task always
    does; the overview task only while a book's overview is pending or on
    the day it was done; the main book task only while a book is being read;
    an archived track's task never."""
    if not task.get("track_id"):
        return True
    with _reader() as conn:
        track = _task_track(conn, task)
        if track is None or track["archived_at"] is not None:
            return False
        if _done_on(conn, task["id"], day):
            return True
        return current_title(conn, track, _role(task), day) is not None


def shape_rows(rows, day):
    """Task dicts for `day` with track tasks titled and hidden by visible().
    Ordinary rows pass through untouched."""
    shaped = []
    for row in rows:
        if row.get("track_id"):
            if not visible(row, day):
                continue
            title = title_for(row, day)
            if title:
                row = dict(row, text=title)
        shaped.append(row)
    return shaped


def refresh_titles(day=None):
    """Write each track task's title for today into tasks.text, so old code
    on this schema shows a recent title. Not a user change, so not logged;
    it only ever writes the title new code would show anyway."""
    day = day or _today()
    try:
        with _reader() as conn:
            rows = [dict(row) for row in conn.execute(
                "SELECT id, text, track_id, track_role FROM tasks WHERE track_id IS NOT NULL "
                "AND archived_at IS NULL")]
        stale = [(title_for(row, day), row["id"]) for row in rows]
        stale = [(title, task_id) for (title, task_id), row in zip(stale, rows) if title and title != row["text"]]
        if stale:
            with _writer() as conn:
                conn.executemany("UPDATE tasks SET text = ? WHERE id = ?", stale)
    except sqlite3.Error as exc:
        print(f"Track titles not refreshed: {type(exc).__name__}", flush=True)


# ── Completion: advance, and reopen as its exact reversal ──

def _set_state(conn, change, track, **fields):
    change.track("tracks", {"id": track["id"]})
    names = sorted(fields)
    values = [json.dumps(v, sort_keys=True) if n == "state" else v for n, v in ((n, fields[n]) for n in names)]
    conn.execute(f"UPDATE tracks SET {', '.join(f'{n} = ?' for n in names)} WHERE id = ?",
                 values + [track["id"]])


def _log(conn, change, *, day, track, role, label, task_id, book_id=None, season=None, item=None,
         label_kind=None):
    cursor = conn.execute(
        "INSERT INTO track_log (day, track_id, role, book_id, label, label_kind, season, item, task_id, at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (day, track["id"], role, book_id, label, label_kind, season, item, task_id, _now().isoformat()))
    change.inserted("track_log", {"id": cursor.lastrowid})


def shuffled_rest(opening, rng=None):
    """The cycle order: the opening books, then the other books of the 65,
    shuffled. With no opening, all 65 shuffled."""
    rest = [book for book in bible.ROTATION if book not in opening]
    (rng or RANDOM).shuffle(rest)
    return list(opening) + rest


def _write_order(conn, change, cycle, books):
    for position, book in enumerate(books, start=1):
        conn.execute("INSERT INTO bible_order (cycle, position, book) VALUES (?, ?, ?)",
                     (cycle, position, book))
        change.inserted("bible_order", {"cycle": cycle, "position": position})


def _advance_bible(conn, change, track):
    """One chapter on. A new book sets its overview; past the last book of the
    cycle, the next cycle is a full new shuffle of all 65."""
    state = dict(track["state"])
    book = _bible_book(conn, state)
    chapter = state.get("chapter", 1)
    note = ""
    if book is not None and chapter < bible.CHAPTERS[book]:
        state["chapter"] = chapter + 1
    else:
        state["position"] = state.get("position", 1) + 1
        state["chapter"] = 1
        if state["position"] > _cycle_length(conn, state.get("cycle", 1)):
            state["cycle"] = state.get("cycle", 1) + 1
            state["position"] = 1
            _write_order(conn, change, state["cycle"], shuffled_rest([]))
            first = _bible_book(conn, state)
            note = f"That finishes the whole rotation. Cycle {state['cycle']} starts tomorrow with {first}."
        state["overview_book"] = _bible_book(conn, state)
    _set_state(conn, change, track, state=state)
    return note


def _start_next_book(conn, change, day):
    """The first queued main book starts reading. Returns it or None."""
    waiting = queue(conn)
    if not waiting:
        return None
    nxt = waiting[0]
    change.track("books", {"id": nxt["id"]})
    conn.execute("UPDATE books SET status = 'reading', started_on = ?, current_chapter = "
                 "COALESCE(current_chapter, 1), toc_asked = 1 WHERE id = ?", (day, nxt["id"]))
    return _book(conn, nxt["id"])


def _finish(conn, change, book, day):
    """Finish a book. For the main book the next queued one starts; the
    returned sentence says what happens next."""
    change.track("books", {"id": book["id"]})
    conn.execute("UPDATE books SET status = 'finished', finished_on = ? WHERE id = ?", (day, book["id"]))
    if book["role"] != "main":
        return f"That finishes {book['title']}. It's on your read list."
    nxt = _start_next_book(conn, change, day)
    if nxt is None:
        return f"That finishes {book['title']}. {RECOMMEND_QUESTION}"
    return f"That finishes {book['title']}. Next is {nxt['title']}. {TOC_QUESTION}"


def _advance_book(conn, change, track, book, day, task_id, role="main"):
    chapter = book["current_chapter"] or 1
    _log(conn, change, day=day, track=track, role=role, label=f"Read {book['title']} chapter {chapter}",
         task_id=task_id, book_id=book["id"], item=chapter)
    if book["chapter_count"] is not None and chapter >= book["chapter_count"]:
        return _finish(conn, change, book, day)
    change.track("books", {"id": book["id"]})
    conn.execute("UPDATE books SET current_chapter = ? WHERE id = ?", (chapter + 1, book["id"]))
    if not book["toc_asked"]:
        # Asked once per book: the table of contents answers every length at once.
        conn.execute("UPDATE books SET toc_asked = 1 WHERE id = ?", (book["id"],))
        return TOC_QUESTION
    if _pages(conn, book["id"], chapter) is None:
        return f"How many pages was chapter {chapter}?"
    return ""


# ── A question from a Tasks tab check off, kept for his next turn ──
# A check off in the Tasks tab has no conversation to ask in, so its question
# ("How many pages was chapter 3?") waits here and is asked once, in his next
# chat or voice turn (owner, Nov 29 2026). One slot: a newer check off's
# question replaces an older one. It is kept in memory, like the follow up
# memory that reads his answer, so a restart drops it.

_QUEUED = {"question": None}
_QUEUED_LOCK = threading.Lock()


def queue_question(note, task_id, day):
    """Keep a check off's question for the next turn. Only a note that asks
    something is kept."""
    if not note or not note.rstrip().endswith("?"):
        return
    with _QUEUED_LOCK:
        _QUEUED["question"] = {"text": note.strip(), "task_id": task_id, "day": day}


def queued_question():
    """The waiting question, or None. Left in place: it is asked only once
    mark_question_asked says it was delivered. A question whose check off was
    reopened or undone since is dropped, since it no longer applies."""
    with _QUEUED_LOCK:
        held = _QUEUED["question"]
    if held is None:
        return None
    with _reader() as conn:
        still_done = _done_on(conn, held["task_id"], held["day"])
    if not still_done:
        drop_question(held)
        return None
    return held


def mark_question_asked(held):
    """The question was delivered in full: it is not asked again."""
    drop_question(held)


def drop_question(held):
    with _QUEUED_LOCK:
        if _QUEUED["question"] is held:
            _QUEUED["question"] = None


def on_complete(conn, change, task, day, assignment=None, feeds=None):
    """Advance a track for a completed task, inside the completion's own
    transaction and change. At most once per task day: a day already logged
    for this track and role does not advance again. Returns a sentence to add
    to the reply, or ""."""
    track = get_track(conn, task["track_id"])
    if track is None or track["archived_at"] is not None:
        return ""
    role = task["track_role"] or "main"
    if _log_for(conn, track["id"], role, day):
        return ""
    kind = track["kind"]
    if kind == "bible" and role == "overview":
        state = dict(track["state"])
        book = state.get("overview_book")
        if not book:
            return ""
        _log(conn, change, day=day, track=track, role=role, label=f"Watch BibleProject overview: {book}",
             task_id=task["id"], season=state.get("cycle", 1))
        state["overview_book"] = None
        _set_state(conn, change, track, state=state)
        return ""
    if kind == "bible":
        state = track["state"]
        _log(conn, change, day=day, track=track, role=role, label=current_title(conn, track, role, day),
             task_id=task["id"], season=state.get("cycle", 1), item=state.get("chapter", 1))
        return _advance_bible(conn, change, track)
    if kind == "book":
        book = reading_book(conn)
        if book is None:
            return ""
        return _advance_book(conn, change, track, book, day, task["id"])
    if kind in ("series", "simple") and track["follow"] == "latest" and track["link"]:
        # The episode the task linked is logged by its video id, so next
        # week links the next new one. With none out, the title is logged.
        # The assignment, checked just before in this transaction, names the
        # exact video the owner was shown; the feed is not read again here.
        if assignment is not None:
            token = assignment.rsplit(":", 1)[-1]
            video = token[2:] if token.startswith("v-") else None
        else:
            entry, _reason = latest_unlogged(conn, track, feeds if feeds is not None else {})
            video = entry[0] if entry else None
        # The row says which it holds, so it is read back the same way whatever
        # the track becomes later.
        _log(conn, change, day=day, track=track, role=role, label=video or track["title"], task_id=task["id"],
             label_kind="video" if video else None)
        return ""
    if kind == "series":
        _log(conn, change, day=day, track=track, role=role, label=_series_title(track), task_id=task["id"],
             season=track["season"], item=track["item"])
        if track["item"] is not None:
            _set_state(conn, change, track, item=track["item"] + 1)
        return ""
    _log(conn, change, day=day, track=track, role=role, label=current_title(conn, track, role, day) or track["title"],
         task_id=task["id"])
    return ""


def _completion_changes(conn, task_id, day):
    """The not undone changes that completed this task on `day`: its newest
    completion, and every "I read both" after it, newest first."""
    rows = [dict(row) for row in conn.execute(
        "SELECT * FROM task_changes WHERE undone_at IS NULL AND status = 'done' "
        "AND kind IN ('task_complete', 'track_extra') "
        "ORDER BY id DESC")]
    found = []
    for row in rows:
        records = json.loads(row["records"])
        if row["kind"] == "track_extra":
            if any(r["table"] == "track_log" and r["after"] and r["after"].get("task_id") == task_id
                   and r["after"].get("day") == day for r in records):
                found.append((row, records))
            continue
        if any(r["table"] == "task_completions" and r["key"] == {"task_id": task_id, "date": day}
               and r["after"] is not None for r in records):
            found.append((row, records))
            break
    if not found or found[-1][0]["kind"] != "task_complete":
        return []
    return found


def reverse_completion(conn, change, task, day):
    """Reopen of a track task on `day`: exactly the reversal of that day's
    completion (pointer, book status, overview, cycle and order, the extra
    "I read both" rows), checked like an undo but with no 30 minute limit.
    Returns "reversed", "changed_since", or None when no completion change
    is held (then the plain reopen runs)."""
    found = _completion_changes(conn, task["id"], day)
    if not found:
        return None
    for _row, records in found:
        for record in records:
            change.track(record["table"], record["key"])
    # Newest first, each checked against its after image once the newer ones
    # are reversed (an "I read both" sits on top of the completion). Any
    # mismatch rolls the whole reversal back.
    conn.execute("SAVEPOINT reopen_track")
    try:
        for _row, records in found:
            for record in records:
                current = task_changes.snapshot(conn, record["table"], record["key"])
                if not task_changes._still_after(conn, record["table"], current, record["after"]):
                    raise _Conflict
            task_changes._reverse(conn, records)
    except (_Conflict, sqlite3.IntegrityError):
        conn.execute("ROLLBACK TO reopen_track")
        conn.execute("RELEASE reopen_track")
        return "changed_since"
    conn.execute("RELEASE reopen_track")
    return "reversed"


class _Conflict(Exception):
    pass


# ── Matching tracks and books by name ──

def _best_name(target, names):
    return max(names, key=lambda name: task_matching.score(target, name))


def match_track(conn, target, day=None, kinds=None):
    """task_matching.Match over active tracks by name and computed title."""
    day = day or _today()
    rows = []
    for track in active_tracks(conn):
        if kinds and track["kind"] not in kinds:
            continue
        names = [track["name"], track["title"]]
        computed = current_title(conn, track, "main", day)
        if computed:
            names.append(computed)
        rows.append({"id": track["id"], "text": track["name"], "names": names, "track": track})
    found = task_matching.choose(target, rows, title=lambda row: _best_name(target, row["names"]))
    found.text = found.text.replace(" tasks match ", " tracks match ")
    return found


def match_book(conn, target, statuses=None, roles=None):
    rows = []
    for row in conn.execute("SELECT * FROM books ORDER BY id"):
        book = dict(row)
        if statuses and book["status"] not in statuses:
            continue
        if roles and book["role"] not in roles:
            continue
        rows.append(dict(book, text=book["title"]))
    found = task_matching.choose(target, rows)
    found.text = found.text.replace(" tasks match ", " books match ")
    return found


def match_category(conn, target):
    rows = [dict(row, text=row["name"]) for row in conn.execute(
        "SELECT * FROM book_categories WHERE archived_at IS NULL ORDER BY position, id")]
    found = task_matching.choose(target, rows)
    found.text = found.text.replace(" tasks match ", " categories match ")
    return found


def _one(found, what, target):
    if found.kind == "one":
        return found.row
    if found.kind in ("ask", "many"):
        _refuse(found.text, "ambiguous")
    _refuse(f"No {what} matches '{target}'.", "no_match")


# ── Writes that edit a track ──

def _change(conn, kind, summary):
    return task_changes.Change(conn, kind, summary)


def _commit(change):
    return change.commit(task_clock_now())


def task_clock_now():
    return database.task_clock()


def _track_tasks(conn, track_id, include_archived=False):
    sql = "SELECT * FROM tasks WHERE track_id = ?" + ("" if include_archived else " AND archived_at IS NULL")
    return [dict(row) for row in conn.execute(sql + " ORDER BY id", (track_id,))]


def _retitle_tasks(conn, change, track_id, day):
    """Write each of the track's tasks' title for `day` into tasks.text, as
    part of the change that made it different."""
    track = get_track(conn, track_id)
    for task in _track_tasks(conn, track_id):
        title = None
        if _done_on(conn, task["id"], day):
            entries = _log_for(conn, track_id, task["track_role"] or "main", day)
            title = _logged_title(track, entries[0]) if entries else None
        title = title or current_title(conn, track, task["track_role"] or "main", day)
        if title and title != task["text"]:
            change.track("tasks", {"id": task["id"]})
            conn.execute("UPDATE tasks SET text = ? WHERE id = ?", (title, task["id"]))


def _next_day_words(conn, track, day):
    weekdays = database.weekdays_list(track["weekdays"])
    first = date.fromisoformat(day)
    for offset in range(1, 8):
        candidate = first + timedelta(days=offset)
        if weekdays is None or candidate.isoweekday() in weekdays:
            from task_intent import day_words
            return day_words(candidate, first)
    return "tomorrow"


def swap(track_id, new_title, *, season=None, item=None, item_label=None, day=None):
    """Point a series or simple track at another show. The name follows when
    it was the old title. Season, item and label are cleared unless given;
    the old link and following go with the old show."""
    day = day or _today()
    with _writer() as conn:
        track = get_track(conn, track_id)
        if track is None or track["archived_at"] is not None:
            _refuse("That track is no longer active.")
        if track["kind"] in BUILT_IN:
            _refuse(f"Switching your {track['name']} track to something else isn't supported. "
                    f"You can remove it.", "unsupported")
        if task_matching.normalize(new_title) == task_matching.normalize(track["title"]) and item is None:
            _refuse(f"{track['name']} is already {track['title']}.")
        change = _change(conn, "track_swap", f"switching {track['name']} to {new_title}")
        name = new_title if track["name"].casefold() == track["title"].casefold() else track["name"]
        # A series stays a series (with no item it titles as just the show);
        # a simple slot becomes a series only when the words give an item.
        kind = "series" if item is not None else track["kind"]
        try:
            _set_state(conn, change, track, title=new_title, name=name, season=season, item=item,
                       item_label=(item_label or "episode") if item is not None else None, kind=kind,
                       link=None, link_kind=None, follow=None)
        except sqlite3.IntegrityError:
            _refuse(f"You already have a track called {new_title}.", "exists")
        _retitle_tasks(conn, change, track_id, day)
        done = any(_done_on(conn, t["id"], day) for t in _track_tasks(conn, track_id))
        _commit(change)
        now_title = _series_title(get_track(conn, track_id)) if kind == "series" else new_title
        if done:
            return (f"Switched {track['name']} to {now_title}. Today's is already done; it shows from "
                    f"{_next_day_words(conn, track, day)}.")
        return f"Switched {track['name']} to {now_title}. Today's title is {now_title}."


def set_item(track_id, *, item, season=None, item_label=None, day=None):
    day = day or _today()
    with _writer() as conn:
        track = get_track(conn, track_id)
        if track is None or track["archived_at"] is not None:
            _refuse("That track is no longer active.")
        if track["kind"] not in ("series", "simple"):
            _refuse(f"Your {track['name']} track counts its own place, so I can't set it that way.",
                    "unsupported")
        label = item_label or track["item_label"] or "episode"
        if (track["item"], track["season"], track["item_label"]) == (item, season, label) and track["kind"] == "series":
            _refuse(f"{track['name']} is already on {label} {item}.")
        change = _change(conn, "track_set_item", f"setting {track['name']} to {label} {item}")
        _set_state(conn, change, track, kind="series", item=item, season=season, item_label=label)
        _retitle_tasks(conn, change, track_id, day)
        _commit(change)
        where = f"season {season} {label} {item}" if season is not None else f"{label} {item}"
        return f"{track['name']} is now on {where}."


def add_track(*, name, title, kind, weekdays=None, item=None, season=None, item_label=None,
              link=None, link_kind=None, day=None, summary=None):
    """A new simple or series track with its recurring task. Returns the sentence."""
    day = day or _today()
    stored_days = database.weekdays_text(weekdays)
    with _writer() as conn:
        change = _change(conn, "track_add", summary or f"adding the {name} track")
        try:
            cursor = conn.execute(
                "INSERT INTO tracks (name, kind, title, item_label, season, item, weekdays, state, created_at, "
                "link, link_kind) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)",
                (name, kind, title, item_label if item is not None else None, season, item, stored_days,
                 _now().isoformat(), link, link_kind))
        except sqlite3.IntegrityError:
            _refuse(f"You already have a track called {name}.", "exists")
        track_id = cursor.lastrowid
        change.inserted("tracks", {"id": track_id})
        track = get_track(conn, track_id)
        text = current_title(conn, track, "main", day) or title
        cursor = conn.execute(
            "INSERT INTO tasks (text, recurrence, created_at, weekdays, track_id, track_role) "
            "VALUES (?, 'daily', ?, ?, ?, 'main')", (text, _now().isoformat(), stored_days, track_id))
        change.inserted("tasks", {"id": cursor.lastrowid})
        _commit(change)
    words = task_scheduling.repeat_words(database.weekdays_list(stored_days))
    return f"Added the {name} track, {words}: {text}."


def remove_track(track_id):
    """Archive the track and its tasks; history is kept."""
    with _writer() as conn:
        track = get_track(conn, track_id)
        if track is None or track["archived_at"] is not None:
            _refuse("That track is no longer active.")
        stamp = _now().isoformat()
        change = _change(conn, "track_remove", f"removing the {track['name']} track")
        _set_state(conn, change, track, archived_at=stamp)
        for task in _track_tasks(conn, track_id):
            change.track("tasks", {"id": task["id"]})
            conn.execute("UPDATE tasks SET archived_at = ? WHERE id = ?", (stamp, task["id"]))
        # Removing a paused track ends its pause, in this same change.
        pauses.end_for_archived(conn, change, "track", track_id)
        _commit(change)
        return f"Removed the {track['name']} track. Its history is kept."


def set_weekdays(track_id, weekdays, *, summary=None):
    """The one writer of a track's schedule: tracks.weekdays and its tasks'
    weekdays in the same transaction. Returns the change id."""
    stored = database.weekdays_text(weekdays)
    with _writer() as conn:
        track = get_track(conn, track_id)
        if track is None or track["archived_at"] is not None:
            _refuse("That track is no longer active.")
        words = task_scheduling.repeat_words(database.weekdays_list(stored))
        change = _change(conn, "task_repeat", summary or f"making the {track['name']} track repeat {words}")
        # Days chosen the 052 way clear any stored schedule: it would win.
        _set_state(conn, change, track, weekdays=stored, schedule=None)
        for task in _track_tasks(conn, track_id):
            change.track("tasks", {"id": task["id"]})
            conn.execute("UPDATE tasks SET weekdays = ?, schedule = NULL WHERE id = ?", (stored, task["id"]))
        return _commit(change)


def set_schedule(track_id, schedule, *, summary=None):
    """The one writer of a track's flexible schedule (migration 054): the
    track's and its tasks' schedule, with the 052 weekdays beside it, in one
    transaction. Returns the change id."""
    try:
        clean = schedules.validate(schedule)
    except schedules.ScheduleError as exc:
        _refuse(str(exc))
    stored = json.dumps(clean, sort_keys=True, separators=(",", ":"))
    legacy = schedules.legacy_weekdays(clean)
    with _writer() as conn:
        track = get_track(conn, track_id)
        if track is None or track["archived_at"] is not None:
            _refuse("That track is no longer active.")
        words = schedules.label({"schedule": stored}).lower()
        change = _change(conn, "task_repeat", summary or f"making the {track['name']} track repeat: {words}")
        _set_state(conn, change, track, weekdays=legacy, schedule=stored)
        for task in _track_tasks(conn, track_id):
            change.track("tasks", {"id": task["id"]})
            conn.execute("UPDATE tasks SET weekdays = ?, schedule = ? WHERE id = ?", (legacy, stored, task["id"]))
        return _commit(change)


def set_follow(track_id, on):
    with _writer() as conn:
        track = get_track(conn, track_id)
        if track is None or track["archived_at"] is not None:
            _refuse("That track is no longer active.")
        if on:
            if track["kind"] not in ("series", "simple") or not media_links.playlist_id(track["link"] or ""):
                _refuse(f"{track['name']} needs a YouTube playlist link first. Say 'link {track['name']} to' "
                        f"and the playlist link.", "no_playlist")
            if track["follow"] == "latest":
                _refuse(f"I'm already following the latest episode of {track['name']}.")
            change = _change(conn, "track_follow", f"following the latest episode of {track['name']}")
            _set_state(conn, change, track, follow="latest")
            _commit(change)
            return f"Following the latest episode of {track['name']}. Its task links the newest one."
        if track["follow"] != "latest":
            _refuse(f"I'm not following {track['name']}.")
        change = _change(conn, "track_follow", f"stopping following {track['name']}")
        _set_state(conn, change, track, follow=None)
        _commit(change)
        return f"Stopped following {track['name']}. Its task links the playlist again."


def set_link(track_id, url, kind):
    with _writer() as conn:
        track = get_track(conn, track_id)
        if track is None or track["archived_at"] is not None:
            _refuse("That track is no longer active.")
        if track["kind"] not in ("series", "simple"):
            _refuse(f"Your {track['name']} track can't hold a link.", "unsupported")
        change = _change(conn, "track_link", f"linking {track['name']}")
        _set_state(conn, change, track, link=url, link_kind=kind)
        _commit(change)
        return f"Linked {track['name']}. Its task opens it now."


def latest_read(track_id):
    """"what's the latest <slot>": the newest feed entry's title and date."""
    with _reader() as conn:
        track = get_track(conn, track_id)
    playlist = media_links.playlist_id((track or {}).get("link") or "")
    if not playlist:
        return f"{track['name']} has no YouTube playlist link, so I can't check."
    entries = media_links.feed_entries(playlist)
    if entries is None:
        return f"I couldn't check for a new episode of {track['name']}."
    if not entries:
        return f"There are no episodes of {track['name']} yet."
    _video, title, published = entries[0]
    when = published[:10]
    try:
        day = date.fromisoformat(when)
        when = f"{day.strftime('%B')} {day.day}"
    except ValueError:
        pass
    return f"The latest {track['name']} is {title}, posted {when}."


# ── Books ──

def _book_change(conn, kind, summary):
    return _change(conn, kind, summary)


def set_chapter(book_id, chapter):
    """"I'm on chapter N": 1 to chapter_count, or 1 to 200 when unknown."""
    with _writer() as conn:
        book = _book(conn, book_id)
        if book is None or book["status"] != "reading":
            _refuse("That book isn't being read.")
        top = book["chapter_count"] or UNKNOWN_MAX_CHAPTER
        if not 1 <= chapter <= top:
            _refuse(f"{book['title']} has chapters 1 to {top}.", "out_of_range")
        if book["current_chapter"] == chapter:
            _refuse(f"You're already on chapter {chapter} of {book['title']}.")
        change = _book_change(conn, "book_chapter", f"setting {book['title']} to chapter {chapter}")
        change.track("books", {"id": book_id})
        conn.execute("UPDATE books SET current_chapter = ? WHERE id = ?", (chapter, book_id))
        _retitle_book_task(conn, change)
        _commit(change)
        return f"You're on chapter {chapter} of {book['title']}."


def _retitle_book_task(conn, change):
    for track in active_tracks(conn):
        if track["kind"] == "book":
            _retitle_tasks(conn, change, track["id"], _today())


def read_chapter(book_id, chapter):
    """"I read chapter 3 of <title>": the next to read is 4."""
    with _writer() as conn:
        book = _book(conn, book_id)
        if book is None or book["status"] != "reading":
            _refuse("That book isn't being read.")
        top = book["chapter_count"] or UNKNOWN_MAX_CHAPTER
        if not 1 <= chapter <= top:
            _refuse(f"{book['title']} has chapters 1 to {top}.", "out_of_range")
        change = _book_change(conn, "book_chapter", f"marking chapter {chapter} of {book['title']} read")
        if book["chapter_count"] is not None and chapter == book["chapter_count"]:
            said = _finish(conn, change, book, _today())
            _retitle_book_task(conn, change)
            _commit(change)
            return said
        change.track("books", {"id": book_id})
        conn.execute("UPDATE books SET current_chapter = ? WHERE id = ?", (chapter + 1, book_id))
        _retitle_book_task(conn, change)
        _commit(change)
        return f"Got it. Next up in {book['title']} is chapter {chapter + 1}."


def finish_book(book_id):
    """"I finished my book" or "I finished <title>"."""
    with _writer() as conn:
        book = _book(conn, book_id)
        if book is None or book["status"] != "reading":
            _refuse("That book isn't being read.", "not_reading")
        change = _book_change(conn, "book_finish", f"finishing {book['title']}")
        said = _finish(conn, change, book, _today())
        _retitle_book_task(conn, change)
        _commit(change)
        return said


def read_extra(day=None):
    """"I read both": today's main book chapter was checked off, so one more
    chapter advances, logged as a second row for the next chapter."""
    day = day or _today()
    with _writer() as conn:
        tracks = [t for t in active_tracks(conn) if t["kind"] == "book"]
        tasks = [t for track in tracks for t in _track_tasks(conn, track["id"])]
        done = [t for t in tasks if _done_on(conn, t["id"], day)]
        book = reading_book(conn)
        if not done or book is None:
            _refuse("Check off today's chapter first, then tell me you read the next one too.", "not_done")
        # Anchor to today's own logged chapter: one extra row, for the next chapter of the same book.
        logged = _log_for(conn, done[0]["track_id"], "main", day)
        if len(logged) != 1:
            _refuse("That second chapter is already counted for today.", "already")
        if logged[0]["book_id"] != book["id"] or (book["current_chapter"] or 1) != (logged[0]["item"] or 0) + 1:
            _refuse("I can't tell which second chapter you mean, so I changed nothing. "
                    "Say 'I'm on chapter N' to set your place.", "changed_since")
        change = _change(conn, "track_extra", f"marking chapter {book['current_chapter'] or 1} of "
                                              f"{book['title']} read too")
        track = get_track(conn, done[0]["track_id"])
        chapter = book["current_chapter"] or 1
        note = _advance_book(conn, change, track, book, day, done[0]["id"])
        _commit(change)
        said = f"Nice. Chapter {chapter} of {book['title']} counts too."
        return f"{said} {note}".strip()


def set_toc(book_id, starts, last_page=None):
    """Store chapter start pages, and with the last page the chapter count.
    Start pages must strictly increase with the chapter number, counting the
    ones already stored; an answer that breaks it writes nothing."""
    with _writer() as conn:
        book = _book(conn, book_id)
        if book is None:
            _refuse("I don't know that book.")
        chapters = _chapters(conn, book_id)
        merged = {n: c["start_page"] for n, c in chapters.items() if c["start_page"] is not None}
        merged.update(starts)
        ordered = sorted(merged.items())
        for (prev, prev_page), (number, page) in zip(ordered, ordered[1:]):
            if page <= prev_page:
                _refuse(f"Chapter {number} starts on page {page}, which isn't after chapter {prev} on page "
                        f"{prev_page}. Which page does chapter {number} start on?", "not_increasing")
        if last_page is None and ordered and book["chapter_count"] == ordered[-1][0]:
            # The last page is already known: keep that boundary when a start page is corrected.
            last = chapters.get(ordered[-1][0])
            if last is not None and last["start_page"] is not None and last["pages"] is not None:
                last_page = last["start_page"] + last["pages"] - 1
        if last_page is not None and ordered and last_page < ordered[-1][1]:
            _refuse(f"The last page, {last_page}, is before chapter {ordered[-1][0]} starts.", "not_increasing")
        if not ordered:
            _refuse("Which page does chapter 1 start on?")
        change = _book_change(conn, "book_pages", f"saving the chapter pages of {book['title']}")
        for number, page in ordered:
            nxt = merged.get(number + 1)
            pages = (nxt - page) if nxt is not None else None
            if last_page is not None and number == ordered[-1][0]:
                pages = last_page - page + 1
            existing = chapters.get(number)
            if existing is not None and pages is None:
                pages = existing["pages"] if existing["start_page"] is None else None
            change.track("book_chapters", {"book_id": book_id, "chapter": number})
            conn.execute("INSERT INTO book_chapters (book_id, chapter, start_page, pages) VALUES (?, ?, ?, ?) "
                         "ON CONFLICT (book_id, chapter) DO UPDATE SET start_page = excluded.start_page, "
                         "pages = excluded.pages", (book_id, number, page, pages))
        if last_page is not None:
            change.track("books", {"id": book_id})
            conn.execute("UPDATE books SET chapter_count = ? WHERE id = ?", (ordered[-1][0], book_id))
        _retitle_book_task(conn, change)
        _commit(change)
        numbers = [n for n in starts]
        said = f"Saved the start page{'s' if len(numbers) != 1 else ''} for chapter{'s' if len(numbers) != 1 else ''} " \
               f"{_and([str(n) for n in sorted(numbers)])}" if numbers else "Saved the last page"
        if last_page is not None:
            return f"{said}. {book['title']} has {ordered[-1][0]} chapters."
        return f"{said}. What page does the next chapter start on, or what's the last page?"


def _and(words):
    if len(words) <= 1:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def set_chapter_length(book_id, chapter, pages):
    with _writer() as conn:
        book = _book(conn, book_id)
        if book is None:
            _refuse("I don't know that book.")
        if not 1 <= pages <= 500:
            _refuse("That doesn't sound like a chapter length.", "out_of_range")
        change = _book_change(conn, "book_pages", f"saving the length of chapter {chapter} of {book['title']}")
        change.track("book_chapters", {"book_id": book_id, "chapter": chapter})
        conn.execute("INSERT INTO book_chapters (book_id, chapter, pages) VALUES (?, ?, ?) "
                     "ON CONFLICT (book_id, chapter) DO UPDATE SET pages = excluded.pages",
                     (book_id, chapter, pages))
        _retitle_book_task(conn, change)
        _commit(change)
        return f"Saved: chapter {chapter} of {book['title']} was {pages} pages."


def reorder(book_id, after_id=None):
    """"put X next" (after_id None) or "move X after Y". Read back as the new order."""
    with _writer() as conn:
        waiting = queue(conn)
        ids = [b["id"] for b in waiting]
        if book_id not in ids or (after_id is not None and after_id not in ids) or book_id == after_id:
            _refuse("That book isn't in your queue.", "unknown_book")
        moving = next(b for b in waiting if b["id"] == book_id)
        ids.remove(book_id)
        ids.insert(0 if after_id is None else ids.index(after_id) + 1, book_id)
        if ids == [b["id"] for b in waiting]:
            _refuse(f"{moving['title']} is already there.")
        change = _book_change(conn, "book_reorder", f"moving {moving['title']} in your queue")
        for position, ident in enumerate(ids, start=1):
            change.track("books", {"id": ident})
            conn.execute("UPDATE books SET position = ? WHERE id = ?", (position, ident))
        _commit(change)
        titles = [_book(conn, ident)["title"] for ident in ids]
        return f"Your queue is now: {', '.join(titles)}."


def _category_id(conn, name):
    if not name:
        return None
    return _one(match_category(conn, name), "category", name)["id"]


def add_to_queue(title, author=None, category=None, *, app=None, from_id=None, summary=None):
    """Add a main book to the queue. With nothing reading, it starts at once
    and the table of contents question is asked. from_id moves an on deck
    book instead of making a new one."""
    day = _today()
    with _writer() as conn:
        category_id = _category_id(conn, category) if isinstance(category, str) else category
        change = _book_change(conn, "book_add", summary or f"adding {title} to your reading list")
        reading = reading_book(conn)
        status = "queued" if reading else "reading"
        tail = conn.execute("SELECT COALESCE(MAX(position), 0) FROM books WHERE role = 'main' "
                            "AND status = 'queued'").fetchone()[0]
        if from_id is not None:
            # Recheck at acceptance, and say the title of the row actually moved.
            row = _book(conn, from_id)
            if row is None or row["status"] != "on_deck":
                _refuse("That book isn't on deck any more, so I didn't add it.", "changed_since")
            title = row["title"]
            change.track("books", {"id": from_id})
            conn.execute("UPDATE books SET status = ?, position = ?, started_on = ?, current_chapter = ?, "
                         "toc_asked = ?, category_id = COALESCE(?, category_id) WHERE id = ?",
                         (status, tail + 1 if status == "queued" else None, day if status == "reading" else None,
                          1 if status == "reading" else None, int(status == "reading"), category_id, from_id))
            book_id = from_id
        else:
            cursor = conn.execute(
                "INSERT INTO books (title, author, role, status, position, current_chapter, started_on, toc_asked, "
                "category_id, app) VALUES (?, ?, 'main', ?, ?, ?, ?, ?, ?, ?)",
                (title, author, status, tail + 1 if status == "queued" else None,
                 1 if status == "reading" else None, day if status == "reading" else None,
                 int(status == "reading"), category_id, app))
            book_id = cursor.lastrowid
            change.inserted("books", {"id": book_id})
        _retitle_book_task(conn, change)
        _commit(change)
    if status == "reading":
        return f"Added {title}. You're reading it now, starting at chapter 1. {TOC_QUESTION}"
    return f"Added {title} to your reading list."


def add_read(title):
    """"add <title> to books I've read": finished, before MILES."""
    with _writer() as conn:
        found = match_book(conn, title, statuses=("finished",))
        if found.kind == "one" and task_matching.score(title, found.row["title"]) == 1.0:
            _refuse(f"{found.row['title']} is already on your read list.")
        change = _book_change(conn, "book_read", f"adding {title} to books you've read")
        cursor = conn.execute("INSERT INTO books (title, role, status) VALUES (?, 'main', 'finished')", (title,))
        change.inserted("books", {"id": cursor.lastrowid})
        _commit(change)
        return f"Added {title} to the books you've read."


def mark_skimmed(book_id):
    with _writer() as conn:
        book = _book(conn, book_id)
        if book is None or book["status"] != "finished":
            _refuse("Only a book you finished can be marked skimmed.")
        if book["skimmed"]:
            _refuse(f"{book['title']} is already marked skimmed.")
        change = _book_change(conn, "book_skimmed", f"marking {book['title']} skimmed")
        change.track("books", {"id": book_id})
        conn.execute("UPDATE books SET skimmed = 1 WHERE id = ?", (book_id,))
        _commit(change)
        return f"Marked {book['title']} as skimmed. It's off your read list."


def set_app(book_id, app):
    with _writer() as conn:
        book = _book(conn, book_id)
        if book is None:
            _refuse("I don't know that book.")
        if book["app"] == app:
            _refuse(f"{book['title']} is already set to {APP_NAMES[app]}.")
        change = _book_change(conn, "book_app", f"setting {book['title']} to {APP_NAMES[app]}")
        change.track("books", {"id": book_id})
        conn.execute("UPDATE books SET app = ? WHERE id = ?", (app, book_id))
        _commit(change)
        if app == "physical":
            return f"Got it: you have a physical copy of {book['title']}."
        return f"Got it: {book['title']} is in {APP_NAMES[app]}."


def put_in_category(book_id, category_id):
    with _writer() as conn:
        book = _book(conn, book_id)
        category = conn.execute("SELECT * FROM book_categories WHERE id = ?", (category_id,)).fetchone()
        if book is None or category is None:
            _refuse("I don't know that book or category.")
        if book["category_id"] == category_id:
            _refuse(f"{book['title']} is already in {category['name']}.")
        change = _book_change(conn, "book_category", f"putting {book['title']} in {category['name']}")
        change.track("books", {"id": book_id})
        conn.execute("UPDATE books SET category_id = ? WHERE id = ?", (category_id, book_id))
        _commit(change)
        return f"Put {book['title']} in {category['name']}."


def add_on_deck(title, category_id):
    with _writer() as conn:
        category = conn.execute("SELECT * FROM book_categories WHERE id = ?", (category_id,)).fetchone()
        if category is None:
            _refuse("I don't know that category.")
        found = match_book(conn, title)
        if found.kind == "one" and task_matching.score(title, found.row["title"]) >= 0.9:
            _refuse(f"{found.row['title']} is already one of your books.")
        change = _book_change(conn, "book_on_deck", f"adding {title} to your on deck list")
        cursor = conn.execute("INSERT INTO books (title, role, status, category_id) VALUES (?, 'main', 'on_deck', ?)",
                              (title, category_id))
        change.inserted("books", {"id": cursor.lastrowid})
        _commit(change)
        return f"Added {title} to your on deck list in {category['name']}."


# ── Categories ──

def add_category(name):
    with _writer() as conn:
        position = conn.execute("SELECT COALESCE(MAX(position), 0) + 1 FROM book_categories").fetchone()[0]
        change = _change(conn, "category_add", f"adding the {name} category")
        try:
            cursor = conn.execute("INSERT INTO book_categories (name, position) VALUES (?, ?)", (name, position))
        except sqlite3.IntegrityError:
            _refuse(f"You already have a category called {name}.", "exists")
        change.inserted("book_categories", {"id": cursor.lastrowid})
        _commit(change)
        return f"Added the {name} category."


def _category(conn, category_id):
    row = conn.execute("SELECT * FROM book_categories WHERE id = ? AND archived_at IS NULL",
                       (category_id,)).fetchone()
    if row is None:
        _refuse("That category is no longer there.")
    return dict(row)


def rename_category(category_id, new_name):
    with _writer() as conn:
        category = _category(conn, category_id)
        if category["name"] == new_name:
            _refuse(f"It's already called {new_name}.")
        change = _change(conn, "category_rename", f"renaming the {category['name']} category to {new_name}")
        change.track("book_categories", {"id": category_id})
        try:
            conn.execute("UPDATE book_categories SET name = ? WHERE id = ?", (new_name, category_id))
        except sqlite3.IntegrityError:
            _refuse(f"You already have a category called {new_name}.", "exists")
        _commit(change)
        return f"Renamed the {category['name']} category to {new_name}."


def remove_category(category_id):
    """Archive it; its books keep the id and read as no category."""
    with _writer() as conn:
        category = _category(conn, category_id)
        change = _change(conn, "category_remove", f"removing the {category['name']} category")
        change.track("book_categories", {"id": category_id})
        conn.execute("UPDATE book_categories SET archived_at = ? WHERE id = ?", (_now().isoformat(), category_id))
        _commit(change)
        return f"Removed the {category['name']} category."


def set_weight(category_id, weight):
    if not 0.25 <= weight <= 4:
        _refuse("A weight goes from a quarter to four.", "out_of_range")
    with _writer() as conn:
        category = _category(conn, category_id)
        if category["weight"] == weight:
            _refuse(f"{category['name']} already has weight {_weight_words(weight)}.")
        change = _change(conn, "category_weight", f"setting the weight of {category['name']} to "
                                                  f"{_weight_words(weight)}")
        change.track("book_categories", {"id": category_id})
        conn.execute("UPDATE book_categories SET weight = ? WHERE id = ?", (weight, category_id))
        _commit(change)
        if weight == 1:
            return f"{category['name']} is back to normal weight."
        return f"{category['name']} now has weight {_weight_words(weight)}."


def _weight_words(weight):
    return str(int(weight)) if float(weight).is_integer() else str(weight)


# ── The category wheel ──

BEFORE_MILES_DAYS = 3650


def category_ranking(conn, day=None):
    """Active categories, best pick first, as dicts with gap, never_read and
    weighted. Weighted gap = days since the last read × weight; a category
    never read ranks above every read one (then by weight, then position).
    A finished book with no date (before MILES) counts as read 3650 days ago.
    Skimmed books do not count as read."""
    today = date.fromisoformat(day or _today())
    ranked = []
    for row in conn.execute("SELECT * FROM book_categories WHERE archived_at IS NULL ORDER BY position, id"):
        category = dict(row)
        reads = [r[0] for r in conn.execute(
            "SELECT finished_on FROM books WHERE category_id = ? AND status = 'finished' AND skimmed = 0",
            (category["id"],))]
        if not reads:
            category.update(never_read=True, gap=None, weighted=None)
        else:
            dated = [date.fromisoformat(d) for d in reads if d]
            gap = (today - max(dated)).days if dated else BEFORE_MILES_DAYS
            category.update(never_read=False, gap=gap, weighted=gap * category["weight"])
        ranked.append(category)
    ranked.sort(key=lambda c: (not c["never_read"],
                               -c["weight"] if c["never_read"] else -c["weighted"],
                               c["position"], c["id"]))
    return ranked


# ── Reads ──

def read_list(conn):
    """Finished, not skimmed books: newest finished_on first, then before MILES."""
    return [dict(row) for row in conn.execute(
        "SELECT * FROM books WHERE status = 'finished' AND skimmed = 0 "
        "ORDER BY finished_on IS NULL, finished_on DESC, id")]


def describe(what, name=None):
    """The read only answers, as one sentence each."""
    with _reader() as conn:
        if what == "read_list":
            books = read_list(conn)
            if not books:
                return "You haven't finished a book yet."
            parts = []
            for book in books:
                if book["finished_on"]:
                    day = date.fromisoformat(book["finished_on"])
                    # The date alone: a word like "finished" in a read reads as a claim.
                    parts.append(f"{book['title']} ({day.strftime('%B')} {day.day}, {day.year})")
                else:
                    parts.append(f"{book['title']} (before MILES)")
            return "Books you've read: " + "; ".join(parts) + "."
        if what == "shelf":
            main = reading_book(conn)
            passive = reading_book(conn, "passive")
            waiting = queue(conn)
            parts = [f"You're reading {main['title']}, chapter {main['current_chapter'] or 1}." if main
                     else "No main book right now."]
            parts.append("Up next: " + ", ".join(b["title"] for b in waiting) + "." if waiting
                         else "Your queue is empty.")
            if passive:
                parts.append(f"On the side: {passive['title']}, chapter {passive['current_chapter'] or 1}.")
            return " ".join(parts)
        if what == "queue":
            waiting = queue(conn)
            if not waiting:
                return "Your queue is empty."
            return ("Your queue: " + ", ".join(b["title"] for b in waiting) +
                    ". What should I move? Say 'put X next' or 'move X after Y'.")
        if what == "chapter":
            book = reading_book(conn)
            if book is None:
                return "You're not reading a main book right now."
            count = f" of {book['chapter_count']}" if book["chapter_count"] else ""
            return f"You're on chapter {book['current_chapter'] or 1}{count} of {book['title']}."
        if what == "chapter_pages":
            book = reading_book(conn)
            if book is None:
                return "You're not reading a main book right now."
            chapters = _chapters(conn, book["id"])
            if not chapters:
                return f"I don't have chapter pages for {book['title']} yet."
            parts = []
            for number, chapter in chapters.items():
                start = f"starts page {chapter['start_page']}" if chapter["start_page"] else "start unknown"
                length = f", {chapter['pages']} pages" if chapter["pages"] else ""
                parts.append(f"chapter {number} {start}{length}")
            return f"{book['title']}: " + "; ".join(parts) + "."
        if what == "cycle":
            for track in active_tracks(conn):
                if track["kind"] == "bible":
                    state = track["state"]
                    return (f"You're on cycle {state.get('cycle', 1)} of the Bible rotation, reading "
                            f"{_bible_book(conn, state)} {state.get('chapter', 1)}.")
            return "You don't have a Bible track."
        if what == "categories":
            ranked = category_ranking(conn)
            if not ranked:
                return "You don't have any book categories yet."
            names = [c["name"] + (f" (weight {_weight_words(c['weight'])})" if c["weight"] != 1 else "")
                     for c in sorted(ranked, key=lambda c: (c["position"], c["id"]))]
            return "Your categories: " + ", ".join(names) + "."
        if what == "tracks":
            tracks = active_tracks(conn)
            if not tracks:
                return "You don't have any tracks."
            return "Your tracks: " + ", ".join(t["name"] for t in tracks) + "."
        if what == "latest":
            found = match_track(conn, name or "", kinds=("series", "simple"))
            if found.kind != "one":
                return found.text or f"No track matches '{name}'."
            track_id = found.row["id"]
    if what == "latest":
        return latest_read(track_id)
    return "I can't read that."


# ── Creating the built in tracks (the seed script, and tests) ──

def insert_track(conn, change, *, kind, name, title, weekdays=None, state=None, item=None, season=None,
                 item_label=None, link=None, link_kind=None, follow=None, roles=("main",), category=None):
    """Insert a track and its tasks on the caller's transaction and change.
    roles names the tasks it owns: none for a passive track, ("main",
    "overview") for the Bible. category (migration 054) is kept on the track
    and its tasks; a metric track is "other". Returns the track id."""
    stored_days = database.weekdays_text(weekdays)
    # category is a 054 column: named only when set, so a v1 seed still runs
    # on a 053 database (review, Nov 30 2026).
    extra = {"category": category} if category is not None else {}
    track_columns = {"name": name, "kind": kind, "title": title, "item_label": item_label, "season": season,
                     "item": item, "weekdays": stored_days,
                     "state": json.dumps(state, sort_keys=True) if state is not None else None,
                     "created_at": _now().isoformat(), "link": link, "link_kind": link_kind, "follow": follow,
                     **extra}
    cursor = conn.execute(
        f"INSERT INTO tracks ({', '.join(track_columns)}) VALUES ({', '.join('?' for _ in track_columns)})",
        list(track_columns.values()))
    track_id = cursor.lastrowid
    change.inserted("tracks", {"id": track_id})
    track = get_track(conn, track_id)
    for role in roles:
        text = current_title(conn, track, role, _today()) or title
        task_columns = {"text": text, "recurrence": "daily", "created_at": _now().isoformat(),
                        "weekdays": stored_days, "track_id": track_id, "track_role": role, **extra}
        task = conn.execute(
            f"INSERT INTO tasks ({', '.join(task_columns)}) VALUES ({', '.join('?' for _ in task_columns)})",
            list(task_columns.values()))
        change.inserted("tasks", {"id": task.lastrowid})
    return track_id


def insert_steps(conn, change, *, name, target, weekdays=None):
    """The steps track (Amendment 1): a metric track fed by Oura, daily,
    category other, with its step target in state. The target is checked."""
    if not metrics.MIN_TARGET <= target <= metrics.MAX_TARGET:
        raise ValueError("The step target is out of range")
    return insert_track(conn, change, kind="metric", name=name, title="Steps", weekdays=weekdays,
                        state={"source": metrics.SOURCE, "target": target}, category="other")


def set_target(track_id, target):
    """"Set my step goal to N": the one writer of a metric track's target,
    undoable. Refuses, writing nothing, a target outside 1,000 to 50,000."""
    if not isinstance(target, int) or not metrics.MIN_TARGET <= target <= metrics.MAX_TARGET:
        _refuse(f"The step goal has to be between {metrics.words(metrics.MIN_TARGET)} and "
                f"{metrics.words(metrics.MAX_TARGET)}.", "range")
    with _writer() as conn:
        track = get_track(conn, track_id)
        if track is None or track["archived_at"] is not None or track["kind"] != "metric":
            _refuse("That isn't a steps track.")
        if metrics.target_of(track) == target:
            _refuse(f"Your step goal is already {metrics.words(target)}.", "same")
        change = _change(conn, "steps_goal", f"setting your step goal to {metrics.words(target)}")
        state = dict(track["state"], target=target)
        _set_state(conn, change, track, state=state)
        _commit(change)
    return f"Your step goal is now {metrics.words(target)}."


def insert_bible(conn, change, *, name, weekdays=None, opening=(), rng=None):
    """The Bible track: cycle 1 is the opening books then the shuffled rest,
    pointer on chapter 1 of the first book, its overview pending."""
    order = shuffled_rest([bible.canonical(b) for b in opening], rng)
    _write_order(conn, change, 1, order)
    state = {"cycle": 1, "position": 1, "chapter": 1, "overview_book": order[0]}
    return insert_track(conn, change, kind="bible", name=name, title="Bible", weekdays=weekdays, state=state,
                        roles=("main", "overview"))


def insert_book(conn, change, *, title, author=None, role="main", status="queued", position=None,
                current_chapter=None, category_id=None, app=None, day=None):
    reading = status == "reading"
    cursor = conn.execute(
        "INSERT INTO books (title, author, role, status, position, current_chapter, started_on, category_id, app) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (title, author, role, status, position, (current_chapter or 1) if reading else current_chapter,
         (day or _today()) if reading else None, category_id, app))
    change.inserted("books", {"id": cursor.lastrowid})
    return cursor.lastrowid


@contextmanager
def creating(summary="setting up tracks", kind="track_setup"):
    """One writer transaction and change for inserting tracks and books."""
    with _writer() as conn:
        change = _change(conn, kind, summary)
        yield conn, change
        _commit(change)
