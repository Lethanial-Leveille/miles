"""Tracks, piece B of docs/work/tasks-editing-reading-contract.md: migration
053, the computed titles, completion advance and reopen reversal, the Bible
table and rotation, the main book's chapters, the passive book, track edits,
read history, the category wheel and the Task fields. Offline, with fake
titles only ("Book A", "Show B"); Bible book names are public reference data."""

import json
import random
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import bible
import database
import media_links
import server
import task_changes
import tasks_view
import tracks

# Wednesday Nov 25 2026, noon in New York.
NOON_UTC = datetime(2026, 11, 25, 17, 0, tzinfo=timezone.utc)
DAY = "2026-11-25"


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    state = {"now": NOON_UTC}
    monkeypatch.setattr(database, "_utc_now", lambda: state["now"])
    monkeypatch.setattr(tracks, "RANDOM", random.Random(7))
    media_links._FEEDS.clear()

    def no_network(url, timeout):
        raise AssertionError(f"network read in a test: {url}")
    monkeypatch.setattr(media_links, "FETCH", no_network)
    return state


def at(clock, iso_utc):
    clock["now"] = datetime.fromisoformat(iso_utc).replace(tzinfo=timezone.utc)


@pytest.fixture
def client(db):
    server.app.dependency_overrides[server.get_current_user] = lambda: "fake-actor"
    yield TestClient(server.app)
    server.app.dependency_overrides.clear()


def rows(db, sql, *args):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


def track_tasks(db, track_id):
    return rows(db, "SELECT * FROM tasks WHERE track_id = ? ORDER BY id", track_id)


def make(kind, **kw):
    with tracks.creating() as (conn, change):
        return tracks.insert_track(conn, change, kind=kind, **kw)


def make_bible(opening=("Jude", "Obadiah")):
    with tracks.creating() as (conn, change):
        return tracks.insert_bible(conn, change, name="bible", opening=opening)


def make_books(*books, track=True):
    with tracks.creating() as (conn, change):
        ids = [tracks.insert_book(conn, change, **book) for book in books]
        track_id = tracks.insert_track(conn, change, kind="book", name="main book", title="Main book") if track else None
    return ids, track_id


def today_task(task_id):
    return tasks_view.one(task_id)


def complete(task_id, day=DAY):
    log = {}
    result, _task = database.apply_task_completion(task_id, complete=True, now=database.task_clock(), today=day,
                                                   expected_day=None, log=log)
    assert result == "ok"
    return log


def reopen(task_id, day=DAY):
    return database.apply_task_completion(task_id, complete=False, now=database.task_clock(), today=day,
                                          expected_day=None)[0]


def state_of(db, track_id):
    return json.loads(rows(db, "SELECT state FROM tracks WHERE id = ?", track_id)[0]["state"])


# ── Migration 053 ──

def test_054_is_registered_last_and_from_53_adds_only_its_tables(tmp_path, monkeypatch):
    assert (53, database._migration_053_tracks) in database.MIGRATIONS
    path = str(tmp_path / "at53.db")
    monkeypatch.setattr(database, "DB_PATH", path)
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= 52])
        database.init_db()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO tasks (id, text, recurrence, created_at, weekdays) VALUES (1, 'Task D', 'daily', 't', '7')")
        before = conn.execute("SELECT * FROM tasks").fetchall()
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    with monkeypatch.context() as patch:
        # 054 has its own test; this one is about what 053 adds.
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= 53])
        database.init_db()
        database.init_db()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (53,)
        after = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert after - tables == {"tracks", "books", "book_categories", "book_chapters", "bible_order",
                                  "track_log", "seed_runs"}
        task = conn.execute("SELECT * FROM tasks").fetchall()
        assert [r[:-2] for r in task] == before and task[0][-2:] == (None, None)
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index' "
                                              "AND sql IS NOT NULL")}
        assert {"tracks_active_name", "book_categories_active_name", "books_one_main_reading",
                "track_log_once", "track_log_by_track", "tasks_by_track"} <= indexes


def test_054_checks_and_unique_indexes(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        for sql in (
                "INSERT INTO tracks (name, kind, title, created_at) VALUES ('x', 'monthly', 't', 'c')",
                "INSERT INTO tracks (name, kind, title, created_at, link_kind) VALUES ('x', 'simple', 't', 'c', 'spotify')",
                "INSERT INTO tracks (name, kind, title, created_at, follow) VALUES ('x', 'simple', 't', 'c', 'all')",
                "INSERT INTO books (title, role, status) VALUES ('Book A', 'main', 'wishlist')",
                "INSERT INTO books (title, role, status, app) VALUES ('Book A', 'main', 'queued', 'nook')",
                "INSERT INTO book_categories (name, position, weight) VALUES ('History', 1, 5)",
                "INSERT INTO book_categories (name, position, weight) VALUES ('History', 1, 0.1)"):
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql)
        conn.execute("INSERT INTO books (title, role, status, app) VALUES ('Book A', 'main', 'on_deck', 'physical')")
        conn.execute("INSERT INTO books (title, role, status) VALUES ('Book B', 'main', 'reading')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO books (title, role, status) VALUES ('Book C', 'main', 'reading')")
        conn.execute("INSERT INTO books (title, role, status) VALUES ('Book C', 'passive', 'reading')")
        conn.execute("INSERT INTO tracks (name, kind, title, created_at) VALUES ('Show B', 'series', 't', 'c')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO tracks (name, kind, title, created_at) VALUES ('show b', 'series', 't', 'c')")
        conn.execute("INSERT INTO tracks (name, kind, title, created_at, archived_at) VALUES ('Show B', 'series', 't', 'c', 'a')")
        conn.execute("INSERT INTO book_categories (name, position) VALUES ('History', 1)")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO book_categories (name, position) VALUES ('history', 2)")
        assert conn.execute("SELECT weight FROM book_categories").fetchone() == (1.0,)


# ── The Bible table ──

def test_the_bible_table_is_66_books_and_1189_chapters():
    assert len(bible.CHAPTERS) == 66
    assert sum(bible.CHAPTERS.values()) == 1189
    assert len(bible.ROTATION) == 65 and "Proverbs" not in bible.ROTATION
    assert bible.canonical("song of solomon") == "Song of Solomon" and bible.canonical("Book X") is None


# ── The task day and Proverbs ──

@pytest.fixture
def utc_process(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    yield
    monkeypatch.delenv("TZ")
    time.tzset()


@pytest.mark.parametrize("utc, number", [
    ("2027-01-31T17:00:00", 31), ("2027-02-01T17:00:00", 1), ("2027-02-28T17:00:00", 28),
    ("2027-03-01T17:00:00", 1), ("2028-02-29T17:00:00", 29),
    # 1:30 a.m. in New York on Mar 1 (06:30 UTC) still counts for Feb 28.
    ("2027-03-01T06:30:00", 28)])
def test_proverbs_numbers_by_the_new_york_task_day(db, clock, utc_process, utc, number):
    track_id = make("proverbs", name="proverbs", title="Proverbs")
    at(clock, utc)
    [task] = track_tasks(db, track_id)
    assert today_task(task["id"])["title"] == f"Proverbs {number}"


def test_a_track_completion_in_a_utc_process_lands_on_the_new_york_day(db, clock, utc_process):
    track_id = make("proverbs", name="proverbs", title="Proverbs")
    [task] = track_tasks(db, track_id)
    at(clock, "2026-11-26T06:30:00")      # 1:30 a.m. on the 26th in New York
    assert database.complete_task(task["id"])
    assert rows(db, "SELECT day, label FROM track_log") == [{"day": "2026-11-25", "label": "Proverbs 25"}]


# ── The Bible rotation ──

def bible_tasks(db, track_id):
    main, overview = track_tasks(db, track_id)
    assert (main["track_role"], overview["track_role"]) == ("main", "overview")
    return main["id"], overview["id"]


def test_bible_starts_with_the_opening_and_shuffles_the_rest(db):
    track_id = make_bible()
    order = [r["book"] for r in rows(db, "SELECT book FROM bible_order WHERE cycle = 1 ORDER BY position")]
    assert order[:2] == ["Jude", "Obadiah"] and len(order) == 65 and len(set(order)) == 65
    assert "Proverbs" not in order
    main, overview = bible_tasks(db, track_id)
    assert today_task(main)["title"] == "Read Jude 1"
    assert today_task(main)["assignment"] == "bible:c1:Jude:1"
    assert today_task(overview)["title"] == "Watch BibleProject overview: Jude"
    assert today_task(overview)["assignment"] == "bible_overview:c1:Jude"
    assert today_task(main)["track"] == {"id": track_id, "name": "bible", "kind": "bible"}


def test_bible_no_completion_no_advance_and_two_in_a_day_advance_once(db, clock):
    track_id = make_bible(("Genesis",))
    main, _ = bible_tasks(db, track_id)
    at(clock, "2026-11-27T17:00:00")        # two missed days
    assert today_task(main)["title"] == "Read Genesis 1"
    complete(main, "2026-11-27")
    complete(main, "2026-11-27")
    assert state_of(db, track_id)["chapter"] == 2
    # A done day shows what was done; the next day shows the next chapter.
    assert today_task(main)["title"] == "Read Genesis 1" and today_task(main)["status"] == "done"
    at(clock, "2026-11-28T17:00:00")
    assert today_task(main)["title"] == "Read Genesis 2"


def test_bible_reopen_reverses_the_advance(db, client):
    track_id = make_bible(("Genesis",))
    main, _ = bible_tasks(db, track_id)
    client.post(f"/tasks/{main}/complete", json={"day": DAY})
    assert state_of(db, track_id)["chapter"] == 2
    response = client.post(f"/tasks/{main}/reopen", json={"day": DAY})
    assert response.status_code == 200, response.text
    assert state_of(db, track_id)["chapter"] == 1 and rows(db, "SELECT * FROM track_log") == []
    assert response.json()["task"]["title"] == "Read Genesis 1"


def test_bible_last_chapter_moves_to_the_next_book_and_its_overview(db, clock):
    track_id = make_bible(("Jude", "Obadiah", "Ruth"))
    main, overview = bible_tasks(db, track_id)
    complete(overview)                       # Jude's overview watched
    assert today_task(overview)["status"] == "done"          # still shown the day it was done
    complete(main)                           # Jude has one chapter
    at(clock, "2026-11-26T17:00:00")
    assert today_task(main)["title"] == "Read Obadiah 1"
    assert today_task(overview)["title"] == "Watch BibleProject overview: Obadiah"
    # The overview carries over until it is done.
    complete(main, "2026-11-26")
    at(clock, "2026-11-27T17:00:00")
    assert today_task(main)["title"] == "Read Ruth 1"
    # Entering the next book first replaces it.
    assert today_task(overview)["title"] == "Watch BibleProject overview: Ruth"
    ids = [t["id"] for t in database.tasks_for_day("2026-11-27", "2026-11-27")]
    assert overview in ids


def test_a_done_overview_hides_the_next_day(db, clock):
    track_id = make_bible(("Genesis",))
    main, overview = bible_tasks(db, track_id)
    complete(overview)
    assert overview in [t["id"] for t in database.tasks_for_day(DAY, DAY)]
    at(clock, "2026-11-26T17:00:00")
    assert overview not in [t["id"] for t in database.tasks_for_day("2026-11-26", "2026-11-26")]
    assert overview not in [r[0] for r in database.tasks_today()]
    assert main in [r[0] for r in database.tasks_today()]


def _to_last_chapter(db, track_id):
    """Point the track at the last chapter of the cycle's last book."""
    last = rows(db, "SELECT book FROM bible_order WHERE cycle = 1 AND position = 65")[0]["book"]
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE tracks SET state = ? WHERE id = ?",
                     (json.dumps({"cycle": 1, "position": 65, "chapter": bible.CHAPTERS[last],
                                  "overview_book": None}), track_id))


def test_bible_rolls_to_cycle_two_with_a_full_reshuffle_and_reopen_restores_cycle_one(db, client):
    track_id = make_bible(("Genesis",))
    main, _ = bible_tasks(db, track_id)
    _to_last_chapter(db, track_id)
    before = rows(db, "SELECT * FROM bible_order ORDER BY cycle, position")
    log = complete(main)
    cycle2 = [r["book"] for r in rows(db, "SELECT book FROM bible_order WHERE cycle = 2 ORDER BY position")]
    assert sorted(cycle2) == sorted(bible.ROTATION)
    state = state_of(db, track_id)
    assert (state["cycle"], state["position"], state["chapter"], state["overview_book"]) == (2, 1, 1, cycle2[0])
    assert log["track_note"] == f"That finishes the whole rotation. Cycle 2 starts tomorrow with {cycle2[0]}."
    assert "cycle 2" in tracks.describe("cycle")
    assert client.post(f"/tasks/{main}/reopen", json={"day": DAY}).status_code == 200
    assert rows(db, "SELECT * FROM bible_order ORDER BY cycle, position") == before
    assert state_of(db, track_id)["cycle"] == 1


def test_reopen_after_a_later_change_is_409_changed_since(db, client):
    track_id = make_bible(("Genesis",))
    main, _ = bible_tasks(db, track_id)
    client.post(f"/tasks/{main}/complete", json={"day": DAY})
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE tracks SET state = ? WHERE id = ?",
                     (json.dumps({"cycle": 1, "position": 1, "chapter": 9, "overview_book": None}), track_id))
    response = client.post(f"/tasks/{main}/reopen", json={"day": DAY})
    assert response.status_code == 409 and response.json()["code"] == "changed_since"
    assert "changed since you checked it off" in response.json()["detail"]
    assert database.task_completed_on(main, DAY)


def test_reopen_has_no_thirty_minute_limit_on_the_same_day(db, client, clock):
    track_id = make_bible(("Genesis",))
    main, _ = bible_tasks(db, track_id)
    client.post(f"/tasks/{main}/complete", json={"day": DAY})
    at(clock, "2026-11-26T03:00:00")        # 10 p.m. the same task day
    assert client.post(f"/tasks/{main}/reopen", json={"day": DAY}).status_code == 200
    assert state_of(db, track_id)["chapter"] == 1


# ── Stale assignment ──

def test_a_tap_on_a_track_with_no_assignment_left_completes_nothing(db, client, clock):
    (book_a,), track_id = make_books({"title": "Book A", "status": "reading"})
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE books SET chapter_count = 1")
    [task] = track_tasks(db, track_id)
    assert client.post(f"/tasks/{task['id']}/complete", json={"day": DAY}).status_code == 200
    at(clock, "2026-11-26T17:00:00")
    for body in ({"day": "2026-11-26", "assignment": f"book:{book_a}:ch1"}, {"day": "2026-11-26"}):
        response = client.post(f"/tasks/{task['id']}/complete", json=body)
        assert response.status_code == 409 and response.json()["code"] == "assignment_changed"
    assert not rows(db, "SELECT 1 FROM task_completions WHERE date = '2026-11-26'")


def test_an_old_assignment_is_409_and_nothing_changes_and_a_missing_one_acts(db, client):
    track_id = make_bible(("Genesis",))
    main, _ = bible_tasks(db, track_id)
    stale = client.post(f"/tasks/{main}/complete", json={"day": DAY, "assignment": "bible:c1:Genesis:7"})
    assert stale.status_code == 409 and stale.json()["code"] == "assignment_changed"
    assert stale.json()["task"]["assignment"] == "bible:c1:Genesis:1"
    assert not database.task_completed_on(main, DAY) and state_of(db, track_id)["chapter"] == 1
    current = client.post(f"/tasks/{main}/complete", json={"day": DAY, "assignment": "bible:c1:Genesis:1"})
    assert current.status_code == 200 and current.json()["change_id"]
    client.post(f"/tasks/{main}/reopen", json={"day": DAY})
    missing = client.post(f"/tasks/{main}/complete", json={"day": DAY})
    assert missing.status_code == 200 and state_of(db, track_id)["chapter"] == 2


def test_track_tasks_refuse_title_repeat_and_delete_but_weekdays_edit_the_track(db, client):
    track_id = make("simple", name="Podcast C", title="Listen to Podcast C")
    [task] = track_tasks(db, track_id)
    assert client.patch(f"/tasks/{task['id']}", json={"title": "x"}).json()["code"] == "track_task"
    assert client.patch(f"/tasks/{task['id']}", json={"repeat": False}).json()["code"] == "track_task"
    assert client.delete(f"/tasks/{task['id']}").json()["code"] == "track_task"
    response = client.patch(f"/tasks/{task['id']}", json={"weekdays": [2]})
    assert response.status_code == 200 and response.json()["task"]["weekdays"] == [2]
    assert rows(db, "SELECT weekdays FROM tracks")[0]["weekdays"] == "2"
    assert client.post(f"/tasks/changes/{response.json()['change_id']}/undo").status_code == 200
    assert rows(db, "SELECT weekdays FROM tracks")[0]["weekdays"] is None
    assert track_tasks(db, track_id)[0]["weekdays"] is None


# ── Main book ──

def chapter_pages(book_id, pages):
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        for chapter, length in pages.items():
            conn.execute("INSERT INTO book_chapters (book_id, chapter, pages) VALUES (?, ?, ?)",
                         (book_id, chapter, length))


@pytest.mark.parametrize("pages, plus", [({1: 9, 2: 30}, True), ({1: 30, 2: 8}, True), ({1: 30, 2: 30}, False),
                                         ({}, False)])
def test_the_short_rule(db, pages, plus):
    (book_id,), track_id = make_books({"title": "Book A", "status": "reading"})
    chapter_pages(book_id, pages)
    [task] = track_tasks(db, track_id)
    title = today_task(task["id"])["title"]
    assert title == "Read Book A chapter 1" + (" (plus chapter 2 if you have time)" if plus else "")
    assert today_task(task["id"])["assignment"] == f"book:{book_id}:ch1"


def test_no_plus_on_the_last_known_chapter(db):
    (book_id,), track_id = make_books({"title": "Book A", "status": "reading", "current_chapter": 3})
    chapter_pages(book_id, {3: 5})
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE books SET chapter_count = 3")
    [task] = track_tasks(db, track_id)
    assert today_task(task["id"])["title"] == "Read Book A chapter 3"


def test_unknown_length_asks_after_check_off_and_the_answer_feeds_the_next_title(db, clock):
    (book_id,), track_id = make_books({"title": "Book A", "status": "reading"})
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE books SET toc_asked = 1")
    [task] = track_tasks(db, track_id)
    log = complete(task["id"])
    assert log["track_note"] == "How many pages was chapter 1?"
    tracks.set_chapter_length(book_id, 2, 7)
    at(clock, "2026-11-26T17:00:00")
    assert today_task(task["id"])["title"] == "Read Book A chapter 2 (plus chapter 3 if you have time)"


def test_the_first_completion_of_a_book_asks_the_table_of_contents_once(db, clock):
    (book_id,), track_id = make_books({"title": "Book A", "status": "reading"})
    [task] = track_tasks(db, track_id)
    assert complete(task["id"])["track_note"] == tracks.TOC_QUESTION
    at(clock, "2026-11-26T17:00:00")
    assert complete(task["id"], "2026-11-26")["track_note"] == "How many pages was chapter 2?"


def test_a_partial_table_of_contents_leaves_the_count_null_and_never_finishes_early(db, clock):
    (book_id,), track_id = make_books({"title": "Book A", "status": "reading"})
    said = tracks.set_toc(book_id, {1: 1, 2: 19})
    assert said.endswith("What page does the next chapter start on, or what's the last page?")
    book = rows(db, "SELECT * FROM books")[0]
    assert book["chapter_count"] is None
    assert rows(db, "SELECT chapter, start_page, pages FROM book_chapters ORDER BY chapter") == [
        {"chapter": 1, "start_page": 1, "pages": 18}, {"chapter": 2, "start_page": 19, "pages": None}]
    [task] = track_tasks(db, track_id)
    for n, day in enumerate(("2026-11-25", "2026-11-26", "2026-11-27")):
        at(clock, f"{day}T17:00:00")
        complete(task["id"], day)
    assert rows(db, "SELECT status, current_chapter FROM books")[0] == {"status": "reading", "current_chapter": 4}


def test_start_pages_must_increase(db):
    (book_id,), _ = make_books({"title": "Book A", "status": "reading"})
    tracks.set_toc(book_id, {1: 1, 2: 19})
    before = rows(db, "SELECT * FROM book_chapters")
    with pytest.raises(tracks.TrackRefused) as refused:
        tracks.set_toc(book_id, {3: 10})
    assert refused.value.said.startswith("Nothing was changed. Chapter 3 starts on page 10")
    assert rows(db, "SELECT * FROM book_chapters") == before


def test_the_last_page_sets_the_count_and_the_last_chapter_finishes_and_starts_the_next(db, client):
    (book_a, book_b), track_id = make_books({"title": "Book A", "status": "reading", "current_chapter": 2},
                                           {"title": "Book B", "status": "queued", "position": 1})
    said = tracks.set_toc(book_a, {1: 1, 2: 19}, last_page=40)
    assert said.endswith("Book A has 2 chapters.")
    assert rows(db, "SELECT pages FROM book_chapters WHERE chapter = 2")[0]["pages"] == 22
    [task] = track_tasks(db, track_id)
    response = client.post(f"/tasks/{task['id']}/complete", json={"day": DAY})
    assert response.status_code == 200
    books = {b["title"]: b for b in rows(db, "SELECT * FROM books")}
    assert (books["Book A"]["status"], books["Book A"]["finished_on"]) == ("finished", DAY)
    assert (books["Book B"]["status"], books["Book B"]["current_chapter"]) == ("reading", 1)
    # Reopen restores both books.
    assert client.post(f"/tasks/{task['id']}/reopen", json={"day": DAY}).status_code == 200
    books = {b["title"]: b for b in rows(db, "SELECT * FROM books")}
    assert (books["Book A"]["status"], books["Book A"]["current_chapter"]) == ("reading", 2)
    assert books["Book B"]["status"] == "queued" and books["Book B"]["started_on"] is None


def test_correcting_a_start_page_keeps_the_known_last_chapter_length(db):
    (book_id,), _ = make_books({"title": "Book A", "status": "reading"})
    tracks.set_toc(book_id, {1: 1, 2: 19, 3: 30}, last_page=40)
    tracks.set_toc(book_id, {1: 2})
    assert rows(db, "SELECT chapter, start_page, pages FROM book_chapters ORDER BY chapter") == [
        {"chapter": 1, "start_page": 2, "pages": 17}, {"chapter": 2, "start_page": 19, "pages": 11},
        {"chapter": 3, "start_page": 30, "pages": 11}]
    tracks.set_toc(book_id, {3: 32})
    assert rows(db, "SELECT pages FROM book_chapters WHERE chapter = 3")[0]["pages"] == 9


def test_an_empty_queue_asks_about_a_recommendation_and_the_track_shows_no_task(db, clock):
    (book_a,), track_id = make_books({"title": "Book A", "status": "reading"})
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE books SET chapter_count = 1")
    [task] = track_tasks(db, track_id)
    log = complete(task["id"])
    assert log["track_note"] == "That finishes Book A. Want a recommendation for your next book?"
    at(clock, "2026-11-26T17:00:00")
    assert task["id"] not in [r[0] for r in database.tasks_today()]
    assert task["id"] not in [t["id"] for t in tasks_view.overview()["days"][0]["tasks"]]


def test_read_both_advances_one_more_and_reopen_takes_both_back(db, client):
    (book_a,), track_id = make_books({"title": "Book A", "status": "reading"})
    [task] = track_tasks(db, track_id)
    with pytest.raises(tracks.TrackRefused):
        tracks.read_extra(DAY)
    client.post(f"/tasks/{task['id']}/complete", json={"day": DAY})
    said = tracks.read_extra(DAY)
    assert said.startswith("Nice. Chapter 2 of Book A counts too.")
    assert rows(db, "SELECT current_chapter FROM books")[0]["current_chapter"] == 3
    assert [r["item"] for r in rows(db, "SELECT item FROM track_log ORDER BY id")] == [1, 2]
    assert client.post(f"/tasks/{task['id']}/reopen", json={"day": DAY}).status_code == 200
    assert rows(db, "SELECT current_chapter FROM books")[0]["current_chapter"] == 1
    assert rows(db, "SELECT * FROM track_log") == []


def test_read_both_counts_one_extra_chapter_and_only_the_one_after_todays(db, client):
    (book_a,), track_id = make_books({"title": "Book A", "status": "reading"})
    [task] = track_tasks(db, track_id)
    client.post(f"/tasks/{task['id']}/complete", json={"day": DAY})
    tracks.read_extra(DAY)
    with pytest.raises(tracks.TrackRefused):          # a repeat of the message
        tracks.read_extra(DAY)
    assert rows(db, "SELECT current_chapter FROM books")[0]["current_chapter"] == 3
    assert [r["item"] for r in rows(db, "SELECT item FROM track_log ORDER BY id")] == [1, 2]


def test_read_both_refuses_when_the_place_moved_since_todays_chapter(db, client):
    (book_a,), track_id = make_books({"title": "Book A", "status": "reading"})
    [task] = track_tasks(db, track_id)
    client.post(f"/tasks/{task['id']}/complete", json={"day": DAY})
    tracks.set_chapter(book_a, 5)
    with pytest.raises(tracks.TrackRefused):
        tracks.read_extra(DAY)
    assert rows(db, "SELECT current_chapter FROM books")[0]["current_chapter"] == 5
    assert len(rows(db, "SELECT * FROM track_log")) == 1


def test_set_chapter_range_and_undo(db):
    (book_a,), _ = make_books({"title": "Book A", "status": "reading"})
    with pytest.raises(tracks.TrackRefused):
        tracks.set_chapter(book_a, 201)
    assert tracks.set_chapter(book_a, 4) == "You're on chapter 4 of Book A."
    task_changes.undo()
    assert rows(db, "SELECT current_chapter FROM books")[0]["current_chapter"] == 1
    assert tracks.describe("chapter") == "You're on chapter 1 of Book A."


def test_reorder_reads_back_the_new_order(db):
    _, _ = make_books({"title": "Book A", "status": "reading"},
                      {"title": "Book B", "status": "queued", "position": 1},
                      {"title": "Book C", "status": "queued", "position": 2},
                      {"title": "Book D", "status": "queued", "position": 3})
    ids = {b["title"]: b["id"] for b in rows(db, "SELECT * FROM books")}
    assert tracks.reorder(ids["Book D"]) == "Your queue is now: Book D, Book B, Book C."
    assert tracks.reorder(ids["Book B"], ids["Book C"]) == "Your queue is now: Book D, Book C, Book B."
    with pytest.raises(tracks.TrackRefused):
        tracks.reorder(ids["Book A"])
    assert tracks.describe("queue").startswith("Your queue: Book D, Book C, Book B.")


def test_adding_to_an_empty_queue_starts_reading_and_asks_the_contents(db):
    _, _ = make_books(track=True)
    said = tracks.add_to_queue("Book A")
    assert said == f"Added Book A. You're reading it now, starting at chapter 1. {tracks.TOC_QUESTION}"
    assert rows(db, "SELECT status, toc_asked FROM books")[0] == {"status": "reading", "toc_asked": 1}
    assert tracks.add_to_queue("Book B") == "Added Book B to your reading list."


# ── Passive book ──

def test_passive_book_read_chapter_set_chapter_and_finish(db):
    with tracks.creating() as (conn, change):
        book = tracks.insert_book(conn, change, title="Book C", role="passive", status="reading")
        tracks.insert_track(conn, change, kind="passive", name="passive book", title="Passive book", roles=())
    assert rows(db, "SELECT * FROM tasks") == []
    assert tracks.read_chapter(book, 3) == "Got it. Next up in Book C is chapter 4."
    assert tracks.set_chapter(book, 6) == "You're on chapter 6 of Book C."
    assert tracks.finish_book(book) == "That finishes Book C. It's on your read list."
    assert "Book C (November 25, 2026)" in tracks.describe("read_list")
    task_changes.undo()
    assert rows(db, "SELECT status FROM books")[0]["status"] == "reading"


def test_shelf_reads_main_queue_and_passive(db):
    make_books({"title": "Book A", "status": "reading"}, {"title": "Book B", "status": "queued", "position": 1},
               {"title": "Book C", "role": "passive", "status": "reading"})
    assert tracks.describe("shelf") == ("You're reading Book A, chapter 1. Up next: Book B. "
                                        "On the side: Book C, chapter 1.")


# ── Read history ──

def test_read_list_is_newest_first_with_before_miles_last_and_no_skimmed_or_bible(db):
    make_bible(("Genesis",))
    with tracks.creating() as (conn, change):
        for title, day, skimmed in (("Book A", "2026-10-01", 0), ("Book B", None, 0), ("Book C", "2026-11-01", 0),
                                    ("Book D", "2026-11-10", 1)):
            book = tracks.insert_book(conn, change, title=title, status="finished")
            conn.execute("UPDATE books SET finished_on = ?, skimmed = ? WHERE id = ?", (day, skimmed, book))
    said = tracks.describe("read_list")
    assert said == ("Books you've read: Book C (November 1, 2026); Book A (October 1, 2026); "
                    "Book B (before MILES).")
    assert "Genesis" not in said


def test_skimmed_and_add_read_are_undoable(db):
    with tracks.creating() as (conn, change):
        book = tracks.insert_book(conn, change, title="Book A", status="finished")
    assert tracks.mark_skimmed(book) == "Marked Book A as skimmed. It's off your read list."
    assert tracks.describe("read_list") == "You haven't finished a book yet."
    task_changes.undo()
    assert tracks.add_read("Book B") == "Added Book B to the books you've read."
    assert rows(db, "SELECT title, status, finished_on FROM books WHERE title = 'Book B'") == [
        {"title": "Book B", "status": "finished", "finished_on": None}]


# ── Editing tracks ──

def test_a_swap_regenerates_todays_title_and_clears_the_item(db):
    track_id = make("series", name="science", title="Show A", season=2, item=5, item_label="episode")
    [task] = track_tasks(db, track_id)
    assert today_task(task["id"])["title"] == "Show A season 2 episode 5"
    said = tracks.swap(track_id, "Show B")
    assert said == "Switched science to Show B. Today's title is Show B."
    assert today_task(task["id"])["title"] == "Show B"          # series with no item titles cleanly
    assert today_task(task["id"])["assignment"].startswith(f"series:{track_id}:h-")
    assert track_tasks(db, track_id)[0]["text"] == "Show B"


def test_a_swap_takes_the_item_from_the_words_and_renames_a_track_named_for_its_show(db):
    track_id = make("simple", name="Show C", title="Show C")
    tracks.swap(track_id, "Show D", item=1, item_label="episode")
    track = rows(db, "SELECT * FROM tracks")[0]
    assert (track["name"], track["kind"], track["item"]) == ("Show D", "series", 1)


def test_a_swap_when_todays_is_done_says_so(db):
    track_id = make("series", name="science", title="Show A", item=1, item_label="episode", weekdays=[3, 5])
    [task] = track_tasks(db, track_id)
    complete(task["id"])
    said = tracks.swap(track_id, "Show B")
    assert said == "Switched science to Show B. Today's is already done; it shows from Friday."
    assert today_task(task["id"])["title"] == "Show A episode 1"


def test_built_in_tracks_cannot_be_swapped(db):
    track_id = make("proverbs", name="proverbs", title="Proverbs")
    with pytest.raises(tracks.TrackRefused) as refused:
        tracks.swap(track_id, "Psalms")
    assert "isn't supported" in refused.value.said


def test_set_item_and_series_advance(db, clock):
    track_id = make("series", name="Show C", title="Show C", item=1, item_label="episode")
    [task] = track_tasks(db, track_id)
    assert tracks.set_item(track_id, item=3, season=5, item_label="episode") == "Show C is now on season 5 episode 3."
    assert today_task(task["id"])["title"] == "Show C season 5 episode 3"
    assert today_task(task["id"])["assignment"].startswith(f"series:{track_id}:s5e3:h-")
    complete(task["id"])
    at(clock, "2026-11-26T17:00:00")
    assert today_task(task["id"])["title"] == "Show C season 5 episode 4"


def test_a_tuesday_track_shows_only_on_tuesdays(db, clock):
    tracks.add_track(name="Show E", title="Show E", kind="simple", weekdays=[2])
    at(clock, "2026-12-01T17:00:00")             # a Tuesday
    assert [r[1] for r in database.tasks_today()] == ["Show E"]
    at(clock, "2026-12-02T17:00:00")
    # Wednesday: Tuesday's slot was missed, so it stays for the grace (Amendment 2).
    assert [r[1] for r in database.tasks_today()] == ["Show E"]
    at(clock, "2026-12-05T17:00:00")             # Saturday: the grace (three days) is over
    assert database.tasks_today() == []


def test_remove_a_track_then_undo_brings_it_back(db):
    track_id = make("simple", name="Podcast C", title="Listen to Podcast C")
    assert tracks.remove_track(track_id) == "Removed the Podcast C track. Its history is kept."
    assert database.tasks_today() == []
    task_changes.undo()
    assert [r[1] for r in database.tasks_today()] == ["Listen to Podcast C"]


def test_undo_of_a_remove_after_a_same_name_track_was_added_refuses(db):
    track_id = make("simple", name="Podcast C", title="Listen to Podcast C")
    tracks.remove_track(track_id)
    removed = rows(db, "SELECT id FROM task_changes ORDER BY id DESC LIMIT 1")[0]["id"]
    tracks.add_track(name="Podcast C", title="Listen to Podcast C", kind="simple")
    with pytest.raises(task_changes.UndoRefused) as refused:
        task_changes.undo(removed, newest_only=False)
    assert refused.value.code == "changed_since"
    assert len(rows(db, "SELECT * FROM tracks WHERE archived_at IS NULL")) == 1


def test_a_track_task_matches_by_its_computed_title(db):
    make_bible(("Genesis",))
    titles = [t["text"] for t in database.task_candidates(DAY)]
    assert titles == ["Read Genesis 1", "Watch BibleProject overview: Genesis"]


# ── Links on Task ──

@pytest.mark.parametrize("app, link", [
    ("kindle", {"url": "kindle://", "kind": "app", "label": "Open Kindle"}),
    ("books", {"url": "ibooks://", "kind": "app", "label": "Open Books"}),
    ("libby", {"url": "libby://", "kind": "app", "label": "Open Libby"}),
    ("physical", None), (None, None)])
def test_the_book_task_link_follows_the_reading_books_app(db, app, link):
    _, track_id = make_books({"title": "Book A", "status": "reading", "app": app})
    [task] = track_tasks(db, track_id)
    assert today_task(task["id"])["link"] == link


def test_an_ordinary_task_has_a_null_link_and_a_track_task_its_track_link(db):
    task_id = database.add_task("Task D", scheduled_for=DAY)
    assert today_task(task_id)["link"] is None and today_task(task_id)["track"] is None
    track_id = make("simple", name="Podcast C", title="Listen to Podcast C",
                    link="https://podcasts.apple.com/us/podcast/fake/id1", link_kind="apple_podcasts")
    [task] = track_tasks(db, track_id)
    assert today_task(task["id"])["link"] == {"url": "https://podcasts.apple.com/us/podcast/fake/id1",
                                              "kind": "apple_podcasts", "label": "Open in Apple Podcasts"}


def test_set_app_is_undoable(db):
    (book,), _ = make_books({"title": "Book A", "status": "reading"})
    assert tracks.set_app(book, "kindle") == "Got it: Book A is in Kindle."
    assert tracks.set_app(book, "physical") == "Got it: you have a physical copy of Book A."
    task_changes.undo()
    assert rows(db, "SELECT app FROM books")[0]["app"] == "kindle"


# ── Follow the latest episode ──

PLAYLIST = "https://www.youtube.com/playlist?list=PLfakeplaylist01"


def feed(*entries):
    body = ['<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom" '
            'xmlns:yt="http://www.youtube.com/xml/schemas/2015">']
    for video, title, published in entries:
        body.append(f"<entry><yt:videoId>{video}</yt:videoId><title>{title}</title>"
                    f"<published>{published}</published></entry>")
    return "".join(body) + "</feed>"


@pytest.fixture
def fake_feed(monkeypatch):
    state = {"status": 200, "body": feed(), "calls": 0, "fail": False}

    def fetch(url, timeout):
        assert "feeds/videos.xml" in url and timeout == 5
        state["calls"] += 1
        if state["fail"]:
            raise media_links.FetchFailed("timeout")
        return state["status"], state["body"]
    monkeypatch.setattr(media_links, "FETCH", fetch)
    monkeypatch.setattr(media_links, "clock", lambda: state.get("t", 0))
    return state


def followed(db):
    track_id = make("simple", name="Show B", title="Watch Show B", link=PLAYLIST, link_kind="youtube",
                    follow="latest")
    return track_id, track_tasks(db, track_id)[0]["id"]


def test_the_newest_unlogged_entry_is_linked_then_the_next_week_one(db, clock, fake_feed):
    fake_feed["body"] = feed(("vidfake0001", "Episode 1", "2026-11-19T12:00:00Z"),
                             ("vidfake0002", "Episode 2 " + "x" * 80, "2026-11-26T12:00:00Z"))
    track_id, task = followed(db)
    link = today_task(task)["link"]
    assert link["url"] == "https://www.youtube.com/watch?v=vidfake0002" and len(link["label"]) == 60
    assert today_task(task)["title"] == "Watch Show B"
    complete(task)
    assert rows(db, "SELECT label FROM track_log")[0]["label"] == "vidfake0002"
    at(clock, "2026-12-02T17:00:00")
    fake_feed["t"] = 7200
    fake_feed["body"] = feed(("vidfake0002", "Episode 2", "2026-11-26T12:00:00Z"),
                             ("vidfake0003", "Episode 3", "2026-12-03T12:00:00Z"))
    assert today_task(task)["link"]["url"] == "https://www.youtube.com/watch?v=vidfake0003"


def test_a_followed_task_logs_the_video_shown_not_the_newest_at_completion(db, client, fake_feed):
    fake_feed["body"] = feed(("vidfake0001", "Episode 1", "2026-11-19T12:00:00Z"))
    track_id, task = followed(db)
    shown = today_task(task)["assignment"]
    assert shown.endswith(":v-vidfake0001")
    fake_feed["t"] = 7200
    fake_feed["body"] = feed(("vidfake0001", "Episode 1", "2026-11-19T12:00:00Z"),
                             ("vidfake0002", "Episode 2", "2026-11-25T12:00:00Z"))
    stale = client.post(f"/tasks/{task}/complete", json={"day": DAY, "assignment": shown})
    assert stale.status_code == 409 and stale.json()["code"] == "assignment_changed"
    assert rows(db, "SELECT * FROM track_log") == []
    fresh = today_task(task)["assignment"]
    assert fresh.endswith(":v-vidfake0002")
    assert client.post(f"/tasks/{task}/complete", json={"day": DAY, "assignment": fresh}).status_code == 200
    assert rows(db, "SELECT label FROM track_log")[0]["label"] == "vidfake0002"


def test_no_feed_is_fetched_while_the_writer_slot_is_held(db, client, fake_feed, monkeypatch):
    fake_feed["body"] = feed(("vidfake0001", "Episode 1", "2026-11-19T12:00:00Z"))
    track_id, task = followed(db)
    shown = today_task(task)["assignment"]
    real_fetch, real_entries, held, armed = media_links.FETCH, media_links.feed_entries, [], [True]

    def fetch(url, timeout):
        probe = sqlite3.connect(db.DB_PATH, timeout=0)
        try:
            probe.execute("BEGIN IMMEDIATE")
            probe.rollback()
        except sqlite3.OperationalError:
            held.append(url)              # a network read inside the writer transaction
        finally:
            probe.close()
        return real_fetch(url, timeout)

    def entries_then_relink(playlist):
        found = real_entries(playlist)
        if armed and armed.pop():
            # The playlist changes after the read before the transaction.
            with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
                conn.execute("UPDATE tracks SET link = ? WHERE id = ?",
                             ("https://www.youtube.com/playlist?list=PLfakeplaylist02", track_id))
        return found
    monkeypatch.setattr(media_links, "FETCH", fetch)
    monkeypatch.setattr(media_links, "feed_entries", entries_then_relink)
    stale = client.post(f"/tasks/{task}/complete", json={"day": DAY, "assignment": shown})
    assert held == []
    assert stale.status_code == 409 and stale.json()["code"] == "assignment_changed"
    assert rows(db, "SELECT * FROM track_log") == []


def test_a_done_day_is_read_by_what_was_logged_not_by_the_tracks_settings_now(db, fake_feed):
    fake_feed["fail"] = True             # no episode to name: the slot title is logged
    track_id = make("simple", name="slot", title="Science", link=PLAYLIST, link_kind="youtube", follow="latest")
    [task] = track_tasks(db, track_id)
    shown = today_task(task["id"])["assignment"]
    complete(task["id"])
    assert rows(db, "SELECT label, label_kind FROM track_log") == [{"label": "Science", "label_kind": None}]
    tracks.swap(track_id, "Physics")
    # Following comes back on another playlist: the logged title must stay a
    # title, never be read as the video id "Science".
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE tracks SET link = ?, link_kind = 'youtube', follow = 'latest' WHERE id = ?",
                     (PLAYLIST, track_id))
    done = today_task(task["id"])
    assert done["assignment"] == shown and not done["assignment"].endswith(":v-Science")
    assert "watch?v=Science" not in json.dumps(done["link"])


def test_a_logged_video_id_is_never_shown_as_a_title_after_following_stops(db, fake_feed):
    fake_feed["body"] = feed(("vidfake0001", "Episode 1", "2026-11-19T12:00:00Z"))
    track_id, task = followed(db)
    shown = today_task(task)["assignment"]
    complete(task)
    assert rows(db, "SELECT label, label_kind FROM track_log") == [{"label": "vidfake0001", "label_kind": "video"}]
    tracks.set_follow(track_id, False)
    done = today_task(task)
    assert done["assignment"] == shown and done["title"] != "vidfake0001"


def test_a_swapped_simple_track_refuses_a_tap_on_the_old_show(db, client):
    track_id = make("simple", name="slot", title="Show A")
    [task] = track_tasks(db, track_id)
    old = today_task(task["id"])["assignment"]
    tracks.swap(track_id, "Show B")
    new = today_task(task["id"])["assignment"]
    assert new != old
    stale = client.post(f"/tasks/{task['id']}/complete", json={"day": DAY, "assignment": old})
    assert stale.status_code == 409 and stale.json()["code"] == "assignment_changed"
    assert rows(db, "SELECT * FROM track_log") == []
    assert client.post(f"/tasks/{task['id']}/complete", json={"day": DAY, "assignment": new}).status_code == 200
    assert rows(db, "SELECT label FROM track_log")[0]["label"] == "Show B"
    assert today_task(task["id"])["assignment"] == new   # the completed one is kept in history


def test_no_newer_entry_falls_back_to_the_playlist(db, fake_feed):
    fake_feed["body"] = feed(("vidfake0001", "Episode 1", "2026-11-19T12:00:00Z"))
    track_id, task = followed(db)
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("INSERT INTO track_log (day, track_id, label, at) VALUES ('2026-11-19', ?, 'vidfake0001', 't')",
                     (track_id,))
    assert today_task(task)["link"] == {"url": PLAYLIST, "kind": "youtube", "label": "Latest episode not out yet"}


@pytest.mark.parametrize("how", ["timeout", "404", "malformed"])
def test_a_failed_feed_falls_back_with_couldnt_check(db, fake_feed, how):
    if how == "timeout":
        fake_feed["fail"] = True
    elif how == "404":
        fake_feed["status"] = 404
    else:
        fake_feed["body"] = "<feed><entry>"
    _, task = followed(db)
    assert today_task(task)["link"] == {"url": PLAYLIST, "kind": "youtube",
                                        "label": "Couldn't check for a new episode"}


def test_the_cache_stops_a_second_fetch_within_the_hour(db, fake_feed):
    fake_feed["body"] = feed(("vidfake0001", "Episode 1", "2026-11-19T12:00:00Z"))
    _, task = followed(db)
    today_task(task)
    fake_feed["t"] = 3599
    today_task(task)
    assert fake_feed["calls"] == 1
    fake_feed["t"] = 3600
    today_task(task)
    assert fake_feed["calls"] == 2


def test_whats_the_latest_reads_the_newest_title_and_date(db, fake_feed):
    fake_feed["body"] = feed(("vidfake0001", "Episode 1", "2026-11-19T12:00:00Z"))
    followed(db)
    assert tracks.describe("latest", "Show B") == "The latest Show B is Episode 1, posted November 19."


def test_follow_needs_a_playlist_and_stop_following_is_undoable(db, fake_feed):
    plain = make("simple", name="Podcast C", title="Listen to Podcast C")
    with pytest.raises(tracks.TrackRefused):
        tracks.set_follow(plain, True)
    track_id = make("simple", name="Show B", title="Watch Show B", link=PLAYLIST, link_kind="youtube")
    assert tracks.set_follow(track_id, True).startswith("Following the latest episode of Show B.")
    assert tracks.set_follow(track_id, False).startswith("Stopped following Show B.")
    task_changes.undo()
    assert rows(db, "SELECT follow FROM tracks WHERE id = ?", track_id)[0]["follow"] == "latest"


# ── Categories and weights ──

def categories(*specs):
    with tracks.creating() as (conn, change):
        ids = []
        for position, (name, weight) in enumerate(specs, start=1):
            cursor = conn.execute("INSERT INTO book_categories (name, position, weight) VALUES (?, ?, ?)",
                                  (name, position, weight))
            change.inserted("book_categories", {"id": cursor.lastrowid})
            ids.append(cursor.lastrowid)
    return ids


def read_in(category_id, finished_on, title="Book R", skimmed=0):
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("INSERT INTO books (title, role, status, finished_on, category_id, skimmed) "
                     "VALUES (?, 'main', 'finished', ?, ?, ?)", (title, finished_on, category_id, skimmed))


def ranking():
    with tracks._reader() as conn:
        return [c["name"] for c in tracks.category_ranking(conn)]


def test_never_read_categories_rank_first_with_ties_by_position(db):
    a, b, c = categories(("History", 1), ("Science", 1), ("Fiction", 1))
    read_in(a, "2020-01-01")
    assert ranking() == ["Science", "Fiction", "History"]


def test_the_oldest_last_read_is_chosen_and_before_miles_ranks_oldest(db):
    a, b, c = categories(("History", 1), ("Science", 1), ("Fiction", 1))
    read_in(a, "2026-11-01")
    read_in(b, "2026-06-01")
    read_in(c, None)
    assert ranking() == ["Fiction", "Science", "History"]


def test_skimmed_books_do_not_count_as_read(db):
    a, b = categories(("History", 1), ("Science", 1))
    read_in(a, "2026-11-01", skimmed=1)
    read_in(b, "2026-11-01")
    assert ranking() == ["History", "Science"]


def test_weights(db):
    a, b = categories(("History", 1), ("Science", 2))
    read_in(a, "2026-11-15")                  # 10 days, weight 1
    read_in(b, "2026-11-15")                  # 10 days, weight 2: equal gaps, the weight wins
    assert ranking() == ["Science", "History"]
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE books SET finished_on = '2026-11-10' WHERE category_id = ?", (a,))   # 15 days x1
    assert ranking() == ["Science", "History"]          # 10 x 2 = 20 beats 15
    c, = categories(("Fiction", 0.5))
    assert ranking()[0] == "Fiction"                    # never read beats any read one
    with pytest.raises(tracks.TrackRefused):
        tracks.set_weight(a, 5)
    assert tracks.set_weight(a, 2) == "History now has weight 2."
    assert tracks.set_weight(a, 1) == "History is back to normal weight."


def test_a_category_rename_and_its_undo(db):
    tracks.add_category("History")
    [category] = rows(db, "SELECT * FROM book_categories")
    assert tracks.rename_category(category["id"], "World history") == "Renamed the History category to World history."
    task_changes.undo()
    assert rows(db, "SELECT name FROM book_categories")[0]["name"] == "History"


def test_remove_category_keeps_its_books(db):
    a, = categories(("History", 1))
    read_in(a, "2026-11-01")
    tracks.remove_category(a)
    assert ranking() == [] and rows(db, "SELECT category_id FROM books")[0]["category_id"] == a
