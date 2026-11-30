"""scripts/seed_tracks.py (src/tracks_seed.py): the one time seed, its
refusals, link checks, the report that prints titles only, and the rollback
pause and resume. Every value here is a fake; the real file is private."""

import io
import json
import random
import runpy
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pytest

import database
import media_links
import tasks_view
import tracks
import tracks_seed

NOON_UTC = datetime(2026, 11, 25, 17, 0, tzinfo=timezone.utc)
MEMORY = "Fake reading memory that must never be printed"


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(database, "_utc_now", lambda: NOON_UTC)
    monkeypatch.setattr(tracks, "RANDOM", random.Random(3))
    media_links._FEEDS.clear()

    def no_network(url, timeout):
        raise AssertionError("network read in a test")
    monkeypatch.setattr(media_links, "FETCH", no_network)


def sample():
    return {
        "seed": "tracks_v1",
        "bible": {"name": "bible", "weekdays": None, "opening": ["Jude", "Ruth"]},
        "proverbs": {"name": "proverbs", "weekdays": None},
        "book_track": {"name": "main book", "weekdays": None},
        "categories": ["History", "Science"],
        "category_weights": {"Science": 2},
        "books": [
            {"title": "Book A", "author": "Author A", "role": "main", "status": "reading", "current_chapter": 1,
             "category": "History", "app": "kindle"},
            {"title": "Book B", "author": None, "role": "main", "status": "queued"},
            {"title": "Book E", "author": None, "role": "main", "status": "queued", "category": "Science"},
            {"title": "Book G", "role": "main", "status": "on_deck", "category": "Science"},
            {"title": "Book C", "author": None, "role": "passive", "status": "reading", "edition_confirmed": True}],
        "passive_track": {"name": "passive book"},
        "slots": [
            {"kind": "simple", "name": "Podcast C", "title": "Listen to Podcast C", "weekdays": None},
            {"kind": "series", "name": "Show B", "title": "Show B", "season": 4, "item_label": "episode", "item": 1,
             "weekdays": [7]}],
        "tasks": [{"title": "Task D", "weekdays": None}, {"title": "Task F", "weekdays": [4]}],
        "memories": [MEMORY, "Another fake reading memory"],
    }


def write(tmp_path, seed, name="seed.json"):
    path = tmp_path / name
    path.write_text(json.dumps(seed))
    return str(path)


def run(*argv):
    out = io.StringIO()
    code = tracks_seed.main(list(argv), out=out)
    return code, out.getvalue()


def counts(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        return {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("tracks", "books", "book_categories", "tasks", "bible_order", "memories",
                              "seed_runs", "task_changes", "track_log")}


def test_a_first_run_creates_every_item(db, tmp_path):
    code, out = run("--file", write(tmp_path, sample()))
    assert code == 0, out
    assert MEMORY not in out and "Another fake" not in out
    assert "Reading memories: 2 added as pending, 0 already there." in out
    tracks_rows = {r["name"]: r for r in tracks_seed_rows(db, "SELECT * FROM tracks")}
    assert set(tracks_rows) == {"proverbs", "bible", "main book", "passive book", "Podcast C", "Show B"}
    assert tracks_rows["Show B"]["weekdays"] == "7" and tracks_rows["Show B"]["item"] == 1
    books = {r["title"]: r for r in tracks_seed_rows(db, "SELECT * FROM books")}
    assert (books["Book A"]["status"], books["Book A"]["current_chapter"], books["Book A"]["app"]) == ("reading", 1, "kindle")
    assert (books["Book B"]["position"], books["Book E"]["position"]) == (1, 2)
    assert books["Book G"]["status"] == "on_deck" and books["Book C"]["role"] == "passive"
    weights = {r["name"]: r["weight"] for r in tracks_seed_rows(db, "SELECT * FROM book_categories")}
    assert weights == {"History": 1.0, "Science": 2.0}
    order = [r["book"] for r in tracks_seed_rows(db, "SELECT book FROM bible_order ORDER BY position")]
    assert order[:2] == ["Jude", "Ruth"] and len(order) == 65
    memories = tracks_seed_rows(db, "SELECT status, category FROM memories")
    assert memories == [{"status": "pending", "category": "reading"}] * 2
    # Everything is on today's list with no setup, and the seed is not undoable.
    titles = [t["title"] for t in tasks_view.overview()["days"][0]["tasks"]]
    assert {"Proverbs 25", "Read Jude 1", "Watch BibleProject overview: Jude", "Read Book A chapter 1",
            "Listen to Podcast C", "Task D"} <= set(titles)
    assert counts(db)["task_changes"] == 0


def tracks_seed_rows(db, sql):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql)]


def test_a_second_run_writes_zero_rows(db, tmp_path):
    path = write(tmp_path, sample())
    run("--file", path)
    before = counts(db)
    code, out = run("--file", path)
    assert code == 0 and out.strip() == "Already seeded on 2026-11-25"
    assert counts(db) == before


def test_an_unmigrated_database_is_refused_and_never_migrated(db, tmp_path, monkeypatch):
    old = tmp_path / "old.db"
    with closing(sqlite3.connect(old)) as conn, conn:
        conn.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY)")
    monkeypatch.setattr(db, "DB_PATH", str(old))
    for flags in ((), ("--dry-run",)):
        code, out = run("--file", write(tmp_path, sample()), *flags)
        assert code == 1 and "has not been migrated" in out and "Nothing was written" in out
    with closing(sqlite3.connect(old)) as conn:
        assert [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")] == ["memories"]
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "missing.db"))
    assert run("--file", write(tmp_path, sample()))[0] == 1
    assert not (tmp_path / "missing.db").exists()


def test_an_invalid_seed_file_leaves_the_schema_alone_on_a_dry_run(db, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    before = counts(db)
    code, out = run("--file", str(bad), "--dry-run")
    assert code == 1 and "could not be read" in out and counts(db) == before


def test_dry_run_prints_the_report_and_writes_nothing(db, tmp_path):
    before = counts(db)
    code, out = run("--file", write(tmp_path, sample()), "--dry-run")
    assert code == 0 and "Dry run: nothing was written." in out and "Added track: Show B" in out
    assert counts(db) == before


@pytest.mark.parametrize("change, field", [
    (lambda s: s["books"][1].update(title="<title>"), "books[1].title"),
    (lambda s: s["slots"][0].update(title="title"), "slots[0].title"),
    (lambda s: s["tasks"][0].update(title=""), "tasks[0].title"),
    (lambda s: s["books"][4].update(edition_confirmed=False), "books[4].edition_confirmed"),
    (lambda s: s["books"][0].update(category="Poetry"), "books[0].category"),
    (lambda s: s["bible"].update(opening=["Book X"]), "bible.opening[0]"),
    (lambda s: s["bible"].update(opening=["Proverbs"]), "bible.opening[0]"),
    (lambda s: s["bible"].update(opening=["Ruth", "ruth"]), "bible.opening[1]"),
    (lambda s: s["memories"].append("<memory>"), "memories[2]")])
def test_a_placeholder_or_bad_field_refuses_and_names_it(db, tmp_path, change, field):
    seed = sample()
    change(seed)
    before = counts(db)
    code, out = run("--file", write(tmp_path, seed))
    assert code == 1 and field in out and "Nothing was written." in out
    assert counts(db) == before


def test_an_unknown_category_refusal_names_the_book(db, tmp_path):
    seed = sample()
    seed["books"][2]["category"] = "Poetry"
    code, out = run("--file", write(tmp_path, seed))
    assert code == 1 and "Book E" in out


def test_a_link_is_checked_through_the_fetcher_and_a_failure_names_the_slot(db, tmp_path, monkeypatch):
    seed = sample()
    seed["slots"][1]["link"] = {"url": "https://www.youtube.com/playlist?list=PLfakeshowb", "kind": "youtube"}
    seed["slots"][1]["follow"] = "latest"
    monkeypatch.setattr(media_links, "FETCH", lambda url, timeout: (400, ""))
    code, out = run("--file", write(tmp_path, seed))
    assert code == 1 and "slots[1] (Show B)" in out and counts(db)["tracks"] == 0
    monkeypatch.setattr(media_links, "FETCH", lambda url, timeout: (200, json.dumps({"title": "Show B"})))
    code, out = run("--file", write(tmp_path, seed))
    assert code == 0
    show = [r for r in tracks_seed_rows(db, "SELECT * FROM tracks") if r["name"] == "Show B"][0]
    assert (show["link"], show["link_kind"], show["follow"]) == (
        "https://www.youtube.com/playlist?list=PLfakeshowb", "youtube", "latest")


def test_a_spotify_link_refuses(db, tmp_path):
    seed = sample()
    seed["slots"][0]["link"] = {"url": "https://open.spotify.com/show/fake", "kind": "apple_podcasts"}
    code, out = run("--file", write(tmp_path, seed))
    assert code == 1 and "slots[0] (Podcast C)" in out


def test_existing_rows_are_skipped_within_the_first_run(db, tmp_path):
    database.add_task("Task D", "daily")
    with tracks.creating() as (conn, change):
        tracks.insert_track(conn, change, kind="simple", name="Podcast C", title="Listen to Podcast C")
    database.save_memory(MEMORY, category="reading", status="pending")
    code, out = run("--file", write(tmp_path, sample()))
    assert code == 0
    assert "Skipped task: Task D (already there)" in out and "Skipped track: Podcast C (already there)" in out
    assert "Reading memories: 1 added as pending, 1 already there." in out
    assert sum(1 for r in tracks_seed_rows(db, "SELECT text FROM tasks") if r["text"] == "Task D") == 1


def test_pause_then_resume_restores_exactly(db, tmp_path):
    run("--file", write(tmp_path, sample()))
    plain = database.add_task("Call the bank", scheduled_for="2026-11-25")
    archived_before = database.add_task("Old weekly", "daily", weekdays=[7])
    database.archive_task(archived_before)
    before = tracks_seed_rows(db, "SELECT id, archived_at FROM tasks ORDER BY id")
    code, out = run("--pause")
    assert code == 0
    active = {r["id"] for r in tracks_seed_rows(db, "SELECT id FROM tasks WHERE archived_at IS NULL")}
    assert active == {plain} | {r["id"] for r in tracks_seed_rows(db, "SELECT id FROM tasks WHERE text = 'Task D'")}
    assert run("--pause")[0] == 1
    code, out = run("--resume")
    assert code == 0
    assert tracks_seed_rows(db, "SELECT id, archived_at FROM tasks ORDER BY id") == before
    assert run("--resume")[0] == 1


def test_the_script_runs_as_a_file(db, tmp_path, monkeypatch, capsys):
    script = Path(__file__).resolve().parents[2] / "scripts" / "seed_tracks.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--file", write(tmp_path, sample()), "--dry-run"])
    with pytest.raises(SystemExit) as done:
        runpy.run_path(str(script), run_name="__main__")
    assert done.value.code == 0 and "Dry run" in capsys.readouterr().out


def test_the_seed_file_is_read_once_so_a_pipe_works(db, tmp_path, monkeypatch):
    import builtins
    path = write(tmp_path, sample())
    opened, real_open = [], builtins.open

    def counting_open(file, *args, **kwargs):
        if str(file) == path:
            opened.append(file)
        return real_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", counting_open)
    code, out = run("--file", path)
    assert code == 0, out
    assert len(opened) == 1      # /dev/stdin can be read only once (N6)
