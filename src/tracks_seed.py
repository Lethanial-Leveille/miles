"""The one time seed of his tracks, books and reading memories, and the
rollback pause (contract: Seed and Rollback).

    scripts/seed_tracks.py --file <seed.json> [--dry-run]
    scripts/seed_tracks.py --pause
    scripts/seed_tracks.py --resume

The file is private (kept outside this repo, copied to the Pi mode
600 for the run, then deleted). Nothing in it is ever printed except titles:
the reading memories are counted, never shown.

Safety:
- Runs once: the run writes a seed_runs row named by the file's "seed" in
  the same transaction, and a second run prints "Already seeded on <date>"
  and writes nothing, so later edits are never undone or duplicated.
- Within the run each item is checked against existing rows, archived ones
  included, and skipped if present.
- Everything is checked before anything is written, and the write is one
  transaction: any error writes nothing. A placeholder or empty title, a
  book with "edition_confirmed": false, an unknown category, a bad Bible
  opening, or a link that fails its check refuses the whole run, naming the
  field.
- The seed is not a change he made, so it is not in the undo log: "undo"
  can never take back the whole seed.

Seed v2 (src/seed_v2.py) extends the same file format and the same
transaction: schedule, category and intensity on items (filled in on existing
ones, never overwritten), steps, a weekly review task, pauses, the weekly
layout, lift overrides, the saved record for resuming Skill A (built from a
Hevy backup file) and memories with their own category. --key names the run.
The format is in docs/work/pause-schedules-coach-contract.md, "Build notes for
seed v2".
"""

import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing

import bible
import database
import media_links
import seed_v2
import tracks

PAUSED = "paused"


class SeedRefused(Exception):
    pass


class _NoChange:
    """Stands in for task_changes.Change: the seed is not logged for undo."""

    def inserted(self, table, key):
        pass

    def track(self, table, key):
        pass


def _placeholder(value):
    text = str(value or "").strip()
    return not text or "<" in text or ">" in text or text.casefold() == "title"


def _need_title(value, field):
    if not isinstance(value, str) or _placeholder(value):
        raise SeedRefused(f"Refused: {field} is empty or a placeholder.")
    return value.strip()


def _weekdays(value, field):
    if value is None:
        return None
    try:
        return database.weekdays_list(database.weekdays_text(value))
    except (TypeError, ValueError):
        raise SeedRefused(f"Refused: {field} must be a list of days from 1 to 7.") from None


def validate(seed):
    """Every refusal, before any write. Returns nothing; raises SeedRefused."""
    if not isinstance(seed, dict) or not isinstance(seed.get("seed"), str) or _placeholder(seed["seed"]):
        raise SeedRefused("Refused: the file needs a \"seed\" name.")
    opening = (seed.get("bible") or {}).get("opening") or []
    seen = set()
    for index, name in enumerate(opening):
        book = bible.canonical(name)
        if book is None:
            raise SeedRefused(f"Refused: bible.opening[{index}] is not a book of the Bible.")
        if book == "Proverbs":
            raise SeedRefused(f"Refused: bible.opening[{index}] is Proverbs, which has its own track.")
        if book in seen:
            raise SeedRefused(f"Refused: bible.opening[{index}] repeats {book}.")
        seen.add(book)
    for key in ("bible", "proverbs", "book_track", "passive_track"):
        if key in seed and seed[key] is not None:
            _need_title(seed[key].get("name"), f"{key}.name")
    names = []
    for index, name in enumerate(seed.get("categories") or []):
        names.append(_need_title(name, f"categories[{index}]").casefold())
    for name, weight in (seed.get("category_weights") or {}).items():
        if name.casefold() not in names:
            raise SeedRefused(f"Refused: category_weights names an unknown category, {name}.")
        if not isinstance(weight, (int, float)) or not 0.25 <= weight <= 4:
            raise SeedRefused(f"Refused: the weight of {name} must be from 0.25 to 4.")
    reading = 0
    for index, book in enumerate(seed.get("books") or []):
        title = _need_title(book.get("title"), f"books[{index}].title")
        if book.get("edition_confirmed") is False:
            raise SeedRefused(f"Refused: books[{index}].edition_confirmed is false ({title}).")
        if book.get("role", "main") not in ("main", "passive"):
            raise SeedRefused(f"Refused: books[{index}].role must be main or passive ({title}).")
        if book.get("status", "queued") not in ("queued", "reading", "finished", "on_deck"):
            raise SeedRefused(f"Refused: books[{index}].status is not one the seed can write ({title}).")
        if book.get("category") is not None and str(book["category"]).casefold() not in names:
            raise SeedRefused(f"Refused: books[{index}].category is not a known category ({title}).")
        if book.get("app") is not None and book["app"] not in ("books", "kindle", "libby", "physical"):
            raise SeedRefused(f"Refused: books[{index}].app must be books, kindle, libby or physical ({title}).")
        if book.get("role", "main") == "main" and book.get("status") == "reading":
            reading += 1
    if reading > 1:
        raise SeedRefused("Refused: more than one main book is reading.")
    for index, slot in enumerate(seed.get("slots") or []):
        name = _need_title(slot.get("name"), f"slots[{index}].name")
        _need_title(slot.get("title"), f"slots[{index}].title")
        if slot.get("kind") not in ("simple", "series"):
            raise SeedRefused(f"Refused: slots[{index}].kind must be simple or series ({name}).")
        _weekdays(slot.get("weekdays"), f"slots[{index}].weekdays")
        if slot.get("follow") not in (None, "latest"):
            raise SeedRefused(f"Refused: slots[{index}].follow must be latest or absent ({name}).")
    for index, task in enumerate(seed.get("tasks") or []):
        _need_title(task.get("title"), f"tasks[{index}].title")
        _weekdays(task.get("weekdays"), f"tasks[{index}].weekdays")
    for index, memory in enumerate(seed.get("memories") or []):
        text, category = _memory(memory)
        if not isinstance(text, str) or _placeholder(text) or text.strip() == "text":
            raise SeedRefused(f"Refused: memories[{index}] is empty or a placeholder.")
        if not isinstance(category, str) or _placeholder(category):
            raise SeedRefused(f"Refused: memories[{index}].category is empty or a placeholder.")
    seed_v2.validate(seed)


def _memory(entry):
    """(text, category) of a memory: a plain string is a reading memory (v1),
    an object may carry its own category (v2)."""
    if isinstance(entry, dict):
        return entry.get("text"), entry.get("category", "reading")
    return entry, "reading"


def check_links(seed):
    """Each slot link through the same check as one he gives in chat. A link
    that fails refuses the run, naming the slot. Returns {slot index: (url, kind)}."""
    checked = {}
    for index, slot in enumerate(seed.get("slots") or []):
        link = slot.get("link")
        if not link:
            continue
        url = link.get("url") if isinstance(link, dict) else None
        found, kind = media_links.check_link(url, [slot.get("name"), slot.get("title")])
        if found is None or (isinstance(link, dict) and link.get("kind") not in (None, kind)):
            raise SeedRefused(f"Refused: the link of slots[{index}] ({slot['name']}) failed its check.")
        if slot.get("follow") == "latest" and media_links.playlist_id(found) is None:
            raise SeedRefused(f"Refused: slots[{index}] ({slot['name']}) follows the latest episode "
                              f"without a YouTube playlist link.")
        checked[index] = (found, kind)
    return checked


def _exists(conn, sql, *args):
    return conn.execute(sql, args).fetchone() is not None


def _track_exists(conn, kind, name):
    return _exists(conn, "SELECT 1 FROM tracks WHERE kind = ? AND lower(name) = lower(?)", kind, name)


def _write(conn, seed, links, report, backups=None):
    change = _NoChange()
    today = database.task_day(database.task_clock())
    report.setdefault("fields", [])

    def note(what, title, added):
        report["added" if added else "skipped"].append(f"{what}: {title}")

    def track_note(kind, spec, added):
        note("track", spec["name"], added)
        seed_v2.track_fields(conn, kind, spec["name"], spec, report, today, added)

    categories = {}
    for name in seed.get("categories") or []:
        row = conn.execute("SELECT id FROM book_categories WHERE lower(name) = lower(?)", (name,)).fetchone()
        if row:
            categories[name.casefold()] = row[0]
            note("category", name, False)
            continue
        position = conn.execute("SELECT COALESCE(MAX(position), 0) + 1 FROM book_categories").fetchone()[0]
        weight = {k.casefold(): v for k, v in (seed.get("category_weights") or {}).items()}.get(name.casefold(), 1)
        cursor = conn.execute("INSERT INTO book_categories (name, position, weight) VALUES (?, ?, ?)",
                              (name, position, float(weight)))
        categories[name.casefold()] = cursor.lastrowid
        note("category", name, True)

    if seed.get("proverbs") is not None:
        spec = seed["proverbs"]
        added = not _track_exists(conn, "proverbs", spec["name"])
        if added:
            tracks.insert_track(conn, change, kind="proverbs", name=spec["name"], title="Proverbs",
                                weekdays=_weekdays(spec.get("weekdays"), "proverbs.weekdays"))
        track_note("proverbs", spec, added)
    if seed.get("bible") is not None:
        spec = seed["bible"]
        added = not _track_exists(conn, "bible", spec["name"])
        if added:
            if _exists(conn, "SELECT 1 FROM bible_order WHERE cycle = 1"):
                raise SeedRefused("Refused: a Bible order is already stored.")
            tracks.insert_bible(conn, change, name=spec["name"], opening=spec.get("opening") or [],
                                weekdays=_weekdays(spec.get("weekdays"), "bible.weekdays"))
        track_note("bible", spec, added)

    position = 0
    for book in seed.get("books") or []:
        role, status = book.get("role", "main"), book.get("status", "queued")
        if _exists(conn, "SELECT 1 FROM books WHERE lower(title) = lower(?) AND role = ?", book["title"], role):
            note("book", book["title"], False)
            continue
        if status == "queued":
            position += 1
        tracks.insert_book(conn, change, title=book["title"].strip(), author=book.get("author"), role=role,
                           status=status, position=position if status == "queued" else None,
                           current_chapter=book.get("current_chapter"),
                           category_id=categories.get(str(book.get("category") or "").casefold()),
                           app=book.get("app"), day=today)
        note("book", book["title"], True)

    if seed.get("book_track") is not None:
        spec = seed["book_track"]
        added = not _track_exists(conn, "book", spec["name"])
        if added:
            tracks.insert_track(conn, change, kind="book", name=spec["name"], title="Main book",
                                weekdays=_weekdays(spec.get("weekdays"), "book_track.weekdays"))
        track_note("book", spec, added)
    if seed.get("passive_track") is not None:
        spec = seed["passive_track"]
        added = not _track_exists(conn, "passive", spec["name"])
        if added:
            tracks.insert_track(conn, change, kind="passive", name=spec["name"], title="Passive book", roles=())
        note("track", spec["name"], added)

    for index, slot in enumerate(seed.get("slots") or []):
        if _track_exists(conn, slot["kind"], slot["name"]):
            track_note(slot["kind"], slot, False)
            continue
        url, kind = links.get(index, (None, None))
        tracks.insert_track(conn, change, kind=slot["kind"], name=slot["name"].strip(), title=slot["title"].strip(),
                            weekdays=_weekdays(slot.get("weekdays"), f"slots[{index}].weekdays"),
                            item=slot.get("item"), season=slot.get("season"),
                            item_label=slot.get("item_label") if slot.get("item") is not None else None,
                            link=url, link_kind=kind, follow=slot.get("follow"))
        track_note(slot["kind"], slot, True)

    existing = [row[0] for row in conn.execute("SELECT text FROM tasks WHERE track_id IS NULL")]
    for task in seed.get("tasks") or []:
        seed_v2.write_task(conn, task, existing, report, "task", today)

    seed_v2.write(conn, seed, backups or {}, report, today)

    added = skipped = 0
    for memory in seed.get("memories") or []:
        text, category = _memory(memory)
        if _exists(conn, "SELECT 1 FROM memories WHERE content = ?", text):
            skipped += 1
            continue
        # The existing pending path's row: he approves it in Nova Memories.
        conn.execute("INSERT INTO memories (content, category, source, created_at, volatile, confidence, status) "
                     "VALUES (?, ?, 'implicit', ?, 0, 'high', 'pending')",
                     (text, category, database.task_clock().isoformat()))
        added += 1
    report["memories"] = (added, skipped)


def _print(report, out):
    for line in report["added"]:
        print(f"Added {line}", file=out)
    for line in report["skipped"]:
        print(f"Skipped {line} (already there)", file=out)
    for line in report.get("fields", []):
        print(f"Field {line}", file=out)
    added, skipped = report.get("memories", (0, 0))
    print(f"Reading memories: {added} added as pending, {skipped} already there.", file=out)


_REQUIRED_TABLES = ("seed_runs", "tracks", "books", "book_chapters", "book_categories", "track_log",
                    "bible_order", "memories", "tasks")


def _schema_ready(v2=False):
    """Whether the database already has the tables the seed writes, checked
    read only: the seed never migrates (the deploy runs migrations separately).
    v2 also needs the 054 and 056 tables and the schedule, category and
    intensity columns."""
    if not os.path.exists(database.DB_PATH):
        return False
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.execute("PRAGMA query_only = ON")
        have = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not all(table in have for table in _REQUIRED_TABLES):
            return False
        if v2:
            if not all(table in have for table in seed_v2.REQUIRED["tables"]):
                return False
            for table, column in seed_v2.REQUIRED["columns"]:
                if column not in {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}:
                    return False
    return True


def seed_file(path, dry_run=False, out=sys.stdout, key=None):
    """Run the seed. Returns 0 on success (or already seeded), 1 when refused.
    It changes the database only inside its own transaction: it validates the
    input and the schema first, and never runs a migration. The input is read
    once, so a seed piped through /dev/stdin works (N6)."""
    try:
        with open(path, encoding="utf-8") as handle:
            seed = json.load(handle)
    except (OSError, ValueError):
        print("Refused: the seed file could not be read as JSON.", file=out)
        return 1
    if key is not None and isinstance(seed, dict):
        if seed.get("seed") is None:
            seed["seed"] = key
        elif seed["seed"] != key:
            print("Refused: the file's \"seed\" name is not the --key given. Nothing was written.", file=out)
            return 1
    try:
        v2 = isinstance(seed, dict) and seed_v2.uses_v2(seed)
    except (AttributeError, TypeError):
        v2 = False                    # validate names the malformed field below
    if not _schema_ready(v2):
        print("Refused: the database has not been migrated to the tracks schema. Run the migrations "
              "first. Nothing was written.", file=out)
        return 1
    try:
        validate(seed)
        with closing(sqlite3.connect(database.DB_PATH)) as conn:
            ran = conn.execute("SELECT at FROM seed_runs WHERE name = ?", (seed["seed"],)).fetchone()
        if ran:
            print(f"Already seeded on {ran[0][:10]}", file=out)
            return 0
        links = check_links(seed)
        backups = seed_v2.check_backups(seed)
        report = {"added": [], "skipped": [], "fields": []}
        with closing(sqlite3.connect(database.DB_PATH)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN IMMEDIATE")
            try:
                if conn.execute("SELECT 1 FROM seed_runs WHERE name = ?", (seed["seed"],)).fetchone():
                    raise SeedRefused("Refused: another run just seeded it.")
                _write(conn, seed, links, report, backups)
                summary = {"added": len(report["added"]), "skipped": len(report["skipped"]),
                           "fields": len(report["fields"]), "memories": list(report["memories"])}
                conn.execute("INSERT INTO seed_runs (name, at, report) VALUES (?, ?, ?)",
                             (seed["seed"], database.task_clock().isoformat(), json.dumps(summary)))
                if dry_run:
                    conn.rollback()
                else:
                    conn.commit()
            except BaseException:
                conn.rollback()
                raise
    except SeedRefused as exc:
        print(f"{exc} Nothing was written.", file=out)
        return 1
    except sqlite3.Error as exc:
        print(f"Refused: the database refused the seed ({type(exc).__name__}). Nothing was written.", file=out)
        return 1
    if dry_run:
        print("Dry run: nothing was written.", file=out)
    _print(report, out)
    return 0


def pause(out=sys.stdout):
    """Before redeploying old code: archive every track task and every task
    with weekdays, and record their ids so resume unarchives exactly those."""
    database.init_db()
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT 1 FROM seed_runs WHERE name = ?", (PAUSED,)).fetchone():
            print("Already paused. Run --resume first.", file=out)
            return 1
        stamp = database.task_clock().isoformat()
        ids = [row[0] for row in conn.execute(
            # Old code cannot read a stored schedule (every n days and n times a
            # week show nowhere on it), so every task with one goes too (054).
            "SELECT id FROM tasks WHERE archived_at IS NULL AND "
            "(track_id IS NOT NULL OR weekdays IS NOT NULL OR schedule IS NOT NULL) "
            "ORDER BY id")]
        conn.executemany("UPDATE tasks SET archived_at = ? WHERE id = ?", [(stamp, i) for i in ids])
        conn.execute("INSERT INTO seed_runs (name, at, report) VALUES (?, ?, ?)",
                     (PAUSED, stamp, json.dumps({"task_ids": ids})))
    print(f"Paused {len(ids)} tasks.", file=out)
    return 0


def resume(out=sys.stdout):
    database.init_db()
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT at, report FROM seed_runs WHERE name = ?", (PAUSED,)).fetchone()
        if row is None:
            print("Nothing is paused.", file=out)
            return 1
        stamp, ids = row[0], json.loads(row[1])["task_ids"]
        # Only the rows the pause archived, and only while still archived by it.
        restored = sum(conn.execute("UPDATE tasks SET archived_at = NULL WHERE id = ? AND archived_at = ?",
                                    (i, stamp)).rowcount for i in ids)
        conn.execute("DELETE FROM seed_runs WHERE name = ?", (PAUSED,))
    print(f"Resumed {restored} tasks.", file=out)
    return 0


def main(argv=None, out=None):
    out = out or sys.stdout
    parser = argparse.ArgumentParser(description="Seed his tracks once, or pause and resume them for a rollback.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", help="the private seed JSON")
    group.add_argument("--pause", action="store_true")
    group.add_argument("--resume", action="store_true")
    parser.add_argument("--key", help="the seed's name (tracks_v2); it must match the file's \"seed\" if it has one")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.pause:
        return pause(out)
    if args.resume:
        return resume(out)
    return seed_file(args.file, dry_run=args.dry_run, out=out, key=args.key)
