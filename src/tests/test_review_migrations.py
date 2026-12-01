"""Adversarial review fixes (Nov 30 2026) that cross the undeployed
migrations 054 to 056: an undo recorded on 053 still undoes after them.
Offline, made up names."""

import sqlite3
from contextlib import closing

import pytest

import database
import task_changes


def _db_at(tmp_path, monkeypatch, version, name="at.db"):
    path = str(tmp_path / name)
    monkeypatch.setattr(database, "DB_PATH", path)
    monkeypatch.setenv("MILES_DB_PATH", path)
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= version])
        database.init_db()
    return path


def _rename_as_053_did(task_id):
    """A rename logged through the change seam on the 053 schema, as the code
    deployed now writes it: a whole row image without the newer columns."""
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        change = task_changes.Change(conn, "rename", "renaming Call Alex")
        change.track("tasks", {"id": task_id})
        conn.execute("UPDATE tasks SET text = 'Call Jordan' WHERE id = ?", (task_id,))
        return change.commit(database.task_clock())


def _task_text(task_id):
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        return conn.execute("SELECT text FROM tasks WHERE id = ?", (task_id,)).fetchone()[0]


def test_a_rename_recorded_on_053_is_undone_after_054_to_056(tmp_path, monkeypatch):
    _db_at(tmp_path, monkeypatch, 53)
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        task_id = conn.execute("INSERT INTO tasks (text, recurrence, created_at, updated_at) "
                               "VALUES ('Call Alex', 'daily', '2026-11-30T09:00:00', '2026-11-30T09:00:00')"
                               ).lastrowid
    change_id = _rename_as_053_did(task_id)
    assert change_id
    database.init_db()                                # 054 to 056 add columns to tasks
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] >= 56
    undone = task_changes.undo(change_id)
    assert undone["id"] == change_id
    assert _task_text(task_id) == "Call Alex"


def test_a_v1_seed_runs_on_schema_053(tmp_path, monkeypatch):
    # Review, Nov 30 2026: a new slot and a new ordinary task named the 054
    # columns and failed with "table tracks has no column named category".
    import io
    import random

    import media_links
    import tracks
    import tracks_seed
    from test_seed_tracks import sample, write

    monkeypatch.setattr(tracks, "RANDOM", random.Random(3))
    media_links._FEEDS.clear()
    monkeypatch.setattr(media_links, "FETCH", lambda url, timeout: (_ for _ in ()).throw(AssertionError()))
    _db_at(tmp_path, monkeypatch, 53)
    out = io.StringIO()
    code = tracks_seed.main(["--file", write(tmp_path, sample())], out=out)
    assert code == 0, out.getvalue()
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 53
        names = {row[0] for row in conn.execute("SELECT name FROM tracks")}
        texts = {row[0] for row in conn.execute("SELECT text FROM tasks")}
    assert {"Podcast C", "Show B"} <= names and {"Task D", "Task F"} <= texts


def test_a_legacy_image_with_a_newer_column_changed_since_is_still_refused(tmp_path, monkeypatch):
    _db_at(tmp_path, monkeypatch, 53)
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        task_id = conn.execute("INSERT INTO tasks (text, recurrence, created_at, updated_at) "
                               "VALUES ('Call Alex', 'daily', '2026-11-30T09:00:00', '2026-11-30T09:00:00')"
                               ).lastrowid
    change_id = _rename_as_053_did(task_id)
    database.init_db()
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("UPDATE tasks SET category = 'reading' WHERE id = ?", (task_id,))
    with pytest.raises(task_changes.UndoRefused) as refused:
        task_changes.undo(change_id)
    assert refused.value.code == "changed_since"
    assert _task_text(task_id) == "Call Jordan"
