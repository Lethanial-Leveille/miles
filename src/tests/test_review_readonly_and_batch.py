"""Adversarial review fixes (Nov 30 2026): a read only request never writes,
on any dispatch path, and a batch's undo record holds only the changes its own
calls made. Offline, made up names."""

import asyncio
import sqlite3
import threading
from contextlib import closing
from types import SimpleNamespace

import pytest

import brain
import looser
import task_changes
import task_intent
from task_intent import Intent
from test_task_intent import Stream, turn  # noqa: F401  (turn is a fixture)


def several(action, *targets):
    return Intent(action, "", "", False, "", (), tuple((target, "", "") for target in targets), "")


def titles(db):
    return [row[1] for row in db.active_tasks_matching("")]


def changes(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute("SELECT * FROM task_changes ORDER BY id")]


def rename(db, task_id):
    assert db.edit_task(task_id, kind="rename", summary="renaming Read a book",
                        text="Read two books")[0] == "ok"


def read_only_turn(monkeypatch, text, intent):
    async def request(client, words, pending_title=None, followup=None):
        return intent
    monkeypatch.setattr(task_intent, "request_intent", request)
    return asyncio.run(brain.ask_nova_async(text, tier="hokage", channel="text", device="app",
                                            allow_writes=False, app_conversation="c1"))


# ── Blocker 1: _run_by_code honours allow_writes ──

def test_a_read_only_app_turn_cannot_add_several_items_by_code(turn, db, monkeypatch):
    result = read_only_turn(monkeypatch, "add call alex and water the plants",
                            several("task_add", "call alex", "water the plants"))
    assert titles(db) == []
    assert [row for row in changes(db) if row["status"] == "done"] == []
    assert "Nothing was changed" in result.text


def test_run_tools_refuses_a_write_when_writes_are_not_allowed(db, monkeypatch):
    ran = []
    monkeypatch.setattr(brain.registry, "call", lambda name, args: ran.append(name) or "ok")
    safety = brain.TurnSafety("add milk", threading.Event(), allow_writes=False)
    block = SimpleNamespace(type="tool_use", id="b1", name="list_add",
                            input={"item": "milk", "list_name": "grocery"})
    [result] = brain._run_tools([block], "fixture", "hokage", safety=safety)
    assert ran == [] and result["is_error"]


# ── Blocker 2: a batch takes back and merges only its own changes ──

def test_a_failed_batch_never_takes_back_another_conversations_change(turn, db, monkeypatch):
    other = db.add_task("Read a book", "daily")
    real_call = brain.registry.call
    calls = []

    def call(name, args):
        calls.append(name)
        if len(calls) == 1:
            out = real_call(name, args)
            # Another conversation renames a task between the batch's writes.
            with task_changes.origin("chat"):
                token = task_changes.WRITTEN.set(())
                try:
                    rename(db, other)
                finally:
                    task_changes.WRITTEN.reset(token)
            return out
        raise RuntimeError("the second write fails")

    monkeypatch.setattr(brain.registry, "call", call)
    asyncio.run(turn.run("add call alex and water the plants",
                         intent=several("task_add", "call alex", "water the plants")))
    names = titles(db)
    assert "Read two books" in names          # the other conversation's rename stands
    assert "Call alex" not in names            # the batch's own first write was taken back


def test_a_batch_does_not_absorb_another_conversations_change(turn, db, monkeypatch):
    other = db.add_task("Read a book", "daily")
    real_call = brain.registry.call
    calls = []

    def call(name, args):
        calls.append(name)
        out = real_call(name, args)
        if len(calls) == 1:
            with task_changes.origin("chat"):
                token = task_changes.WRITTEN.set(())
                try:
                    rename(db, other)
                finally:
                    task_changes.WRITTEN.reset(token)
        return out

    monkeypatch.setattr(brain.registry, "call", call)
    asyncio.run(turn.run("add call alex and water the plants",
                         intent=several("task_add", "call alex", "water the plants")))
    rows = [row for row in changes(db) if row["status"] == "done"]
    kinds = sorted(row["kind"] for row in rows)
    assert "batch" in kinds and "rename" in kinds
    batch = next(row for row in rows if row["kind"] == "batch")
    assert "Read" not in batch["records"]


def test_a_batch_whose_undo_record_cannot_be_written_takes_its_items_back(turn, db, monkeypatch):
    def broken(*a, **kw):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(task_changes, "merge", broken)
    result = asyncio.run(turn.run("add call alex and water the plants",
                                  intent=several("task_add", "call alex", "water the plants")))
    assert titles(db) == []
    assert result.text.startswith("Nothing was changed")


def test_after_a_partial_take_back_the_reply_names_only_what_stayed_done(turn, db, monkeypatch):
    # Second review, Nov 30 2026 (N-S3): the merge fails, the newest item is
    # taken back and the older one cannot be; only the older one is named done.
    def broken(*a, **kw):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(task_changes, "merge", broken)
    real_undo = task_changes.undo
    undone = []

    def undo(change_id=None, **kw):
        if undone:
            raise task_changes.UndoRefused("changed_since", "Nothing was changed.")
        undone.append(change_id)
        return real_undo(change_id, **kw)
    monkeypatch.setattr(task_changes, "undo", undo)
    result = asyncio.run(turn.run("add call alex and water the plants",
                                  intent=several("task_add", "call alex", "water the plants")))
    assert titles(db) == ["Call alex"]
    assert "Water the plants was not changed." in result.text
    assert "Water the plants" not in result.text.split("Water the plants was not changed.")[0]
    assert "Call alex" in result.text


def test_a_turn_remembers_only_its_own_changes(db):
    token = looser.begin_turn()
    try:
        mine = db.add_task("Call alex", "daily")
        assert mine
        turn = looser.TURN.get()
        own = list(turn["changes"])
    finally:
        looser.end_turn(token)
    # A change written outside the turn is never one of its changes.
    db.add_task("Water the plants", "daily")
    assert len(own) == 1
    assert looser.open_changes(own) == tuple(own)
