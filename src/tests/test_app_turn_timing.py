"""Per stage timing for app turns, and the server's embedding warm-up. Offline.

On Nov 28 2026 an app turn took 9.8 seconds and there was no row to say where it
went: only the Pi voice loop wrote timing_log, and the intent call and memory
retrieval had no column. The breakdown was rebuilt from the journal by hand."""

import asyncio
import sqlite3
import threading

import pytest

import brain
import database
import embeddings
import server
import timing
from task_intent import Intent
from test_task_intent import Stream, block, turn  # noqa: F401  (turn is a fixture)

OLD_TIMING = """CREATE TABLE timing_log (id INTEGER PRIMARY KEY, created_at TEXT, turn_type TEXT,
                                         claude_ttft_ms REAL, tool_ms REAL, second_ttft_ms REAL)"""


def _columns(conn):
    return {row[1]: row for row in conn.execute("PRAGMA table_info(timing_log)")}


def _rows():
    conn = sqlite3.connect(database.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute("SELECT * FROM timing_log ORDER BY id")]
    finally:
        conn.close()


@pytest.fixture(autouse=True)
def _no_open_turn(db):
    timing.abandon_turn()
    conn = sqlite3.connect(database.DB_PATH)
    conn.execute("DELETE FROM timing_log")
    conn.commit()
    conn.close()
    yield
    timing.abandon_turn()


# ── Migration 051 ──

def test_the_migration_adds_two_nullable_real_columns_and_keeps_old_rows():
    conn = sqlite3.connect(":memory:")
    conn.execute(OLD_TIMING)
    conn.execute("INSERT INTO timing_log (turn_type, claude_ttft_ms) VALUES ('initial', 812.0)")
    database._migration_051_timing_stage_columns(conn)
    columns = _columns(conn)
    for name in ("intent_ms", "retrieval_ms"):
        _, _, kind, required, default, primary_key = columns[name]
        assert (kind, required, default, primary_key) == ("REAL", 0, None, 0)
    assert conn.execute("SELECT turn_type, claude_ttft_ms, intent_ms, retrieval_ms FROM timing_log").fetchall() \
        == [("initial", 812.0, None, None)]


def test_the_migration_runs_twice_and_accepts_a_column_that_is_already_there():
    conn = sqlite3.connect(":memory:")
    conn.execute(OLD_TIMING)
    conn.execute("ALTER TABLE timing_log ADD COLUMN intent_ms REAL")
    database._migration_051_timing_stage_columns(conn)
    database._migration_051_timing_stage_columns(conn)
    assert {"intent_ms", "retrieval_ms"} <= set(_columns(conn))


@pytest.mark.parametrize("definition", ["intent_ms TEXT", "intent_ms REAL NOT NULL DEFAULT 0", "intent_ms REAL DEFAULT 5"])
def test_a_column_of_another_kind_is_refused(definition):
    conn = sqlite3.connect(":memory:")
    conn.execute(OLD_TIMING)
    conn.execute(f"ALTER TABLE timing_log ADD COLUMN {definition}")
    with pytest.raises(sqlite3.OperationalError):
        database._migration_051_timing_stage_columns(conn)


def test_the_schema_is_at_head_and_old_code_could_still_insert():
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT version FROM schema_version").fetchone() == (database.MIGRATIONS[-1][0],)
    # What the code of the previous deploy runs: it names its own columns.
    conn.execute("INSERT INTO timing_log (created_at, turn_type, claude_ttft_ms) VALUES ('t', 'initial', 1.0)")
    assert conn.execute("SELECT intent_ms, retrieval_ms FROM timing_log").fetchone() == (None, None)
    conn.close()


def test_log_timing_round_trips_the_two_new_stages():
    database.log_timing("app", False, "hello", None, None, None, 700.0, 900.0, None, None, None, 2100.0,
                        tool_ms=12.0, second_ttft_ms=640.0, intent_ms=1100.0, retrieval_ms=35.0)
    row = _rows()[-1]
    assert (row["turn_type"], row["intent_ms"], row["retrieval_ms"], row["tool_ms"], row["second_ttft_ms"]) \
        == ("app", 1100.0, 35.0, 12.0, 640.0)
    database.log_timing("initial", False, "hi", None, None, None, None, None, None, None, None, None)
    assert (_rows()[-1]["intent_ms"], _rows()[-1]["retrieval_ms"]) == (None, None)


# ── The app turn record ──

def test_an_app_turn_record_is_one_per_process():
    assert timing.begin_app_turn() is True
    assert timing.begin_app_turn() is False          # a second app turn goes untimed, the first is kept
    timing.mark("claude_ttft_ms", 500.0)
    timing.end_turn(transcript="a", response="b")
    row = _rows()[-1]
    assert row["turn_type"] == "app" and row["claude_ttft_ms"] == 500.0
    assert row["total_perceived_ms"] is not None and row["total_perceived_ms"] >= 0
    assert timing.begin_app_turn() is True            # closed, so the next one can open


def test_a_voice_turn_open_in_the_process_is_never_replaced_by_an_app_turn():
    timing.begin_turn("initial")
    assert timing.begin_app_turn() is False
    timing.end_turn(transcript="voice")
    assert [r["turn_type"] for r in _rows()] == ["initial"]


def test_an_abandoned_app_turn_writes_nothing():
    assert timing.begin_app_turn()
    timing.abandon_turn()
    assert _rows() == []


def test_retrieval_is_timed_inside_the_turn(monkeypatch):
    monkeypatch.setattr(brain, "search_memories", lambda *a, **kw: [])
    assert timing.begin_app_turn()
    brain._with_recalled([{"role": "user", "content": "what is on my list"}], "what is on my list")
    timing.end_turn(transcript="q")
    assert _rows()[-1]["retrieval_ms"] is not None and _rows()[-1]["retrieval_ms"] >= 0


def test_retrieval_with_no_turn_open_records_nothing(monkeypatch):
    monkeypatch.setattr(brain, "search_memories", lambda *a, **kw: [])
    brain._with_recalled([{"role": "user", "content": "x"}], "x")
    assert _rows() == []


# ── A whole app turn ──

def test_an_app_turn_writes_its_row_with_the_stages_it_went_through(turn, monkeypatch):
    monkeypatch.setattr(brain.registry, "call", lambda name, args: "Still to do today: Reading.")
    asyncio.run(turn.run("What do I have left to do today", [block("tasks_today")], intent=Intent("no_change"),
                         more=[Stream([], draft="Reading is left.")], device="app", channel="voice"))
    rows = _rows()
    assert len(rows) == 1
    row = rows[0]
    assert row["turn_type"] == "app" and row["transcript"] == "What do I have left to do today"
    assert row["response"] and row["total_perceived_ms"] > 0
    assert row["intent_ms"] is not None, "the intent step ran on this flagged turn"
    assert row["tool_ms"] is not None, "a tool ran"


def test_a_turn_the_wide_check_does_not_flag_has_no_intent_stage(turn):
    asyncio.run(turn.run("how is the weather", [], device="app", channel="text", more=[Stream([], draft="Sunny.")]))
    assert _rows()[-1]["intent_ms"] is None


def test_a_voice_loop_turn_through_brain_leaves_its_row_to_the_voice_loop(turn):
    asyncio.run(turn.run("how is the weather", [], device="pi", channel="voice"))
    assert _rows() == []


def test_a_cancelled_app_turn_writes_no_row_and_frees_the_record(turn):
    async def go():
        task = asyncio.ensure_future(turn.run("how is the weather", [], device="app", channel="text"))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(go())
    assert timing.begin_app_turn() is True


def test_a_timing_failure_never_fails_the_turn(turn, monkeypatch):
    def boom(**kw):
        raise sqlite3.OperationalError("disk full")
    monkeypatch.setattr(timing, "log_timing", boom)
    result = asyncio.run(turn.run("how is the weather", [], device="app", channel="text",
                                  more=[Stream([], draft="Sunny.")]))
    assert result.text is not None
    assert timing.begin_app_turn() is True


# ── The server warms the embedding model at start ──

def test_the_server_registers_a_warm_up_at_startup():
    names = [handler.__name__ for handler in server.app.router.on_startup]
    assert "_warm_embeddings_at_start" in names


def test_the_warm_up_starts_a_daemon_thread_and_does_not_wait_for_it(monkeypatch):
    started = []

    class FakeThread:
        def __init__(self, target, daemon, name):
            started.append((target, daemon, name))

        def start(self):
            started.append("start")

    monkeypatch.setattr(server.threading, "Thread", FakeThread)
    server._warm_embeddings_at_start()
    assert started[0][0] is server._warm_embeddings and started[0][1] is True and started[1] == "start"


def test_the_warm_up_loads_the_model_once(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(embeddings, "headless", lambda: False)
    monkeypatch.setattr(embeddings, "get_model", lambda: calls.append(1))
    server._warm_embeddings()
    assert calls == [1] and "Embedding model ready." in capsys.readouterr().out


def test_the_warm_up_does_nothing_headless(monkeypatch):
    calls = []
    monkeypatch.setattr(embeddings, "headless", lambda: True)
    monkeypatch.setattr(embeddings, "get_model", lambda: calls.append(1))
    server._warm_embeddings()
    assert calls == []


def test_a_model_that_will_not_load_degrades_to_keyword_search_without_raising(monkeypatch, capsys):
    monkeypatch.setattr(embeddings, "headless", lambda: False)

    def refuse():
        raise OSError("no network and no cache: secret-looking-value-123")
    monkeypatch.setattr(embeddings, "get_model", refuse)
    server._warm_embeddings()
    out = capsys.readouterr().out
    assert "keyword only" in out and "OSError" in out
    assert "secret-looking-value" not in out, "the message is not logged, only its type"


def test_is_loaded_follows_the_module_state(monkeypatch):
    monkeypatch.setattr(embeddings, "_model", None)
    assert embeddings.is_loaded() is False
    monkeypatch.setattr(embeddings, "_model", object())
    assert embeddings.is_loaded() is True
