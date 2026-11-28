"""Review fixes for bug batch A. Offline, fake names only."""

import asyncio
import sys
import threading
import time
import types

import embeddings
from task_intent import Intent
from test_read_only_turns import _above_read, _offered_names, _patch_registry
from test_task_intent import Stream, block, turn  # noqa: F401  (turn is a fixture)
from voice_action_safety import NOT_ASKED


def test_two_threads_loading_the_model_build_it_once(monkeypatch):
    built = []

    class Slow:
        def __init__(self, name):
            built.append(name)
            time.sleep(0.2)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=Slow))
    monkeypatch.setattr(embeddings, "_model", None)
    monkeypatch.setattr(embeddings, "refuse_live", lambda *_: None)
    seen = []
    threads = [threading.Thread(target=lambda: seen.append(embeddings.get_model())) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1 and seen[0] is seen[1]


def test_a_read_keeps_the_controls_that_change_nothing(turn):
    asyncio.run(turn.run("what's on my calendar today", [], intent=Intent("no_change"), device="pi", channel="voice"))
    names = _offered_names(turn)
    assert {"dismiss", "ignore"} <= names
    assert _above_read(names) <= {"dismiss", "ignore", "stop"}
    assert not names & {"set_timer", "cancel_reminder"}


def test_a_read_refuses_a_timer_but_lets_ignore_through(turn, monkeypatch):
    ran = []
    _patch_registry(monkeypatch, ran)
    result = asyncio.run(turn.run(
        "what's on my calendar today", [block("cancel_reminder", {"content": "Stretching"}, id="t")],
        intent=Intent("no_change"), device="pi", channel="voice"))
    assert ran == [] and NOT_ASKED in result.text
    result = asyncio.run(turn.run(
        "what's on my calendar today", [block("ignore", {}, id="i")],
        intent=Intent("no_change"), device="pi", channel="voice"))
    assert NOT_ASKED not in result.text
