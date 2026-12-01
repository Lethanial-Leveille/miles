"""Looser wording, step five: a yes to something she suggested in plain words,
and placing a book that is not in his books yet
(docs/work/looser-wording-contract.md 3.8). Offline, made up names."""

import asyncio
import sqlite3
from contextlib import closing

import pytest

import looser
import recommend
import tracks
from task_intent import Intent
from test_task_intent import block, turn  # noqa: F401  (turn is a fixture)
from test_tracks_intent import book_pick, main_books

KEY = ("pi", None)


def say(turn, text, blocks=(), intent=None, **kw):
    return asyncio.run(turn.run(text, list(blocks), intent=intent, **kw))


def titles(db):
    return [row[1] for row in db.active_tasks_matching("")]


def queue(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [book["title"] for book in tracks.queue(conn)]


def change_rows(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        return conn.execute("SELECT kind, summary FROM task_changes ORDER BY id").fetchall()


@pytest.fixture(autouse=True)
def no_waiting_pick():
    recommend.clear()
    yield
    recommend.clear()


def proposed(turn, said, reply):
    """A turn the model answered in prose, ending in a question, with nothing staged."""
    return say(turn, said, draft=reply, intent=Intent("no_change"))


# ── A yes to her own prose ──

def test_a_yes_runs_the_change_she_proposed_when_every_value_was_said(turn, db):
    main_books(db, {"title": "Book B", "status": "queued", "position": 1},
               {"title": "Book D", "status": "queued", "position": 2})
    proposed(turn, "where should Book B go in my queue",
             "Book B would fit well after Book D. Where would you like it?")
    result = say(turn, "yes let's go with your recommendation",
                 intent=Intent("book_edit", "Book B", "", False, "Book D"))
    assert result.text == "Your queue is now: Book D, Book B."
    assert queue(db) == ["Book D", "Book B"]


def test_a_yes_to_a_proposed_task_adds_it(turn, db):
    proposed(turn, "should I put something on my list about the plants",
             "Want me to add water the plants as a task?")
    result = say(turn, "yes", intent=Intent("task_add", "water the plants"))
    assert result.text == "Added the task: Water the plants." and titles(db) == ["Water the plants"]


def test_a_yes_in_ordinary_chat_gets_no_intent_step(turn, db):
    # Only a turn the wide check flagged can carry a proposal: a yes to a
    # question in plain chat stays as fast as before and changes nothing.
    proposed(turn, "the plants look sad", "Want me to add water the plants as a task?")
    calls = len(turn.intent_calls)
    say(turn, "yes", draft="Okay.", intent=Intent("task_add", "water the plants"))
    assert len(turn.intent_calls) == calls and titles(db) == []


def test_a_value_that_was_never_said_is_refused(turn, db):
    main_books(db, {"title": "Book B", "status": "queued", "position": 1},
               {"title": "Book D", "status": "queued", "position": 2})
    proposed(turn, "where should Book B go in my queue", "It could go later. Where would you like it?")
    before = queue(db)
    result = say(turn, "yes let's go with your recommendation",
                 intent=Intent("book_edit", "Book B", "", False, "Book D"))
    assert result.text == "Nothing was changed. I couldn't tell exactly what to change. Please say it in full."
    assert queue(db) == before


def test_a_target_she_never_named_is_refused(turn, db):
    db.add_task("Call Alex", scheduled_for=db.task_day())
    proposed(turn, "my list feels long", "Want me to trim something?")
    before = len(change_rows(db))
    result = say(turn, "yes", intent=Intent("task_archive", "Call Alex"))
    assert result.text.startswith("Nothing was changed.") and titles(db) == ["Call Alex"]
    assert len(change_rows(db)) == before


def test_a_yes_the_model_reads_as_no_change_is_an_ordinary_turn(turn, db):
    proposed(turn, "should I put something on my list about the plants",
             "Want me to add water the plants as a task?")
    result = say(turn, "yes", draft="Okay.", intent=Intent("no_change"))
    assert titles(db) == [] and "Added" not in result.text


def test_a_yes_that_carries_its_own_command_is_read_as_said(db):
    assert looser.is_bare_acceptance("yes let's go with your recommendation")
    assert not looser.is_bare_acceptance("yes stop stretching for good")
    assert not looser.is_acceptance("what about yes")


def test_a_statement_from_her_is_not_a_proposal(turn, db):
    proposed(turn, "should I put something on my list about the plants",
             "You could add water the plants as a task.")
    result = say(turn, "yes", draft="Okay.", intent=Intent("task_add", "water the plants"))
    assert titles(db) == []


def test_a_waiting_recommendation_still_wins(turn, db, monkeypatch):
    main_books(db)
    tracks.add_category("History")
    monkeypatch.setattr(recommend, "PICKER", lambda context: book_pick("Novel N"))
    asked = say(turn, "recommend a book")
    assert asked.text.endswith("Want me to add it?")
    result = say(turn, "yes")
    assert result.text == "Added Novel N to your reading list."


def test_with_nothing_waiting_and_nothing_proposed_the_old_refusal_stays(turn, db):
    main_books(db)
    result = say(turn, "yes add it", intent=Intent("recommend_accept"))
    assert result.text == "Nothing was changed. There's no recommendation waiting to add."


# ── A book that is not in his books yet ──

def test_placing_an_unknown_book_asks_to_add_it_there(turn, db):
    main_books(db, {"title": "Book B", "status": "queued", "position": 1})
    before = len(change_rows(db))
    result = say(turn, "put Book Z after Book B", intent=Intent("book_edit", "Book Z"))
    assert result.text == "Book Z isn't in your books yet. Add it to your reading list after Book B?"
    assert queue(db) == ["Book B"] and len(change_rows(db)) == before


def test_yes_adds_it_and_places_it_as_one_change(turn, db):
    main_books(db, {"title": "Book B", "status": "queued", "position": 1},
               {"title": "Book D", "status": "queued", "position": 2})
    say(turn, "put Book Z after Book B", intent=Intent("book_edit", "Book Z"))
    before = len(change_rows(db))
    result = say(turn, "yes")
    assert queue(db) == ["Book B", "Book Z", "Book D"]
    assert result.text.startswith("Added Book Z to your reading list.")
    rows = change_rows(db)
    assert len(rows) == before + 1
    assert rows[-1] == ("batch", "adding Book Z to your reading list after Book B")
    undone = say(turn, "undo that")
    assert undone.text == "Undid adding Book Z to your reading list after Book B."
    assert queue(db) == ["Book B", "Book D"]


def test_anything_but_yes_adds_nothing(turn, db):
    main_books(db, {"title": "Book B", "status": "queued", "position": 1})
    say(turn, "put Book Z after Book B", intent=Intent("book_edit", "Book Z"))
    say(turn, "no thanks", draft="Okay.", intent=Intent("no_change"))
    assert queue(db) == ["Book B"]


def test_an_unknown_anchor_keeps_the_old_refusal(turn, db):
    main_books(db, {"title": "Book B", "status": "queued", "position": 1})
    result = say(turn, "put Book B after Book Q", intent=Intent("book_edit", "Book B"))
    assert result.text.startswith("Nothing was changed. No book in your queue matches")


def test_a_book_he_has_that_is_not_queued_keeps_the_old_refusal(turn, db):
    main_books(db, {"title": "Book B", "status": "queued", "position": 1})
    result = say(turn, "put Book A after Book B", intent=Intent("book_edit", "Book A"))
    assert result.text.startswith("Nothing was changed.") and "isn't in your books" not in result.text
