"""Resume Skill A through one Hevy card (piece C of
docs/work/pause-schedules-coach-contract.md, migration 056): the saved record,
the restore by neighbor, the placeholders, the pause that ends only when every
routine matches, and the first week back note. Hevy is faked (fake_hevy.py);
made up items only (Skill A, Lift L1, Lift L2, Skill Hold, Skill Negative)."""

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest
import requests
from fastapi.testclient import TestClient

import approvals
import database
import hevy_cards
import hevy_resume
import pause_intent
import pauses
import server
import task_intent
from fake_hevy import FakeHevy, ex, install, lift_l1, lift_l2, logged, routine, s, workout
from task_intent import Intent
from test_task_intent import turn  # noqa: F401  (a fixture)

# Wednesday Nov 25 2026, noon in New York. The task day is the 25th.
NOON_UTC = datetime(2026, 11, 25, 17, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(database, "_utc_now", lambda: NOON_UTC)
    monkeypatch.setattr(pause_intent, "_WHEN", {})


def hold():
    return ex("HH", [s(seconds=30) for _ in range(3)], rest=60, notes="Wrist warm up first.")


def negative():
    return ex("HN", [s(reps=3) for _ in range(4)], rest=120)


def paused_l2():
    """Lift L2 while Skill A is paused: the placeholder in, the skill work out."""
    r = lift_l2()
    r["exercises"].insert(1, ex("PH", [s(seconds=45) for _ in range(2)]))
    return r


def paused_l1():
    r = lift_l1()
    r["exercises"].append(ex("PH", [s(seconds=45)]))
    return r


@pytest.fixture
def world(db, monkeypatch, tmp_path):
    fake = install(monkeypatch, tmp_path, FakeHevy(paused_l1(), paused_l2()))
    fake.workouts = [workout("old", "r2", "2026-10-01T15:00:00+00:00", [
        logged("HH", [s(seconds=30), s(seconds=27)]), logged("HN", [s(reps=3)] * 4)])]
    hevy_resume.register()
    task = db.add_task("Skill A", "daily")
    pause = pauses.start("task", task, resume_day="2026-12-09")
    return {"hevy": fake, "task": task, "pause": pause["id"]}


def save(world, routine_id, title, restore, remove=("PH",), aliases=("cleared for skill work",)):
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("INSERT INTO hevy_saved_sets (task_id, routine_id, routine_title, restore, remove, aliases, "
                     "created_at) VALUES (?, ?, ?, ?, ?, ?, 't')",
                     (world["task"], routine_id, title, json.dumps(restore), json.dumps(list(remove)),
                      json.dumps(list(aliases))))


def l2_record(world):
    save(world, "r2", "Lift L2", [
        {"exercise": hold(), "after_template_id": "BP", "index": 1},
        {"exercise": negative(), "after_template_id": "HH", "index": 2}])


def pause_row(world):
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute("SELECT * FROM pauses WHERE id = ?", (world["pause"],)).fetchone())


def approve(approval_id):
    approvals.decide(approval_id, True)
    return hevy_cards.run_approved(approval_id)


def templates(world, rid):
    return [e["exercise_template_id"] for e in world["hevy"].routines[rid]["exercises"]]


# ── The card ──

def test_a_resume_with_a_saved_record_makes_one_card_and_resumes_nothing(world):
    l2_record(world)
    routed = pauses.resume_route(world["pause"])
    card = approvals.get(routed["approval_id"])
    assert card["kind"] == "hevy_routine_edit"
    assert card["summary"] == "Put Skill A back into your routines and resume it"
    assert "+ 2. Skill Hold, rest 1 minute" in card["detail"]
    assert "- 2. Placeholder Plank" in card["detail"]
    assert pause_row(world)["resumed_at"] is None and world["hevy"].puts == []
    assert pauses.resume_route(world["pause"]) == routed, "a waiting card is reused"


def test_approving_restores_by_neighbor_ends_the_pause_and_leaves_a_first_week_note(world):
    l2_record(world)
    card = pauses.resume_route(world["pause"])["approval_id"]
    done = approve(card)
    assert done["status"] == "done" and done["result"] == "Updated Lift L2. Refresh routines in the Hevy app."
    assert templates(world, "r2") == ["BP", "HH", "HN", "DR"]
    restored = world["hevy"].routines["r2"]["exercises"][1]
    assert restored["notes"] == "Wrist warm up first.", "the notes stay exactly as saved"
    row = pause_row(world)
    assert row["resumed_by"] == "approval" and row["resumed_at"] is not None
    [note] = [r for r in approvals.list_pending() if r["kind"] == "coach_note"]
    assert note["summary"] == "Your first week back with Skill A: go easier for 7 days."
    assert "Skill Hold: hold about 20 seconds, two thirds of your last 30 second hold." in note["detail"]
    assert "Skill Negative: 3 sets instead of 4." in note["detail"]


def test_the_restore_is_idempotent(world):
    l2_record(world)
    r2 = world["hevy"].routines["r2"]
    r2["exercises"] = [r2["exercises"][0], hold(), negative(), r2["exercises"][2]]     # already back
    card = pauses.resume_route(world["pause"])["approval_id"]
    assert approvals.raw(card)["payload"]["routines"] == []
    done = approve(card)
    assert done["result"] == "Your routines already match. Nothing needed changing in Hevy."
    assert world["hevy"].puts == [] and pause_row(world)["resumed_by"] == "approval"


def test_a_saved_exercise_already_there_is_skipped_and_the_rest_restored(world):
    l2_record(world)
    r2 = world["hevy"].routines["r2"]
    r2["exercises"].insert(1, hold())
    approve(pauses.resume_route(world["pause"])["approval_id"])
    assert templates(world, "r2") == ["BP", "HH", "HN", "DR"]


def test_a_neighbor_that_is_gone_puts_it_at_the_saved_index_capped_at_the_end(world):
    save(world, "r2", "Lift L2", [{"exercise": hold(), "after_template_id": "GS", "index": 9}])
    approve(pauses.resume_route(world["pause"])["approval_id"])
    assert templates(world, "r2") == ["BP", "DR", "HH"]


def test_a_missing_placeholder_is_shown_on_the_card(world):
    l2_record(world)
    world["hevy"].routines["r2"]["exercises"].pop(1)          # the placeholder is gone already
    card = approvals.get(pauses.resume_route(world["pause"])["approval_id"])
    assert "The placeholder PH isn't in Lift L2 any more. Approve only if the rest below looks right." \
        in card["detail"]
    approve(card["id"])
    assert templates(world, "r2") == ["BP", "HH", "HN", "DR"]


def test_a_partial_result_keeps_the_pause_and_proposing_again_restores_only_whats_missing(world):
    save(world, "r1", "Lift L1", [{"exercise": hold(), "after_template_id": "LE", "index": 2}])
    l2_record(world)
    real = world["hevy"].put

    def put(rid, body):
        real(rid, body)
        if rid == "r2" and len(world["hevy"].puts) == 2:
            world["hevy"].routines["r2"]["exercises"][0]["rest_seconds"] = 5        # saved wrong
    hevy_cards._put = put
    done = approve(pauses.resume_route(world["pause"])["approval_id"])
    assert done["status"] == "failed"
    assert done["result"] == ("Updated Lift L1. Hevy didn't save Lift L2 as planned. I put it back as it was. "
                              "Refresh routines in the Hevy app.")
    assert pause_row(world)["resumed_at"] is None
    assert [r for r in approvals.list_pending() if r["kind"] == "coach_note"] == []

    hevy_cards._put = real
    again = approvals.raw(pauses.resume_route(world["pause"])["approval_id"])
    assert [r["routine_id"] for r in again["payload"]["routines"]] == ["r2"]
    approve(again["id"])
    assert pause_row(world)["resumed_by"] == "approval"


def test_a_follow_up_that_stops_part_way_is_run_again_by_the_timer(world, monkeypatch):
    # Review, Nov 30 2026: the card is done before its follow up runs; a
    # failed read there must not lose the end of the pause.
    l2_record(world)
    real = hevy_resume.restore_complete
    calls = []

    def flaky(records, routines):
        calls.append(1)
        if len(calls) == 1:
            raise hevy_cards.HevyUnavailable("Hevy didn't answer in time.")
        return real(records, routines)
    monkeypatch.setattr(hevy_resume, "restore_complete", flaky)
    done = approve(pauses.resume_route(world["pause"])["approval_id"])
    assert done["status"] == "done" and pause_row(world)["resumed_at"] is None
    assert [row["id"] for row, _ in approvals.follow_ups_due()] == [done["id"]]
    assert hevy_cards.run_follow_ups() == [done["id"]]
    assert pause_row(world)["resumed_by"] == "approval"
    assert approvals.follow_ups_due() == [] and hevy_cards.run_follow_ups() == []


def test_a_restore_card_never_resumes_a_pause_that_took_its_id(world, db):
    # Review, Nov 30 2026: undo deletes a pause row; its id is never handed
    # to the next pause (AUTOINCREMENT), and the card checks the pause's task.
    l2_record(world)
    card = pauses.resume_route(world["pause"])["approval_id"]
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("DELETE FROM pauses WHERE id = ?", (world["pause"],))     # as undo does
    other = db.add_task("Read a book", "daily")
    later = pauses.start("task", other, resume_day="2026-12-09")
    assert later["id"] != world["pause"]
    approve(card)
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        assert conn.execute("SELECT resumed_at FROM pauses WHERE id = ?", (later["id"],)).fetchone()[0] is None


def test_a_card_whose_pause_now_names_another_task_resumes_nothing(world, db):
    l2_record(world)
    card = pauses.resume_route(world["pause"])["approval_id"]
    other = db.add_task("Read a book", "daily")
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("UPDATE pauses SET target_id = ? WHERE id = ?", (other, world["pause"]))
    approve(card)
    assert pause_row(world)["resumed_at"] is None


def test_hevy_down_refuses_and_keeps_the_pause(world):
    l2_record(world)
    world["hevy"].read_error = requests.Timeout("slow")
    with pytest.raises(pauses.PauseRefused) as refused:
        pauses.resume_route(world["pause"])
    assert refused.value.said == "Nothing was changed. Hevy didn't answer in time."
    assert approvals.list_pending() == [] and pause_row(world)["resumed_at"] is None


def test_an_unreadable_saved_record_refuses(world):
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute("INSERT INTO hevy_saved_sets (task_id, routine_id, restore, created_at) "
                     "VALUES (?, 'r2', 'not json', 't')", (world["task"],))
    with pytest.raises(pauses.PauseRefused) as refused:
        pauses.resume_route(world["pause"])
    assert refused.value.said.startswith("Nothing was changed. The saved record")


def test_an_item_with_no_saved_record_resumes_directly(world):
    assert pauses.resume_route(world["pause"]) is None


# ── The routes in ──

@pytest.fixture
def client(world):
    server.app.dependency_overrides[server.get_current_user] = lambda: "fake-actor"
    yield TestClient(server.app)
    server.app.dependency_overrides.clear()


def test_the_resume_button_answers_the_approval_id(world, client):
    l2_record(world)
    answer = client.post(f"/pauses/{world['pause']}/resume")
    assert answer.status_code == 200 and set(answer.json()) == {"approval_id"}
    assert pause_row(world)["resumed_at"] is None


def test_the_resume_button_says_when_hevy_is_down(world, client):
    l2_record(world)
    world["hevy"].read_error = requests.Timeout("slow")
    answer = client.post(f"/pauses/{world['pause']}/resume")
    assert answer.status_code == 503
    assert "Nothing was changed. Hevy didn't answer in time." in answer.text


def say(turn, words, intent=None):
    return asyncio.run(turn.run(words, [], intent=intent))


def test_resume_by_voice_goes_through_the_card(world, turn):
    l2_record(world)
    result = say(turn, "resume Skill A", Intent("pause_resume", "Skill A"))
    assert result.text == "I've put the change in Nova for you to approve."
    assert len(approvals.list_pending()) == 1 and pause_row(world)["resumed_at"] is None


def test_a_seeded_alias_resumes_through_the_card(world, turn):
    l2_record(world)
    assert task_intent.could_change("Cleared for skill work!")
    assert pause_intent.precedence("cleared for skill work") == "pause_resume"
    result = say(turn, "Cleared for skill work!")
    assert result.text == "I've put the change in Nova for you to approve."
    assert pause_row(world)["resumed_at"] is None


def test_an_alias_for_an_item_that_is_not_paused_is_refused(world, turn):
    l2_record(world)
    pauses.resume(world["pause"])
    result = say(turn, "cleared for skill work")
    assert result.text == "Nothing was changed. Skill A isn't paused."


def test_hevy_down_by_voice_is_said(world, turn):
    l2_record(world)
    world["hevy"].read_error = requests.Timeout("slow")
    result = say(turn, "resume Skill A", Intent("pause_resume", "Skill A"))
    assert result.text == "Nothing was changed. Hevy didn't answer in time."


def test_a_long_message_is_never_an_alias(world):
    l2_record(world)
    assert hevy_resume.alias_task("cleared for skill work but tell me about the weather this weekend please") is None
