"""Auto raise off (piece C of docs/work/pause-schedules-coach-contract.md).

Until Nov 30 2026 the miles-hevy timer raised weights in his routines by
itself and put back a raise his phone undid. Both are gone: the timer only
makes cards (test_hevy_coach.py covers what it suggests). These guard that
nothing in the timer's path can write to Hevy. Made up routines only."""

import inspect
from datetime import datetime, timezone

import pytest

import database
import hevy_progress
from fake_hevy import FakeHevy, install, lift_l1, logged, s, workout

NOW = datetime(2026, 11, 30, 20, 0, tzinfo=timezone.utc)


@pytest.fixture
def hevy(db, monkeypatch, tmp_path):
    monkeypatch.setattr(database, "_utc_now", lambda: NOW)
    return install(monkeypatch, tmp_path, FakeHevy(lift_l1()))


def test_the_module_has_no_write_of_its_own():
    source = inspect.getsource(hevy_progress)
    assert "requests" not in source and "_put" not in source


def test_a_workout_that_earned_a_raise_makes_a_card_and_no_put(hevy):
    hevy.workouts = [workout("w1", "r1", "2026-11-30T15:00:00+00:00", [
        logged("SQ", [s(225, r) for r in (8, 8, 8)])])]
    lines = hevy_progress.run(NOW)
    assert len(lines) == 1 and lines[0].endswith("Raise Squat (Barbell) in Lift L1 to 230 pounds")
    assert hevy.puts == []


def test_a_routine_his_phone_rewrote_is_left_alone(hevy):
    """The old timer put back a raise the app's stale copy undid. Now nothing
    is put back by itself."""
    hevy.routines["r1"]["updated_at"] = "2026-11-30T16:00:00.100Z"
    hevy.workouts = [{**workout("w1", "r1", "2026-11-30T15:00:00+00:00", [
        logged("SQ", [s(225, r) for r in (5, 5, 5)])]), "updated_at": "2026-11-30T16:00:00.000Z"}]
    assert hevy_progress.run(NOW) == []
    assert hevy.puts == []
