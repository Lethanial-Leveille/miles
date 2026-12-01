"""The progression coach and auto raise off (piece C of
docs/work/pause-schedules-coach-contract.md, migration 056): increments by
side and equipment, kg and lb rounding, the one rep in reserve skip, the
stall cards, the deload and its return, declines, paused days, and no write
to Hevy without an approved card. Hevy is faked (fake_hevy.py); made up
routines and lifts only."""

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

import approvals
import database
import hevy_cards
import hevy_coach
import hevy_progress
import pauses
from fake_hevy import LB, FakeHevy, install, lift_l1, lift_l2, logged, s, workout

# Monday Nov 30 2026, 3 PM in New York (20:00 UTC).
NOW = datetime(2026, 11, 30, 20, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(database, "_utc_now", lambda: NOW)


@pytest.fixture
def hevy(db, monkeypatch, tmp_path):
    return install(monkeypatch, tmp_path, FakeHevy(lift_l1(), lift_l2()))


def write(sql, *args):
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        conn.execute(sql, args)


def rows(sql, *args):
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


def lower(rid="r1"):
    write("INSERT INTO week_plan (weekday, position, item_kind, routine_id, routine_title, body) "
          "VALUES (1, 1, 'hevy_routine', ?, 'Lift L1', 'lower')", rid)


def squat_day(wid, day, reps, lb=225, extension=None):
    exercises = [logged("SQ", [s(135, 5, "warmup")] + [s(lb, r) for r in reps])]
    if extension:
        exercises.append(logged("LE", [s(150, r) for r in extension]))
    return workout(wid, "r1", f"2026-11-{day:02d}T15:00:00+00:00", exercises)


def routines(hevy):
    return {r["id"]: r for r in hevy.read()}


def coach(hevy, w, now=NOW):
    return hevy_coach.coach_workout(w, routines(hevy), now)


def pending(kind=None):
    return [r for r in approvals.list_pending(now=NOW) if kind is None or r["kind"] == kind]


# ── Inputs ──

@pytest.mark.parametrize("equipment, side, title, lb, step", [
    ("barbell", "lower", "Squat (Barbell)", 225, 10),
    ("barbell", "upper", "Bench Press (Barbell)", 185, 5),
    ("dumbbell", "upper", "Curl (Dumbbell)", 30, 5),
    ("dumbbell", "lower", "Split Squat (Dumbbell)", 80, 10),      # logged as a pair
    ("machine", "lower", "Leg Extension (Machine)", 150, 10),
    ("cable", "upper", "Row (Cable)", 120, 10),
    ("bodyweight", "upper", "Pull Up", 0, None),
])
def test_increments_by_side_and_equipment(equipment, side, title, lb, step):
    assert hevy_coach.increment_of({"equipment": equipment, "side": side}, title, lb) == step


def test_equipment_from_the_title_unless_overridden_and_the_side_from_the_layout(hevy):
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        squat = hevy.routines["r1"]["exercises"][0]
        assert hevy_coach.lift_info(conn, squat, "r1") == {"equipment": "barbell", "side": "upper", "one_rir": False}
    lower()
    write("INSERT INTO lift_overrides (template_id, equipment, one_rir) VALUES ('SQ', 'machine', 1)")
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        assert hevy_coach.lift_info(conn, squat, "r1") == {"equipment": "machine", "side": "lower", "one_rir": True}
    assert hevy_coach.equipment_of("Pull Up") == "bodyweight"
    assert hevy_coach.equipment_of("Row (Cable)") == "cable"


@pytest.mark.parametrize("lb, step, rounded", [
    (202.5, 5, 200), (203, 5, 205), (180, 5, 180), (135, 10, 130), (136, 10, 140), (2, 5, 5)])
def test_rounding_to_the_step_goes_down_on_a_half(lb, step, rounded):
    assert hevy_coach.round_to_step(lb, step) == rounded


def test_kg_and_lb_round_trip_to_the_pound(hevy):
    """Hevy stores 225 lb as 102.058 kg; the suggestion converts back exactly."""
    lower()
    [card] = coach(hevy, squat_day("w1", 28, [8, 8, 8]))
    target = approvals.raw(card["id"])["payload"]["routines"][0]["target"]
    weights = [st["weight_kg"] for st in target["exercises"][0]["sets"]]
    assert weights[0] == pytest.approx(135 * LB)
    assert all(w == pytest.approx(235 * 0.45359237) for w in weights[1:])
    assert "at 235 pounds" in card["detail"] and "at 225 pounds" in card["detail"]


# ── Double progression ──

def test_every_set_at_the_top_suggests_the_next_weight_as_a_card(hevy):
    lower()
    [card] = coach(hevy, squat_day("w1", 28, [8, 8, 8]))
    assert card["kind"] == "hevy_routine_edit"
    assert card["summary"] == "Raise Squat (Barbell) in Lift L1 to 235 pounds"
    assert card["payload"]["why"] == "Every working set reached 8 reps at 225 pounds on 2026-11-28."
    assert datetime.fromisoformat(card["expires_at"]) - datetime.fromisoformat(card["created_at"]) == \
        timedelta(days=7)
    assert hevy.puts == []


def test_an_upper_body_barbell_lift_goes_up_five(hevy):
    [card] = coach(hevy, squat_day("w1", 28, [8, 8, 8]))       # no layout row: the upper increment
    assert card["summary"].endswith("to 230 pounds")


def test_a_set_short_of_the_top_makes_no_card(hevy):
    assert coach(hevy, squat_day("w1", 28, [8, 8, 7])) == []


def test_exercises_not_in_the_routine_are_ignored(hevy):
    w = squat_day("w1", 28, [5, 5, 5])
    w["exercises"].append(logged("BP", [s(185, 8) for _ in range(3)]))
    assert coach(hevy, w) == []
    assert {r["template_id"] for r in rows("SELECT template_id FROM hevy_coach_sessions")} == {"SQ"}


def test_a_decline_is_remembered_for_that_workout(hevy):
    w = squat_day("w1", 28, [8, 8, 8])
    [card] = coach(hevy, w)
    approvals.decide(card["id"], False, now=NOW)
    assert coach(hevy, w) == []
    assert pending() == []


def test_an_expired_card_is_offered_again_with_the_next_workout(hevy):
    [card] = coach(hevy, squat_day("w1", 20, [8, 8, 8]))
    approvals.expire_due(now=NOW + timedelta(days=8))
    [again] = coach(hevy, squat_day("w2", 28, [8, 8, 8]))
    assert again["id"] != card["id"] and again["summary"] == card["summary"]


# ── Stalls ──

def test_a_stall_makes_a_note_card_then_the_reset_and_swap_cards(hevy):
    for n, day in enumerate((10, 14, 18), 1):
        made = coach(hevy, squat_day(f"w{n}", day, [6, 6, 5]))
    [note] = made
    assert note["kind"] == "coach_note"
    assert note["summary"] == "Squat (Barbell) has stalled 3 sessions. Check sleep and food this week."
    made = coach(hevy, squat_day("w4", 22, [6, 5, 5]))
    reset, swap = made
    assert reset["summary"] == "Reset Squat (Barbell) in Lift L1 to 200 pounds (10% lighter)"
    assert swap["payload"]["options"] == ["Front Squat (Barbell)", "Goblet Squat (Dumbbell)",
                                          "Hack Squat (Machine)"]
    assert "If you pick Hack Squat (Machine):" in swap["detail"]
    assert hevy.puts == []

    with pytest.raises(approvals.ApprovalError) as refused:
        approvals.decide(swap["id"], True, now=NOW)
    assert refused.value.code == 422, "approving the swap opens a choice"
    approvals.choose(swap["id"], "Hack Squat (Machine)", now=NOW)
    done = hevy_cards.run_approved(swap["id"], now=NOW)
    assert done["status"] == "done"
    squat = hevy.routines["r1"]["exercises"][0]
    assert squat["exercise_template_id"] == "HSQ"
    assert [st["weight_kg"] for st in squat["sets"][1:]] == [None, None, None]
    assert squat["sets"][0]["weight_kg"] == pytest.approx(135 * LB), "warm ups stay"


def test_more_reps_or_the_top_breaks_a_stall(hevy):
    coach(hevy, squat_day("w1", 10, [6, 6, 5]))
    coach(hevy, squat_day("w2", 14, [6, 6, 6]))           # one more rep
    assert coach(hevy, squat_day("w3", 18, [6, 6, 6])) == []
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        assert hevy_coach.stall_streak(conn, "SQ")[0] == 2


def test_a_one_rir_session_within_one_rep_is_skipped_not_counted_and_not_a_reset(hevy):
    write("INSERT INTO lift_overrides (template_id, one_rir) VALUES ('SQ', 1)")
    coach(hevy, squat_day("w1", 8, [6, 6, 6]))
    coach(hevy, squat_day("w2", 10, [6, 6, 6]))
    assert coach(hevy, squat_day("w3", 12, [7, 7, 7])) == []     # within one of 8: skipped
    assert rows("SELECT outcome FROM hevy_coach_sessions WHERE workout_id = 'w3' AND template_id = 'SQ'") == \
        [{"outcome": "skipped_1rir"}]
    [note] = coach(hevy, squat_day("w4", 14, [6, 6, 6]))
    assert note["kind"] == "coach_note"


def test_without_one_rir_the_same_session_counts_and_breaks_the_stall(hevy):
    coach(hevy, squat_day("w1", 8, [6, 6, 6]))
    coach(hevy, squat_day("w2", 10, [6, 6, 6]))
    coach(hevy, squat_day("w3", 12, [7, 7, 7]))
    assert coach(hevy, squat_day("w4", 14, [6, 6, 6])) == []


# ── Paused days ──

def test_a_workout_on_a_paused_day_is_recorded_and_skipped(hevy):
    write("INSERT INTO pauses (target_kind, group_name, start_day, resume_day, created_at) "
          "VALUES ('group', 'workouts', '2026-11-27', '2026-11-29', 't')")
    w = squat_day("w1", 28, [8, 8, 8])
    assert coach(hevy, w) == []
    assert rows("SELECT * FROM hevy_coach_sessions") == []
    assert "w1" in database.hevy_workouts_seen()


def test_a_workout_with_no_routine_is_recorded_and_skipped(hevy):
    w = squat_day("w1", 28, [8, 8, 8])
    w["routine_id"] = None
    assert coach(hevy, w) == []
    assert "w1" in database.hevy_workouts_seen()


# ── Auto raise off ──

def test_the_timer_makes_cards_and_never_puts(hevy):
    lower()
    hevy.workouts = [squat_day("w1", 30, [8, 8, 8], extension=(15, 15))]
    hevy.workouts[0]["start_time"] = "2026-11-30T15:00:00+00:00"
    hevy.workouts[0]["end_time"] = "2026-11-30T16:00:00+00:00"
    lines = hevy_progress.run(NOW)
    assert [line.split(": ", 1)[1] for line in lines] == [
        "Raise Squat (Barbell) in Lift L1 to 235 pounds",
        "Raise Leg Extension (Machine) in Lift L1 to 160 pounds"]
    assert hevy.puts == []
    assert hevy_progress.run(NOW) == [], "a workout is looked at once"
    assert hevy.puts == []


def test_old_workouts_are_never_coached(hevy):
    hevy.workouts = [squat_day("w1", 20, [8, 8, 8])]
    assert hevy_progress.run(NOW) == []
    assert pending() == []


# ── Deload ──

def _stalled(template, count=3, weight=225):
    for n in range(count):
        write("INSERT INTO hevy_coach_sessions (workout_id, workout_start, routine_id, template_id, weight_kg, "
              "total_reps, top, outcome) VALUES (?, ?, 'r1', ?, ?, 15, 0, 'counted')",
              f"{template}{n}", f"2026-11-2{n}T15:00:00+00:00", template, weight * LB)


def _deload(hevy, now=NOW):
    hevy_coach.ensure_started(now)
    return hevy_coach.maybe_deload(routines(hevy), now)


def test_half_the_lifts_stalled_at_once_offers_one_deload_card(hevy):
    _stalled("SQ")
    write("INSERT INTO hevy_coach_sessions (workout_id, workout_start, routine_id, template_id, weight_kg, "
          "total_reps, top, outcome) VALUES ('x', '2026-11-25T15:00:00+00:00', 'r1', 'LE', 1, 30, 1, 'counted')")
    [card] = _deload(hevy)
    assert card["payload"]["why"] == "1 of 2 coached lifts have stalled at once."
    assert card["payload"]["routines"] == ["Lift L1", "Lift L2"]
    target = {r["routine_id"]: r["target"] for r in approvals.raw(card["id"])["payload"]["routines"]}
    squat = target["r1"]["exercises"][0]["sets"]
    assert [st["type"] for st in squat] == ["warmup", "normal", "normal"], "half the working sets, rounded up"
    assert [round(st["weight_kg"] / LB) for st in squat] == [135, 180, 180], "80% to the step"
    assert [round(st["weight_kg"] / LB) for st in target["r1"]["exercises"][1]["sets"]] == [120]
    assert _deload(hevy) == [], "one at a time"


def test_six_weeks_of_unpaused_training_offers_a_deload(hevy):
    write("INSERT INTO hevy_coach_events (kind, at) VALUES ('started', ?)", (NOW - timedelta(days=43)).isoformat())
    [card] = _deload(hevy)
    assert card["payload"]["why"] == "6 weeks of training since the last deload."


def test_paused_days_do_not_count_toward_six_weeks(hevy):
    write("INSERT INTO hevy_coach_events (kind, at) VALUES ('started', ?)", (NOW - timedelta(days=43)).isoformat())
    write("INSERT INTO pauses (target_kind, group_name, start_day, resume_day, created_at) "
          "VALUES ('group', 'workouts', '2026-11-01', '2026-11-11', 't')")
    assert _deload(hevy) == []


def test_a_declined_deload_waits_until_eight_weeks(hevy):
    write("INSERT INTO hevy_coach_events (kind, at) VALUES ('started', ?)", (NOW - timedelta(days=43)).isoformat())
    [card] = _deload(hevy)
    approvals.decide(card["id"], False, now=NOW)
    _stalled("SQ")
    _stalled("LE")
    assert _deload(hevy, NOW + timedelta(days=7)) == []
    [again] = _deload(hevy, NOW + timedelta(days=14))
    assert again["payload"]["why"] == "8 weeks of training since the last deload."


def test_the_deload_week_counts_no_stall_makes_no_card_and_the_return_comes_at_seven_days(hevy):
    _stalled("SQ")
    _stalled("LE")
    [card] = _deload(hevy)
    approvals.decide(card["id"], True, now=NOW)
    assert hevy_cards.run_approved(card["id"], now=NOW)["status"] == "done"
    assert round(hevy.routines["r1"]["exercises"][0]["sets"][1]["weight_kg"] / LB) == 180
    assert pending() == [], "the return card is hidden until its day"

    during = squat_day("w9", 30, [8, 8])
    during["start_time"] = "2026-12-02T15:00:00+00:00"
    assert hevy_coach.coach_workout(during, routines(hevy), NOW + timedelta(days=2)) == []
    assert {r["outcome"] for r in rows("SELECT outcome FROM hevy_coach_sessions WHERE workout_id = 'w9'")} == \
        {"deload_week"}

    [hidden] = rows("SELECT id FROM approvals WHERE dedupe_key LIKE 'coach:deload_return:%'")
    with pytest.raises(approvals.ApprovalError):
        approvals.decide(hidden["id"], True, now=NOW + timedelta(days=3))
    assert hevy_coach.offer_returns(NOW + timedelta(days=6)) == []
    assert hevy_coach.offer_returns(NOW + timedelta(days=7)) == [hidden["id"]]
    shown = approvals.list_pending(now=NOW + timedelta(days=7))
    assert shown[0]["id"] == hidden["id"], "offered first"
    assert shown[0]["summary"] == "Put your routines back as they were before the deload."
    assert shown[0]["expires_at"] == approvals.NO_EXPIRY
    approvals.decide(hidden["id"], True, now=NOW + timedelta(days=7))
    assert hevy_cards.run_approved(hidden["id"], now=NOW + timedelta(days=7))["status"] == "done"
    assert hevy_cards.same(hevy.routines["r1"], lift_l1()) and hevy_cards.same(hevy.routines["r2"], lift_l2())


def test_a_routine_changed_during_the_deload_week_is_shown_as_a_diff_from_now(hevy):
    _stalled("SQ")
    _stalled("LE")
    [card] = _deload(hevy)
    approvals.decide(card["id"], True, now=NOW)
    hevy_cards.run_approved(card["id"], now=NOW)
    hevy.routines["r1"]["exercises"][1]["rest_seconds"] = 30          # he changed it in the app
    [returned] = hevy_coach.offer_returns(NOW + timedelta(days=7))
    row = approvals.raw(returned)
    assert "You changed Lift L1 during the deload week, so this shows the change from what's there now." \
        in row["detail"]
    assert "- 2. Leg Extension (Machine), rest 30 seconds" in row["detail"]
    entry = next(r for r in row["payload"]["routines"] if r["routine_id"] == "r1")
    assert entry["snapshot"]["exercises"][1]["rest_seconds"] == 30, "compared with what is there now"
    approvals.decide(returned, True, now=NOW + timedelta(days=7))
    assert hevy_cards.run_approved(returned, now=NOW + timedelta(days=7))["status"] == "done"
    assert hevy_cards.same(hevy.routines["r1"], lift_l1())


def test_nothing_returns_without_his_tap(hevy):
    _stalled("SQ")
    _stalled("LE")
    [card] = _deload(hevy)
    approvals.decide(card["id"], True, now=NOW)
    hevy_cards.run_approved(card["id"], now=NOW)
    puts = len(hevy.puts)
    hevy_coach.offer_returns(NOW + timedelta(days=30))
    hevy_cards.run_waiting(now=NOW + timedelta(days=30))
    assert len(hevy.puts) == puts
