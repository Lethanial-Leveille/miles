"""Editing routines by voice: names matched in code, the change left in Nova
as a hevy_routine_edit card (piece C, migration 056), and only the asked for
exercise changed when he approves it. Made up routines (Lift L1, Lift L2)."""

import copy
from datetime import datetime, timedelta, timezone

import pytest
import requests

import approvals
import hevy_cards
import hevy_edit
import hevy_tools
import pending_action as pa
from tools import ToolNotice

LB = hevy_tools._KG_PER_LB

TEMPLATES = [
    {"id": "HSPN", "title": "Handstand Push Up Negative", "type": "reps_only"},
    {"id": "PIKE", "title": "Pike Pushup", "type": "reps_only"},
    {"id": "HSH", "title": "Handstand Hold", "type": "duration"},
    {"id": "SQB", "title": "Squat (Barbell)", "type": "weight_reps"},
    {"id": "RDL", "title": "Romanian Deadlift (Barbell)", "type": "weight_reps"},
    {"id": "RDLD", "title": "Romanian Deadlift (Dumbbell)", "type": "weight_reps"},
    {"id": "LEXT", "title": "Leg Extension (Machine)", "type": "weight_reps"},
    {"id": "CALF", "title": "Calf Raise (Machine)", "type": "weight_reps"},
]


def _routine():
    return {"id": "r-l1", "title": "Lift L1", "notes": None, "folder_id": 3,
            "updated_at": "2026-11-03T20:00:00Z",
            "exercises": [
                {"index": 0, "title": "Squat (Barbell)", "exercise_template_id": "SQB",
                 "superset_id": None, "rest_seconds": 180, "notes": "belt on top sets",
                 "sets": [
                     {"index": 0, "type": "warmup", "weight_kg": 135 * LB, "reps": 5},
                     {"index": 1, "type": "normal", "weight_kg": 225 * LB, "reps": None,
                      "rep_range": {"start": 4, "end": 6}},
                     {"index": 2, "type": "normal", "weight_kg": 225 * LB, "reps": None,
                      "rep_range": {"start": 4, "end": 6}},
                 ]},
                {"index": 1, "title": "Handstand Push Up Negative", "exercise_template_id": "HSPN",
                 "superset_id": None, "rest_seconds": 120, "notes": None,
                 "sets": [{"index": i, "type": "normal", "weight_kg": None, "reps": 4}
                          for i in range(3)]},
                {"index": 2, "title": "Leg Extension (Machine)", "exercise_template_id": "LEXT",
                 "superset_id": None, "rest_seconds": 90, "notes": None,
                 "sets": [{"index": i, "type": "normal", "weight_kg": 160 * LB, "reps": None,
                           "rep_range": {"start": 12, "end": 15}} for i in range(2)]},
            ]}


class FakeHevy:
    """Routines that change when written, and read back as written."""

    def __init__(self):
        self.routines = {"r-l1": _routine(),
                         "r-l2": {"id": "r-l2", "title": "Lift L2", "notes": None, "folder_id": 3,
                                  "exercises": [
                                      {"title": "Pike Pushup", "exercise_template_id": "PIKE",
                                       "superset_id": None, "rest_seconds": 90, "notes": None,
                                       "sets": [{"type": "normal", "reps": 8}]}]}}
        self.puts = []
        self.read_error = None

    def read(self):
        if self.read_error is not None:
            raise self.read_error
        return copy.deepcopy(list(self.routines.values()))

    def put(self, routine_id, body):
        self.puts.append((routine_id, copy.deepcopy(body)))
        stored = self.routines[routine_id]
        by_id = {t["id"]: t["title"] for t in TEMPLATES}
        stored["title"], stored["notes"] = body["routine"]["title"], body["routine"]["notes"]
        stored["exercises"] = [{**e, "title": by_id[e["exercise_template_id"]]}
                               for e in copy.deepcopy(body["routine"]["exercises"])]


@pytest.fixture
def hevy(monkeypatch, db, tmp_path):
    fake = FakeHevy()

    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the network")

    monkeypatch.setattr(requests, "put", refuse)
    monkeypatch.setattr(hevy_edit, "_routines", fake.read)
    monkeypatch.setattr(hevy_edit, "_all_templates", lambda: TEMPLATES)
    monkeypatch.setattr(hevy_cards, "_read_routines", fake.read)
    monkeypatch.setattr(hevy_cards, "_put", fake.put)
    monkeypatch.setattr(hevy_cards, "BACKUP_DIR", str(tmp_path / "backups"))
    monkeypatch.setattr(hevy_cards, "_push", lambda row: None)
    hevy_edit._BATCH.update(turn=None, approval_id=None)
    pa._pending, pa._turn = None, 0
    pa.begin_turn()
    yield fake
    pa._pending, pa._turn = None, 0
    hevy_edit._BATCH.update(turn=None, approval_id=None)


def _cards():
    return approvals.list_pending()


def _approve(card=None):
    card = card or _cards()[-1]
    approvals.decide(card["id"], True)
    return hevy_cards.run_approved(card["id"])


def _sent(fake, title):
    _, body = fake.puts[-1]
    return next(e for e in body["routine"]["exercises"]
                if e["exercise_template_id"] == {t["title"]: t["id"] for t in TEMPLATES}[title])


# ── Names ──

@pytest.mark.parametrize("said, found", [
    ("pike pushups", ["Pike Pushup"]),
    ("pike push ups", ["Pike Pushup"]),
    ("Pike Pushup", ["Pike Pushup"]),
    ("handstand push up negatives", ["Handstand Push Up Negative"]),
    ("romanian deadlift", ["Romanian Deadlift (Barbell)", "Romanian Deadlift (Dumbbell)"]),
    ("romanian deadlift dumbbell", ["Romanian Deadlift (Dumbbell)"]),
    ("bench press", []),
])
def test_names_match_his_words(said, found):
    assert hevy_edit.match_names(said, [t["title"] for t in TEMPLATES]) == found


# ── A card, never a spoken yes ──

def test_an_edit_makes_a_card_and_writes_nothing(hevy):
    reply = hevy_edit.edit_routine("lift l1", "swap", exercise="handstand push up negative",
                                   new_exercise="pike pushups")
    assert reply.endswith("I've put the change in Nova for you to approve.")
    assert hevy.puts == [] and pa._pending is None
    [card] = _cards()
    assert card["kind"] == "hevy_routine_edit"
    assert card["summary"] == ("In Lift L1, swap Handstand Push Up Negative for Pike Pushup, "
                               "3 sets of 4 reps, resting 2 minutes.")
    assert "- 2. Handstand Push Up Negative, rest 2 minutes" in card["detail"]
    assert "+ 2. Pike Pushup, rest 2 minutes" in card["detail"]
    assert "  1. Squat (Barbell), rest 3 minutes" in card["detail"], "the full before and after"
    created = datetime.fromisoformat(card["created_at"])
    assert datetime.fromisoformat(card["expires_at"]) - created == timedelta(hours=2)
    assert "snapshot" not in str(card["payload"]), "the routine snapshots stay on the Pi"


def test_approving_the_card_applies_it(hevy):
    hevy_edit.edit_routine("lift l1", "swap", exercise="handstand push up negative",
                           new_exercise="pike pushups")
    done = _approve()
    assert done["status"] == "done"
    assert done["result"] == "Updated Lift L1. Refresh routines in the Hevy app."
    assert [s["reps"] for s in _sent(hevy, "Pike Pushup")["sets"]] == [4, 4, 4]


def test_a_skip_does_nothing(hevy):
    hevy_edit.edit_routine("lift l1", "remove", exercise="leg extension")
    card = _cards()[0]
    assert approvals.decide(card["id"], False)["status"] == "skipped"
    assert hevy.puts == []


# ── Only the asked for exercise changes ──

def test_everything_else_goes_back_exactly_as_read(hevy):
    hevy_edit.edit_routine("lift l1", "adjust", exercise="leg extension", sets=3)
    _approve()
    _, body = hevy.puts[-1]
    squat = body["routine"]["exercises"][0]
    assert squat["notes"] == "belt on top sets" and squat["rest_seconds"] == 180
    warm = squat["sets"][0]
    assert (warm["type"], warm["weight_kg"], warm["reps"]) == ("warmup", 135 * LB, 5)
    assert squat["sets"][1]["rep_range"] == {"start": 4, "end": 6}
    assert body["routine"]["title"] == "Lift L1"


def test_rep_range_null_is_never_sent(hevy):
    hevy_edit.edit_routine("lift l1", "adjust", exercise="squat", reps=5)
    _approve()
    for e in hevy.puts[-1][1]["routine"]["exercises"]:
        for s in e["sets"]:
            assert s.get("rep_range", "absent") is not None


def test_adjusting_sets_copies_the_last_working_set_and_keeps_warm_ups(hevy):
    hevy_edit.edit_routine("lift l1", "adjust", exercise="squat", sets=4)
    assert "Change Squat (Barbell) in Lift L1 to 4 sets of 4 to 6 reps at 225 pounds" in _cards()[0]["summary"]
    _approve()
    sets = _sent(hevy, "Squat (Barbell)")["sets"]
    assert [s["type"] for s in sets] == ["warmup", "normal", "normal", "normal", "normal"]


def test_adjusting_weight_and_range(hevy):
    hevy_edit.edit_routine("lift l1", "adjust", exercise="leg extension", weight_lb=170, rep_min=10, rep_max=12)
    assert "to 2 sets of 10 to 12 reps at 170 pounds, resting 1 minute 30 seconds" in _cards()[0]["summary"]


def test_a_swap_clears_the_old_lifts_weight(hevy):
    hevy_edit.edit_routine("lift l1", "swap", exercise="leg extension", new_exercise="calf raise")
    assert "swap Leg Extension (Machine) for Calf Raise (Machine), 2 sets of 12 to 15 reps," in \
        _cards()[0]["summary"]
    _approve()
    assert all("weight_kg" not in s or s["weight_kg"] is None
               for s in _sent(hevy, "Calf Raise (Machine)")["sets"])


def test_a_swap_to_a_timed_hold_needs_seconds(hevy):
    with pytest.raises(ToolNotice, match="timed"):
        hevy_edit.edit_routine("lift l1", "swap", exercise="handstand push up negative",
                               new_exercise="handstand hold")
    hevy_edit.edit_routine("lift l1", "swap", exercise="handstand push up negative",
                           new_exercise="handstand hold", seconds=30)
    assert "3 sets of 30 seconds" in _cards()[0]["summary"]
    _approve()
    assert all("reps" not in s or s["reps"] is None for s in _sent(hevy, "Handstand Hold")["sets"])


def test_adding_needs_reps_and_goes_where_asked(hevy):
    with pytest.raises(ToolNotice, match="how many reps"):
        hevy_edit.edit_routine("lift l1", "add", new_exercise="calf raise")
    hevy_edit.edit_routine("lift l1", "add", new_exercise="calf raise", exercise="squat", rep_min=12, rep_max=15)
    assert "Add Calf Raise (Machine) to Lift L1 after Squat (Barbell), 3 sets of 12 to 15 reps" in \
        _cards()[0]["summary"]
    _approve()
    titles = [e["exercise_template_id"] for e in hevy.puts[-1][1]["routine"]["exercises"]]
    assert titles == ["SQB", "CALF", "HSPN", "LEXT"]


def test_removing_the_last_exercise_is_refused(hevy):
    with pytest.raises(ToolNotice, match="only exercise"):
        hevy_edit.edit_routine("lift l2", "remove", exercise="pike pushup")
    assert _cards() == []


# ── A batch edit makes one card ──

def test_two_changes_in_one_turn_make_one_card_and_both_land(hevy):
    hevy_edit.edit_routine("lift l1", "swap", exercise="handstand push up negative", new_exercise="pike pushups")
    hevy_edit.edit_routine("lift l1", "adjust", exercise="leg extension", weight_lb=170)
    [card] = _cards()
    assert "Change Leg Extension (Machine)" in card["summary"] and "swap Handstand" in card["summary"]
    _approve(card)
    assert len(hevy.puts) == 1
    final = hevy.routines["r-l1"]["exercises"]
    assert [e["title"] for e in final] == ["Squat (Barbell)", "Pike Pushup", "Leg Extension (Machine)"]
    assert final[2]["sets"][0]["weight_kg"] == pytest.approx(170 * LB)


def test_approving_the_first_version_of_a_joined_card_applies_nothing(hevy):
    # Review, Nov 30 2026: the phone showed the card after the first edit; a
    # second edit in the same turn must not ride along on that tap.
    hevy_edit.edit_routine("lift l1", "swap", exercise="handstand push up negative", new_exercise="pike pushups")
    [seen] = _cards()
    hevy_edit.edit_routine("lift l1", "adjust", exercise="leg extension", weight_lb=170)
    with pytest.raises(approvals.ApprovalError) as refused:
        approvals.decide(seen["id"], True)
    assert refused.value.code == 410
    assert hevy.puts == []
    [card] = _cards()
    assert card["id"] != seen["id"]
    assert datetime.fromisoformat(card["expires_at"]) == datetime.fromisoformat(seen["expires_at"])
    assert approvals.get(seen["id"])["status"] == "expired"


def test_a_shown_card_is_never_rewritten_in_place(hevy):
    hevy_edit.edit_routine("lift l1", "remove", exercise="leg extension")
    [card] = _cards()
    raw = approvals.raw(card["id"])
    assert approvals.revise_card(card["id"], "other", "other", raw["payload"]) is False
    assert approvals.raw(card["id"])["summary"] == raw["summary"]


def test_changes_to_two_routines_in_one_turn_make_one_card(hevy):
    hevy_edit.edit_routine("lift l1", "adjust", exercise="leg extension", weight_lb=170)
    hevy_edit.edit_routine("lift l2", "adjust", exercise="pike pushup", reps=10)
    [card] = _cards()
    assert card["payload"]["routines"] == ["Lift L1", "Lift L2"]
    assert _approve(card)["result"] == "Updated Lift L1 and Lift L2. Refresh routines in the Hevy app."


def test_the_next_turn_makes_a_new_card(hevy):
    hevy_edit.edit_routine("lift l1", "adjust", exercise="leg extension", weight_lb=170)
    pa.begin_turn()
    hevy_edit.edit_routine("lift l1", "adjust", exercise="squat", sets=4)
    assert len(_cards()) == 2


def test_a_change_made_in_the_app_meanwhile_refuses_the_card(hevy):
    hevy_edit.edit_routine("lift l1", "adjust", exercise="leg extension", weight_lb=170)
    hevy.routines["r-l1"]["exercises"][0]["notes"] = "pause the first rep"
    done = _approve()
    assert done["status"] == "failed"
    assert done["result"] == ("Your routine changed in Hevy since this was proposed. Nothing was changed. "
                              "I can propose it again.")
    assert hevy.puts == []


# ── Ambiguity, nonsense and Hevy errors are refused, never guessed ──

def test_several_matches_ask_which(hevy):
    with pytest.raises(ToolNotice, match="Romanian Deadlift \\(Barbell\\), Romanian Deadlift \\(Dumbbell\\)"):
        hevy_edit.edit_routine("lift l1", "swap", exercise="squat", new_exercise="romanian deadlift")
    assert _cards() == []


def test_an_unknown_exercise_is_asked_about(hevy):
    with pytest.raises(ToolNotice, match="no Hevy exercise called bench press"):
        hevy_edit.edit_routine("lift l1", "add", new_exercise="bench press", reps=5)


@pytest.mark.parametrize("error, said", [
    (requests.Timeout("slow"), "Nothing was changed. Hevy didn't answer in time."),
    (requests.HTTPError(response=type("R", (), {"status_code": 401})()), "Nothing was changed. Hevy refused the key."),
    (requests.HTTPError(response=type("R", (), {"status_code": 429})()),
     "Nothing was changed. Hevy asked to slow down. Try again in a minute."),
])
def test_a_hevy_error_before_any_write_is_said(hevy, error, said):
    hevy.read_error = error
    with pytest.raises(ToolNotice) as raised:
        hevy_edit.edit_routine("lift l1", "remove", exercise="leg extension")
    assert str(raised.value) == said
    assert _cards() == []


@pytest.mark.parametrize("args", [
    {"sets": 0}, {"sets": 11}, {"rep_min": 8}, {"rep_min": 8, "rep_max": 6},
    {"reps": 5, "rep_min": 4, "rep_max": 6}, {"weight_lb": -5}, {"reps": 0},
])
def test_impossible_numbers_are_refused_before_anything_is_read(hevy, args):
    with pytest.raises(ToolNotice):
        hevy_edit.edit_routine("lift l1", "adjust", exercise="squat", **args)


def test_adjust_with_nothing_to_change_asks(hevy):
    with pytest.raises(ToolNotice, match="what to change"):
        hevy_edit.edit_routine("lift l1", "adjust", exercise="squat")


def test_the_card_expires_after_two_hours(hevy):
    hevy_edit.edit_routine("lift l1", "remove", exercise="leg extension")
    card = _cards()[0]
    later = datetime.now(timezone.utc) + timedelta(hours=2, minutes=1)
    with pytest.raises(approvals.ApprovalError) as refused:
        approvals.decide(card["id"], True, now=later)
    assert refused.value.code == 410 and str(refused.value) == "Nothing was changed. That card expired."
