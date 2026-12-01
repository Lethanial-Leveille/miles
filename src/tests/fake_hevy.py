"""A stand in for Hevy's routines and workouts, for the piece C tests.

Made up routines and lifts only ("Lift L1" to "L4", "Skill A" holds). Nothing
here reaches the real Hevy: install() replaces every read and write seam and
makes requests.get and requests.put fail the test if anything gets past them.
"""

import copy

import requests

import hevy_cards
import hevy_edit
import hevy_tools

LB = hevy_tools._KG_PER_LB

TEMPLATES = [
    {"id": "SQ", "title": "Squat (Barbell)", "type": "weight_reps", "primary_muscle_group": "quadriceps"},
    {"id": "FSQ", "title": "Front Squat (Barbell)", "type": "weight_reps", "primary_muscle_group": "quadriceps"},
    {"id": "HSQ", "title": "Hack Squat (Machine)", "type": "weight_reps", "primary_muscle_group": "quadriceps"},
    {"id": "LP", "title": "Leg Press (Machine)", "type": "weight_reps", "primary_muscle_group": "quadriceps"},
    {"id": "GS", "title": "Goblet Squat (Dumbbell)", "type": "weight_reps", "primary_muscle_group": "quadriceps"},
    {"id": "BP", "title": "Bench Press (Barbell)", "type": "weight_reps", "primary_muscle_group": "chest"},
    {"id": "DR", "title": "Row (Dumbbell)", "type": "weight_reps", "primary_muscle_group": "upper_back"},
    {"id": "CR", "title": "Row (Cable)", "type": "weight_reps", "primary_muscle_group": "upper_back"},
    {"id": "LE", "title": "Leg Extension (Machine)", "type": "weight_reps", "primary_muscle_group": "quadriceps"},
    {"id": "PU", "title": "Pull Up", "type": "reps_only", "primary_muscle_group": "lats"},
    {"id": "HH", "title": "Skill Hold", "type": "duration", "primary_muscle_group": "shoulders"},
    {"id": "HN", "title": "Skill Negative", "type": "reps_only", "primary_muscle_group": "shoulders"},
    {"id": "PH", "title": "Placeholder Plank", "type": "duration", "primary_muscle_group": "abdominals"},
]
TITLES = {t["id"]: t["title"] for t in TEMPLATES}


def s(lb=None, reps=None, kind="normal", low=None, high=None, seconds=None):
    one = {"type": kind, "weight_kg": lb * LB if lb else None, "reps": reps,
           "distance_meters": None, "duration_seconds": seconds, "custom_metric": None}
    if low:
        one["rep_range"] = {"start": low, "end": high}
    return one


def ex(tid, sets, rest=90, notes=None, superset=None):
    return {"title": TITLES[tid], "exercise_template_id": tid, "superset_id": superset,
            "rest_seconds": rest, "notes": notes, "sets": sets}


def routine(rid, title, exercises, notes=None, folder_id=7):
    return {"id": rid, "title": title, "notes": notes, "folder_id": folder_id,
            "updated_at": "2026-11-20T10:00:00Z", "exercises": exercises}


def lift_l1():
    """A lower day: squat 3 x 5 to 8 at 225, leg extension 2 x 12 to 15 at 150."""
    return routine("r1", "Lift L1", [
        ex("SQ", [s(135, 5, "warmup")] + [s(225, low=5, high=8) for _ in range(3)], rest=180,
           notes="Brace hard."),
        ex("LE", [s(150, low=12, high=15) for _ in range(2)], rest=75),
    ])


def lift_l2():
    """An upper day: bench 3 x 6 to 8 at 185, dumbbell row 3 x 8 to 10 at 60."""
    return routine("r2", "Lift L2", [
        ex("BP", [s(185, low=6, high=8) for _ in range(3)], rest=150),
        ex("DR", [s(60, low=8, high=10) for _ in range(3)]),
    ])


def lift_l3():
    return routine("r3", "Lift L3", [ex("PU", [s(reps=8) for _ in range(3)])])


def workout(wid, rid, start, exercises, end=None):
    return {"id": wid, "routine_id": rid, "start_time": start,
            "end_time": end or start.replace("T15", "T16"), "updated_at": start, "exercises": exercises}


def logged(tid, sets):
    return {"title": TITLES[tid], "exercise_template_id": tid, "sets": sets}


class FakeHevy:
    def __init__(self, *routines):
        self.routines = {r["id"]: copy.deepcopy(r) for r in routines}
        self.workouts = []
        self.puts = []
        self.reads = 0
        self.read_error = None          # an exception raised by the next reads
        self.put_error = None           # an exception raised by the next PUT
        self.mangle = None              # fn(stored routine) applied after a PUT: Hevy saved it wrong
        self.fail_restore = False       # the PUT that puts a backup back fails

    def read(self):
        self.reads += 1
        if self.read_error is not None:
            raise self.read_error
        return copy.deepcopy(list(self.routines.values()))

    def put(self, routine_id, body):
        if self.put_error is not None:
            raise self.put_error
        if self.fail_restore and self.puts:
            raise requests.Timeout("restore failed")
        self.puts.append((routine_id, copy.deepcopy(body)))
        stored = self.routines[routine_id]
        sent = body["routine"]
        stored["title"], stored["notes"] = sent["title"], sent.get("notes")
        stored["exercises"] = [{**copy.deepcopy(e), "title": TITLES.get(e["exercise_template_id"], "?")}
                               for e in sent["exercises"]]
        if self.mangle is not None:
            self.mangle(stored)
            self.mangle = None

    def get(self, path, **params):
        if self.read_error is not None:
            raise self.read_error
        if path == "workouts":
            return {"workouts": copy.deepcopy(self.workouts), "page_count": 1}
        raise AssertionError(f"unexpected Hevy read {path}")


def install(monkeypatch, tmp_path, fake):
    import hevy_coach

    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the network")

    monkeypatch.setattr(requests, "put", refuse)
    monkeypatch.setattr(requests, "get", refuse)
    monkeypatch.setattr(hevy_cards, "_read_routines", fake.read)
    monkeypatch.setattr(hevy_cards, "_put", fake.put)
    monkeypatch.setattr(hevy_cards, "BACKUP_DIR", str(tmp_path / "hevy_backups"))
    monkeypatch.setattr(hevy_edit, "_routines", fake.read)
    monkeypatch.setattr(hevy_edit, "_all_templates", lambda: TEMPLATES)
    monkeypatch.setattr(hevy_tools, "_get", fake.get)
    monkeypatch.setattr(hevy_tools, "_all_pages",
                        lambda path, key, pages: fake.read() if path == "routines" else fake.get(path)[key])
    monkeypatch.setattr(hevy_coach, "_templates", lambda: TEMPLATES)
    monkeypatch.setattr(hevy_cards, "_push", lambda row: None)
    return fake
