"""Seed v2 (src/seed_v2.py, run by scripts/seed_tracks.py with --key tracks_v2;
contract: docs/work/pause-schedules-coach-contract.md "Seed v2"). Every value
is a fake from the contract (Skill A, Run B, Hard C, Rope D, Lift L1 to L2,
made up targets); the real file is private and is not in this repo."""

import io
import json
import random
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest

import database
import hevy_resume
import media_links
import pauses
import tracks
import tracks_seed
from fake_hevy import ex, s

NOON_UTC = datetime(2026, 11, 25, 17, 0, tzinfo=timezone.utc)      # the seed day is 2026-11-25
MEMORIES = [f"Fake coaching memory number {n} that must never be printed" for n in range(1, 6)]
QUESTION = "Fake check in question that must never be printed"
REASON = "Fake private reason that must never be printed"
TABLES = ("tracks", "tasks", "pauses", "week_plan", "lift_overrides", "hevy_saved_sets", "memories", "seed_runs",
          "task_changes", "pause_notices")


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(database, "_utc_now", lambda: NOON_UTC)
    monkeypatch.setattr(tracks, "RANDOM", random.Random(3))
    media_links._FEEDS.clear()

    def no_network(url, timeout):
        raise AssertionError("network read in a test")
    monkeypatch.setattr(media_links, "FETCH", no_network)


def v1():
    """What v1 already made: plain items with no schedule, category or intensity."""
    return {"seed": "tracks_v1",
            "tasks": [{"title": "Skill A"}, {"title": "Run B"}, {"title": "Hard C"}],
            "slots": [{"kind": "simple", "name": "Podcast C", "title": "Listen to Podcast C"}]}


def backup(tmp_path, routine_id="r2"):
    """The backup the Nov 29 batch wrote: the routine as it was before Skill A came out."""
    routine = {"id": routine_id, "title": "Lift L2", "exercises": [
        ex("BP", [s(reps=8) for _ in range(3)]),
        ex("HH", [s(seconds=30) for _ in range(3)], rest=60, notes="Wrist warm up first."),
        ex("HN", [s(reps=3) for _ in range(4)], rest=120),
        ex("DR", [s(reps=10) for _ in range(3)])]}
    path = tmp_path / "backup_r2.json"
    path.write_text(json.dumps({"routine": routine}))
    return str(path)


def v2(tmp_path):
    return {
        "seed": "tracks_v2",
        "tasks": [
            {"title": "Skill A", "category": "workout", "intensity": "easy"},
            {"title": "Run B", "category": "cardio", "schedule": {"kind": "per_week", "n": 2, "days": [1, 3, 5]}},
            {"title": "Hard C", "category": "cardio", "intensity": "hard",
             "schedule": {"kind": "every_n_days", "n": 3, "anchor": "+0 days"}},
            {"title": "Rope D", "category": "workout", "schedule": {"kind": "weekdays", "days": [2, 4]}}],
        "slots": [{"kind": "simple", "name": "Podcast C", "title": "Not a new title", "category": "reading"}],
        "steps": {"name": "Steps", "target": 8000},
        "weekly_review": {"title": "Weekly review", "weekdays": [7]},
        "pauses": [
            {"task": "Skill A", "resume": "+14 days", "check_in": "+11 days", "check_in_question": QUESTION,
             "reason": REASON},
            {"group": "workouts", "resume": "2026-12-30", "check_in": "2026-12-27"}],
        "week_plan": [
            {"weekday": 1, "position": 1, "kind": "routine", "routine_id": "r1", "routine_title": "Lift L1",
             "body": "upper"},
            {"weekday": 2, "position": 1, "kind": "routine", "routine_id": "r2", "routine_title": "Lift L2",
             "body": "lower"},
            {"weekday": 3, "position": 1, "kind": "task", "item": "Run B", "alt_group": "cardio"},
            {"weekday": 3, "position": 2, "kind": "task", "item": "Hard C", "after": 1}],
        "lift_overrides": [{"template_id": "T1", "equipment": "dumbbell", "one_rir": True},
                           {"template_id": "T2", "one_rir": True}],
        "hevy_saved_sets": [{"task": "Skill A", "routine_id": "r2", "routine_title": "Lift L2",
                             "backup_file": backup(tmp_path), "restore": ["HH", "HN"], "remove": ["PH"],
                             "aliases": ["cleared for skill work"]}],
        "memories": list(MEMORIES),
    }


def write(tmp_path, seed, name="seed.json"):
    path = tmp_path / name
    path.write_text(json.dumps(seed))
    return str(path)


def run(*argv):
    out = io.StringIO()
    code = tracks_seed.main(list(argv), out=out)
    return code, out.getvalue()


def rows(db, sql, *args):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


def counts(db):
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}


def task(db, title):
    [row] = rows(db, "SELECT * FROM tasks WHERE text = ?", title)
    return row


@pytest.fixture
def seeded(db, tmp_path):
    """v1 has run; v2 is written and not yet run."""
    assert run("--file", write(tmp_path, v1()))[0] == 0
    return write(tmp_path, v2(tmp_path), "v2.json")


def test_v2_fills_only_the_new_fields_of_existing_items_and_reports_each(db, seeded):
    before = rows(db, "SELECT id, text, track_id FROM tasks ORDER BY id")
    track_before = rows(db, "SELECT id, name, title, state, item FROM tracks ORDER BY id")
    code, out = run("--file", seeded, "--key", "tracks_v2")
    assert code == 0, out
    after = rows(db, "SELECT id, text, track_id FROM tasks ORDER BY id")
    assert after[:len(before)] == before, "no title, id or track link changed"
    assert rows(db, "SELECT id, name, title, state, item FROM tracks ORDER BY id")[:len(track_before)] == track_before
    run_b, hard_c, skill_a = task(db, "Run B"), task(db, "Hard C"), task(db, "Skill A")
    assert (skill_a["category"], skill_a["intensity"], skill_a["schedule"]) == ("workout", "easy", None)
    assert json.loads(run_b["schedule"]) == {"days": [1, 3, 5], "kind": "per_week", "n": 2}
    assert run_b["weekdays"] is None and run_b["category"] == "cardio"
    assert hard_c["intensity"] == "hard"
    for line in ("Field Skill A: category set", "Field Skill A: intensity set", "Field Run B: schedule set",
                 "Field Run B: category set", "Field Hard C: schedule set", "Field Hard C: intensity set",
                 "Field Podcast C: category set"):
        assert line in out
    assert "Field Skill A: schedule" not in out, "a field the file doesn't carry is not reported"
    [podcast] = rows(db, "SELECT * FROM tracks WHERE name = 'Podcast C'")
    assert podcast["category"] == "reading" and podcast["title"] == "Listen to Podcast C"
    [podcast_task] = rows(db, "SELECT * FROM tasks WHERE track_id = ?", podcast["id"])
    assert podcast_task["category"] == "reading"


def test_a_field_that_already_holds_a_value_is_never_overwritten(db, tmp_path):
    run("--file", write(tmp_path, v1()))
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE tasks SET category = 'reading' WHERE text = 'Skill A'")
        conn.execute("UPDATE tasks SET intensity = 'hard' WHERE text = 'Hard C'")
    seed = v2(tmp_path)
    seed["tasks"][2]["intensity"] = "hard"
    code, out = run("--file", write(tmp_path, seed, "v2.json"), "--key", "tracks_v2")
    assert code == 0
    assert task(db, "Skill A")["category"] == "reading"
    assert "Field Skill A: category left as it is (a different value is stored)" in out
    assert "Field Hard C: intensity already set" in out


def test_new_items_get_their_fields_and_the_old_weekdays_beside_a_schedule(db, seeded):
    run("--file", seeded, "--key", "tracks_v2")
    rope = task(db, "Rope D")
    assert (rope["category"], rope["weekdays"], rope["recurrence"]) == ("workout", "2,4", "daily")
    assert json.loads(rope["schedule"]) == {"days": [2, 4], "kind": "weekdays"}
    review = task(db, "Weekly review")
    assert review["weekdays"] == "7" and review["recurrence"] == "daily"


def test_dates_given_as_offsets_count_from_the_seed_day_and_fixed_dates_stay(db, seeded):
    run("--file", seeded, "--key", "tracks_v2")
    skill, group = rows(db, "SELECT * FROM pauses ORDER BY id")
    assert (skill["target_kind"], skill["start_day"], skill["resume_day"], skill["check_in_day"]) == (
        "task", "2026-11-25", "2026-12-09", "2026-12-06")
    assert (group["target_kind"], group["group_name"], group["start_day"], group["resume_day"],
            group["check_in_day"]) == ("group", "workouts", "2026-11-25", "2026-12-30", "2026-12-27")
    assert json.loads(task(db, "Hard C")["schedule"])["anchor"] == "2026-11-25"


def test_the_seed_day_moves_with_the_run_day(db, tmp_path, monkeypatch):
    run("--file", write(tmp_path, v1()))
    monkeypatch.setattr(database, "_utc_now", lambda: datetime(2026, 12, 1, 17, 0, tzinfo=timezone.utc))
    run("--file", write(tmp_path, v2(tmp_path), "v2.json"), "--key", "tracks_v2")
    skill = rows(db, "SELECT * FROM pauses WHERE target_kind = 'task'")[0]
    assert (skill["start_day"], skill["resume_day"], skill["check_in_day"]) == ("2026-12-01", "2026-12-15", "2026-12-12")


def test_the_pause_is_computed_from_its_dates_and_its_words_are_never_printed(db, seeded):
    code, out = run("--file", seeded, "--key", "tracks_v2")
    assert code == 0
    skill_id = task(db, "Skill A")["id"]
    assert pauses.is_paused("task", skill_id, "2026-11-25") and pauses.is_paused("task", skill_id, "2026-12-08")
    [own] = rows(db, "SELECT * FROM pauses WHERE target_kind = 'task'")
    assert pauses.covers(own, "2026-12-08") and not pauses.covers(own, "2026-12-09"), "back on the resume day"
    assert QUESTION not in out and REASON not in out
    assert rows(db, "SELECT check_in_question, reason_private FROM pauses ORDER BY id")[0] == {
        "check_in_question": QUESTION, "reason_private": REASON}
    assert "Added pause: Skill A, back 2026-12-09, check-in 2026-12-06" in out
    assert counts(db)["pause_notices"] == 0, "nothing was said yet, so the heads up and check in still come"


def test_a_pause_that_is_already_open_is_left_as_it_is(db, tmp_path):
    run("--file", write(tmp_path, v1()))
    pauses.start("task", task(db, "Skill A")["id"], resume_day="2026-12-20")
    code, out = run("--file", write(tmp_path, v2(tmp_path), "v2.json"), "--key", "tracks_v2")
    assert code == 0 and "Skipped pause: Skill A (already there)" in out
    [skill] = rows(db, "SELECT * FROM pauses WHERE target_kind = 'task'")
    assert skill["resume_day"] == "2026-12-20"


def test_the_saved_record_is_built_from_the_backup_file(db, seeded):
    code, out = run("--file", seeded, "--key", "tracks_v2")
    assert code == 0, out
    [record] = rows(db, "SELECT * FROM hevy_saved_sets")
    assert (record["task_id"], record["routine_id"], record["routine_title"]) == (
        task(db, "Skill A")["id"], "r2", "Lift L2")
    restore = json.loads(record["restore"])
    assert [(r["exercise"]["exercise_template_id"], r["after_template_id"], r["index"]) for r in restore] == [
        ("HH", "BP", 1), ("HN", "HH", 2)]
    assert restore[0]["exercise"]["notes"] == "Wrist warm up first.", "the full snapshot, notes included"
    assert json.loads(record["remove"]) == ["PH"] and json.loads(record["aliases"]) == ["cleared for skill work"]
    # The resume reads it as it stands, and the alias finds the task.
    with closing(sqlite3.connect(db.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        [read] = hevy_resume._records(conn)
    assert read["restore"] == restore
    assert hevy_resume.alias_task("cleared for skill work") == task(db, "Skill A")["id"]
    routine = {"id": "r2", "title": "Lift L2", "exercises": [ex("BP", [s(reps=8)]), ex("PH", [s(seconds=45)]),
                                                              ex("DR", [s(reps=10)])]}
    [(_, ops)], notices = hevy_resume._entries([read], {"r2": routine})
    assert [(o["type"], o.get("after_template_id") or o.get("template_id")) for o in ops] == [
        ("insert", "BP"), ("insert", "HH"), ("remove", "PH")] and not notices


def test_a_missing_or_wrong_backup_refuses_before_anything_is_written(db, seeded, tmp_path):
    before = counts(db)
    seed = v2(tmp_path)
    cases = [("backup_file", str(tmp_path / "nope.json")), ("routine_id", "r9"), ("restore", ["HH", "ZZ"])]
    for key, value in cases:
        seed["hevy_saved_sets"][0][key] = value
        code, out = run("--file", write(tmp_path, seed, "bad.json"), "--key", "tracks_v2")
        assert code == 1 and "hevy_saved_sets[0]" in out and "Nothing was written." in out, (key, out)
        assert counts(db) == before
        seed = v2(tmp_path)
    (tmp_path / "junk.json").write_text("not json")
    seed["hevy_saved_sets"][0]["backup_file"] = str(tmp_path / "junk.json")
    assert run("--file", write(tmp_path, seed, "bad.json"), "--key", "tracks_v2")[0] == 1
    assert counts(db) == before


def test_the_week_plan_rows_point_at_ids_and_skip_what_is_there(db, seeded):
    run("--file", seeded, "--key", "tracks_v2")
    plan = rows(db, "SELECT * FROM week_plan ORDER BY weekday, position")
    assert [(p["weekday"], p["position"], p["item_kind"], p["routine_id"], p["body"]) for p in plan[:2]] == [
        (1, 1, "hevy_routine", "r1", "upper"), (2, 1, "hevy_routine", "r2", "lower")]
    assert plan[0]["routine_title"] == "Lift L1" and plan[0]["item_id"] is None
    run_row, hard_row = plan[2], plan[3]
    assert (run_row["item_kind"], run_row["item_id"], run_row["alt_group"]) == ("task", task(db, "Run B")["id"], "cardio")
    assert (hard_row["item_id"], hard_row["after_position"]) == (task(db, "Hard C")["id"], 1)


def test_lift_overrides_hold_the_equipment_and_the_one_rir_flag(db, seeded):
    run("--file", seeded, "--key", "tracks_v2")
    assert rows(db, "SELECT * FROM lift_overrides ORDER BY template_id") == [
        {"template_id": "T1", "equipment": "dumbbell", "one_rir": 1},
        {"template_id": "T2", "equipment": None, "one_rir": 1}]


def test_the_steps_track_and_the_weekly_review_task(db, seeded):
    code, out = run("--file", seeded, "--key", "tracks_v2")
    assert code == 0
    [steps] = rows(db, "SELECT * FROM tracks WHERE kind = 'metric'")
    assert (steps["name"], steps["category"]) == ("Steps", "other")
    assert json.loads(steps["state"]) == {"source": "oura_steps", "target": 8000}
    assert "Added track: Steps" in out and "Added task: Weekly review" in out
    assert rows(db, "SELECT COUNT(*) AS n FROM tasks WHERE track_id = ?", steps["id"])[0]["n"] == 1


def test_five_pending_memories_are_added_and_never_printed(db, seeded):
    code, out = run("--file", seeded, "--key", "tracks_v2")
    assert code == 0 and "Reading memories: 5 added as pending, 0 already there." in out
    assert not any(m in out for m in MEMORIES)
    assert [r["status"] for r in rows(db, "SELECT status FROM memories")] == ["pending"] * 5


def test_a_memory_may_carry_its_own_category(db, tmp_path):
    seed = {"seed": "tracks_v2", "memories": [{"text": MEMORIES[0], "category": "health"}]}
    assert run("--file", write(tmp_path, seed), "--key", "tracks_v2")[0] == 0
    assert rows(db, "SELECT category FROM memories") == [{"category": "health"}]


def test_it_runs_once_and_a_second_run_writes_nothing(db, seeded):
    run("--file", seeded, "--key", "tracks_v2")
    before = counts(db)
    code, out = run("--file", seeded, "--key", "tracks_v2")
    assert code == 0 and out.strip() == "Already seeded on 2026-11-25"
    assert counts(db) == before
    assert counts(db)["task_changes"] == 0, "the seed is never in the undo log"


def test_a_dry_run_writes_nothing_and_the_key_must_match(db, seeded):
    before = counts(db)
    code, out = run("--file", seeded, "--key", "tracks_v2", "--dry-run")
    assert code == 0 and "Dry run: nothing was written." in out and "Field Run B: schedule set" in out
    assert counts(db) == before
    code, out = run("--file", seeded, "--key", "tracks_v3")
    assert code == 1 and "--key" in out and counts(db) == before


def test_the_key_names_a_file_with_no_seed_name(db, tmp_path):
    seed = {"tasks": [{"title": "Rope D", "category": "workout"}]}
    assert run("--file", write(tmp_path, seed), "--key", "tracks_v2")[0] == 0
    assert rows(db, "SELECT name FROM seed_runs") == [{"name": "tracks_v2"}]
    assert run("--file", write(tmp_path, seed, "b.json"))[0] == 1, "without a key or a name it is refused"


@pytest.mark.parametrize("change, field", [
    (lambda s: s["tasks"][0].update(title="<title>"), "tasks[0].title"),
    (lambda s: s["steps"].update(name="<name>"), "steps.name"),
    (lambda s: s["weekly_review"].update(title="title"), "weekly_review.title"),
    (lambda s: s["pauses"][0].update(task="<task>"), "pauses[0].task"),
    (lambda s: s["pauses"][0].update(check_in_question="<question>"), "pauses[0].check_in_question"),
    (lambda s: s["pauses"][0].update(reason=""), "pauses[0].reason"),
    (lambda s: s["week_plan"][0].update(routine_id="<id>"), "week_plan[0].routine_id"),
    (lambda s: s["week_plan"][2].update(item="<item>"), "week_plan[2].item"),
    (lambda s: s["week_plan"][2].update(alt_group="<group>"), "week_plan[2].alt_group"),
    (lambda s: s["lift_overrides"][0].update(template_id="<template>"), "lift_overrides[0].template_id"),
    (lambda s: s["hevy_saved_sets"][0].update(routine_id="<id>"), "hevy_saved_sets[0].routine_id"),
    (lambda s: s["hevy_saved_sets"][0].update(backup_file="<path>"), "hevy_saved_sets[0].backup_file"),
    (lambda s: s["hevy_saved_sets"][0]["remove"].append("<placeholder>"), "hevy_saved_sets[0].remove[1]"),
    (lambda s: s["hevy_saved_sets"][0]["aliases"].append("<alias>"), "hevy_saved_sets[0].aliases[1]"),
    (lambda s: s["memories"].append("<memory>"), "memories[5]")])
def test_a_placeholder_refuses_the_whole_run_naming_the_field(db, seeded, tmp_path, change, field):
    seed = v2(tmp_path)
    change(seed)
    before = counts(db)
    code, out = run("--file", write(tmp_path, seed, "bad.json"), "--key", "tracks_v2")
    assert code == 1 and field in out and "Nothing was written." in out
    assert counts(db) == before


@pytest.mark.parametrize("change, field", [
    (lambda s: s["tasks"][1]["schedule"].update(n=4), "tasks[1]"),                       # 4 a week on 3 days
    (lambda s: s["tasks"][1].update(weekdays=[1]), "tasks[1]"),                          # both forms
    (lambda s: s["tasks"][2]["schedule"].update(n=1), "tasks[2]"),
    (lambda s: s["tasks"][2]["schedule"].update(anchor="soon"), "tasks[2].schedule.anchor"),
    (lambda s: s["tasks"][0].update(category="cooking"), "tasks[0].category"),
    (lambda s: s["tasks"][0].update(intensity="brutal"), "tasks[0].intensity"),
    (lambda s: s.update(passive_track={"name": "passive", "category": "reading"}), "passive_track"),
    (lambda s: s["steps"].update(target=500), "steps.target"),
    (lambda s: s["steps"].update(target="8000"), "steps.target"),
    (lambda s: s["weekly_review"].pop("weekdays"), "weekly_review"),
    (lambda s: s["pauses"][0].update(resume="+0 days"), "pauses[0].resume"),
    (lambda s: s["pauses"][0].update(resume="2026-11-20"), "pauses[0].resume"),
    (lambda s: s["pauses"][0].update(resume="+400 days"), "pauses[0].resume"),
    (lambda s: s["pauses"][0].update(resume="in a bit"), "pauses[0].resume"),
    (lambda s: s["pauses"][0].update(check_in="+14 days"), "pauses[0].check_in"),
    (lambda s: s["pauses"][0].update(check_in=None), "pauses[0].check_in_question"),
    (lambda s: s["pauses"][1].update(group="cooking"), "pauses[1]"),
    (lambda s: s["pauses"][1].update(task="Skill A"), "pauses[1]"),
    (lambda s: s["week_plan"][0].update(weekday=8), "week_plan[0].weekday"),
    (lambda s: s["week_plan"][0].update(body="middle"), "week_plan[0].body"),
    (lambda s: s["week_plan"][0].update(kind="gym"), "week_plan[0].kind"),
    (lambda s: s["week_plan"][3].update(after=9), "week_plan[3].after"),
    (lambda s: s["lift_overrides"][0].update(equipment="kettlebell"), "lift_overrides[0].equipment"),
    (lambda s: s["lift_overrides"].append({"template_id": "T1", "one_rir": True}), "lift_overrides[2]"),
    (lambda s: s["lift_overrides"][1].pop("one_rir"), "lift_overrides[1]"),
    (lambda s: s["hevy_saved_sets"][0].update(restore=[], remove=[]), "hevy_saved_sets[0]"),
    (lambda s: s["hevy_saved_sets"][0].update(remove=["HH"]), "hevy_saved_sets[0]")])
def test_a_bad_value_refuses_the_whole_run_naming_the_field(db, seeded, tmp_path, change, field):
    seed = v2(tmp_path)
    change(seed)
    before = counts(db)
    code, out = run("--file", write(tmp_path, seed, "bad.json"), "--key", "tracks_v2")
    assert code == 1 and field in out and "Nothing was written." in out
    assert counts(db) == before


def test_a_row_that_names_an_unknown_item_rolls_back_everything(db, seeded, tmp_path):
    for section, row in (("week_plan", {"weekday": 5, "position": 1, "kind": "task", "item": "Unknown E"}),
                         ("pauses", {"track": "Unknown E", "resume": "+3 days"}),
                         ("hevy_saved_sets", {"task": "Unknown E", "routine_id": "r2", "restore": ["HH"],
                                              "backup_file": backup(tmp_path)})):
        seed = v2(tmp_path)
        seed[section].append(row)
        before = counts(db)
        code, out = run("--file", write(tmp_path, seed, "bad.json"), "--key", "tracks_v2")
        assert code == 1 and f"{section}[" in out and "Unknown E" in out and "Nothing was written." in out
        assert counts(db) == before, "the tasks, tracks and fields written before the refusal are rolled back"
        assert task(db, "Run B")["category"] is None


def test_a_v2_file_is_refused_on_a_database_without_the_new_tables_and_v1_still_runs(db, tmp_path):
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("DROP TABLE lift_overrides")
    code, out = run("--file", write(tmp_path, v2(tmp_path)), "--key", "tracks_v2")
    assert code == 1 and "has not been migrated" in out and "Nothing was written." in out
    assert run("--file", write(tmp_path, v1(), "v1.json"))[0] == 0


def test_a_v1_file_is_unchanged_by_v2(db, tmp_path):
    """Items in a v1 file that carry none of the new fields are skipped as before."""
    run("--file", write(tmp_path, v1()))
    again = v1()
    again["seed"] = "tracks_v1b"
    code, out = run("--file", write(tmp_path, again, "again.json"))
    assert code == 0 and "Skipped task: Skill A (already there)" in out and "Field" not in out
    assert task(db, "Skill A")["category"] is None


def test_group_and_item_pauses_from_the_seed_are_independent(db, seeded):
    run("--file", seeded, "--key", "tracks_v2")
    assert pauses.is_paused("task", task(db, "Rope D")["id"], "2026-12-01"), "the workouts group covers a workout"
    assert not pauses.is_paused("task", task(db, "Weekly review")["id"], "2026-12-01"), "an 'other' item is not in it"
    assert pauses.is_group_paused("workouts", "2026-12-29") and not pauses.is_group_paused("workouts", "2026-12-30")
