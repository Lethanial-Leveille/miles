"""Seed v2: the part of the one time seed that came with migrations 054 to 056
(contract: docs/work/pause-schedules-coach-contract.md, "Seed v2" and its
build notes). src/tracks_seed.py runs it inside the same transaction as v1.

    scripts/seed_tracks.py --file <seed v2> --key tracks_v2 [--dry-run]

What it adds to v1's file format (every key is optional):

- schedule, category and intensity on any item (slots, tasks, bible,
  proverbs, book_track, weekly_review). An item that already exists keeps its
  title and its progress; only these three fields are filled in, and only
  when empty, each recorded in the report. A field that holds a different
  value is never overwritten.
- "steps", "weekly_review", "pauses", "week_plan", "lift_overrides",
  "hevy_saved_sets" (see the FORMAT section in the contract's build notes).
- every date given as "+N days" or "+N weeks" counts from the seed day, the
  task day the run happens on. A fixed date is used as given.

Like v1 it checks everything before it writes, refuses placeholders, never
migrates, runs once (the seed_runs row), and is not in the undo log. Nothing
in a pause's question or reason, a memory, a note or a backup file is ever
printed; titles and field names are.
"""

import copy
import json
import os
import re
from datetime import date, timedelta

import database
import metrics
import pauses
import schedules
import task_scheduling
import tracks

FIELDS = ("schedule", "category", "intensity")
SECTIONS = ("steps", "weekly_review", "pauses", "week_plan", "lift_overrides", "hevy_saved_sets")
ITEM_LISTS = ("slots", "tasks")
ITEM_SINGLES = ("bible", "proverbs", "book_track")
MAX_BACKUP_BYTES = 5_000_000
EQUIPMENT = ("barbell", "dumbbell", "machine", "cable", "bodyweight")
BODIES = ("upper", "lower", "full")
_OFFSET = re.compile(r"\+([0-9]{1,3}) (day|days|week|weeks)")


def _refuse(text):
    import tracks_seed
    raise tracks_seed.SeedRefused(text)


def _need(value, field):
    import tracks_seed
    return tracks_seed._need_title(value, field)


def seed_day():
    return database.task_day(database.task_clock())


def uses_v2(seed):
    """Whether the file needs the 054 to 056 schema."""
    if any(seed.get(key) is not None for key in SECTIONS):
        return True
    return any(any(spec.get(f) is not None for f in FIELDS) for _where, spec in _items(seed))


def _items(seed):
    for key in ITEM_LISTS:
        for index, spec in enumerate(seed.get(key) or []):
            yield f"{key}[{index}]", spec
    for key in ITEM_SINGLES:
        if seed.get(key) is not None:
            yield key, seed[key]
    if seed.get("weekly_review") is not None:
        yield "weekly_review", seed["weekly_review"]


# ── Days ──

def resolve_day(value, today, field):
    """A fixed YYYY-MM-DD date as given, or "+N days" / "+N weeks" from the
    seed day. Anything else refuses, naming the field."""
    if isinstance(value, str):
        if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            try:
                return date.fromisoformat(value).isoformat()
            except ValueError:
                pass
        else:
            found = _OFFSET.fullmatch(value)
            if found:
                n = int(found.group(1)) * (7 if found.group(2).startswith("week") else 1)
                return (date.fromisoformat(today) + timedelta(days=n)).isoformat()
    _refuse(f"Refused: {field} must be a date (YYYY-MM-DD) or an offset like \"+14 days\".")


# ── Item fields ──

def normalized(spec, where, today):
    """{schedule: stored JSON, category, intensity} for the fields the spec
    carries, or a refusal naming the field."""
    out = {}
    if spec.get("schedule") is not None:
        raw = spec["schedule"]
        if spec.get("weekdays") is not None:
            _refuse(f"Refused: {where} has both weekdays and schedule; send one.")
        if not isinstance(raw, dict):
            _refuse(f"Refused: {where}.schedule must be an object.")
        raw = copy.deepcopy(raw)
        if "anchor" in raw:
            raw["anchor"] = resolve_day(raw["anchor"], today, f"{where}.schedule.anchor")
        try:
            clean = schedules.validate(raw)
        except schedules.ScheduleError as exc:
            _refuse(f"Refused: {where}.schedule: {exc}")
        out["schedule"] = json.dumps(clean, sort_keys=True, separators=(",", ":"))
    if spec.get("category") is not None:
        if spec["category"] not in schedules.CATEGORIES:
            _refuse(f"Refused: {where}.category must be workout, cardio, reading or other.")
        out["category"] = spec["category"]
    if spec.get("intensity") is not None:
        if spec["intensity"] not in schedules.INTENSITIES:
            _refuse(f"Refused: {where}.intensity must be hard or easy.")
        out["intensity"] = spec["intensity"]
    return out


def fill_fields(conn, table, row_id, spec, title, report, today):
    """Fill the empty schedule, category and intensity of one existing task or
    track (and, for a track, of its tasks). Never overwrites, never touches a
    title or progress. Each field is recorded in report["fields"]."""
    want = normalized(spec, title, today)
    if not want:
        return
    row = conn.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()

    def say(name, outcome):
        report["fields"].append(f"{title}: {name} {outcome}")
    if row["archived_at"] is not None:
        for name in want:
            say(name, "left alone (archived)")
        return
    if table == "tasks" and row["recurrence"] is None:
        for name in want:
            say(name, "left alone (does not repeat)")
        return
    for name, value in want.items():
        if row[name] is not None:
            say(name, "already set" if row[name] == value else "left as it is (a different value is stored)")
            continue
        if name == "schedule":
            legacy = schedules.legacy_weekdays(json.loads(value))
            conn.execute(f"UPDATE {table} SET schedule = ?, weekdays = ? WHERE id = ?", (value, legacy, row_id))
            if table == "tracks":
                conn.execute("UPDATE tasks SET schedule = ?, weekdays = ? WHERE track_id = ? AND schedule IS NULL",
                             (value, legacy, row_id))
        else:
            conn.execute(f"UPDATE {table} SET {name} = ? WHERE id = ?", (value, row_id))
            if table == "tracks":
                conn.execute(f"UPDATE tasks SET {name} = ? WHERE track_id = ? AND {name} IS NULL", (value, row_id))
        say(name, "set")


def track_fields(conn, kind, name, spec, report, today, added):
    """After a track was added or found: its fields (an added track gets them
    without a per field line, it is already in the added list)."""
    row = conn.execute("SELECT id FROM tracks WHERE kind = ? AND lower(name) = lower(?)", (kind, name)).fetchone()
    if row is None or not any(spec.get(f) is not None for f in FIELDS):
        return
    scratch = {"fields": []} if added else report
    fill_fields(conn, "tracks", row[0], spec, name, scratch, today)


def write_task(conn, spec, existing, report, what, today):
    """One recurring task: added with its fields, or found (archived rows
    included) and given only its empty fields. existing is v1's list of titles
    and is kept up to date."""
    import tracks_seed
    title = spec["title"].strip()
    for row in conn.execute("SELECT id, text FROM tasks WHERE track_id IS NULL").fetchall():
        if task_scheduling.same_title(title, row["text"]):
            report["skipped"].append(f"{what}: {title}")
            fill_fields(conn, "tasks", row["id"], spec, title, report, today)
            return
    want = normalized(spec, title, today)
    if "schedule" in want:
        weekdays = schedules.legacy_weekdays(json.loads(want["schedule"]))
    else:
        weekdays = database.weekdays_text(tracks_seed._weekdays(spec.get("weekdays"), f"{what}.weekdays"))
    # The 054 columns are named only when set, so a v1 file still runs on a
    # 053 database (review, Nov 30 2026); a v2 field needs 054 (checked first).
    columns = {"text": title, "recurrence": "daily", "created_at": database.task_clock().isoformat(),
               "weekdays": weekdays,
               **{name: want[name] for name in ("schedule", "category", "intensity") if want.get(name) is not None}}
    conn.execute(f"INSERT INTO tasks ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
                 list(columns.values()))
    existing.append(title)
    report["added"].append(f"{what}: {title}")


# ── Validation (no database) ──

def _list(seed, key):
    value = seed.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        _refuse(f"Refused: {key} must be a list.")
    return value


def _target(spec, where):
    keys = [k for k in ("task", "track", "group") if spec.get(k) is not None]
    if len(keys) != 1:
        _refuse(f"Refused: {where} needs exactly one of task, track or group.")
    key = keys[0]
    if key == "group":
        if spec["group"] not in pauses.GROUPS:
            _refuse(f"Refused: {where}.group is not a group I know.")
    else:
        _need(spec[key], f"{where}.{key}")
    return key


def validate(seed):
    today = seed_day()
    for where, spec in _items(seed):
        if not isinstance(spec, dict):
            _refuse(f"Refused: {where} must be an object.")
        normalized(spec, where, today)
    if seed.get("passive_track") is not None and any(seed["passive_track"].get(f) is not None for f in FIELDS):
        _refuse("Refused: passive_track has no task, so it takes no schedule, category or intensity.")
    if seed.get("steps") is not None:
        spec = seed["steps"]
        _need(spec.get("name"), "steps.name")
        target = spec.get("target")
        if type(target) is not int or not metrics.MIN_TARGET <= target <= metrics.MAX_TARGET:
            _refuse(f"Refused: steps.target must be a whole number from {metrics.MIN_TARGET} "
                    f"to {metrics.MAX_TARGET}.")
    if seed.get("weekly_review") is not None:
        spec = seed["weekly_review"]
        _need(spec.get("title"), "weekly_review.title")
        if spec.get("schedule") is None and spec.get("weekdays") is None:
            _refuse("Refused: weekly_review needs weekdays or a schedule (it is a weekly item).")
    for index, spec in enumerate(_list(seed, "pauses")):
        where = f"pauses[{index}]"
        _target(spec, where)
        resume = check_in = None
        if spec.get("resume") is not None:
            resume = resolve_day(spec["resume"], today, f"{where}.resume")
            if resume <= today:
                _refuse(f"Refused: {where}.resume is not after the seed day.")
            if date.fromisoformat(resume) > date.fromisoformat(today) + timedelta(days=pauses.MAX_DAYS_AHEAD):
                _refuse(f"Refused: {where}.resume is more than a year away.")
        if spec.get("check_in") is not None:
            check_in = resolve_day(spec["check_in"], today, f"{where}.check_in")
            if check_in < today or (resume is not None and check_in >= resume):
                _refuse(f"Refused: {where}.check_in must be on or after the seed day and before the resume day.")
        if spec.get("check_in_question") is not None:
            _need(spec["check_in_question"], f"{where}.check_in_question")
            if check_in is None:
                _refuse(f"Refused: {where}.check_in_question needs a check_in day.")
        if spec.get("reason") is not None:
            _need(spec["reason"], f"{where}.reason")
    seen = {}
    rows = _list(seed, "week_plan")
    for index, spec in enumerate(rows):
        where = f"week_plan[{index}]"
        if type(spec.get("weekday")) is not int or not 1 <= spec["weekday"] <= 7:
            _refuse(f"Refused: {where}.weekday must be 1 to 7.")
        if type(spec.get("position")) is not int or spec["position"] < 1:
            _refuse(f"Refused: {where}.position must be a whole number from 1.")
        if spec.get("kind") not in ("routine", "task", "track"):
            _refuse(f"Refused: {where}.kind must be routine, task or track.")
        if spec["kind"] == "routine":
            _need(spec.get("routine_id"), f"{where}.routine_id")
            if spec.get("routine_title") is not None:
                _need(spec["routine_title"], f"{where}.routine_title")
        else:
            _need(spec.get("item"), f"{where}.item")
        if spec.get("body") not in (None,) + BODIES:
            _refuse(f"Refused: {where}.body must be upper, lower or full.")
        if spec.get("alt_group") is not None:
            _need(spec["alt_group"], f"{where}.alt_group")
        seen.setdefault(spec["weekday"], set()).add(spec["position"])
    for index, spec in enumerate(rows):
        after = spec.get("after")
        if after is not None and (after == spec["position"] or after not in seen[spec["weekday"]]):
            _refuse(f"Refused: week_plan[{index}].after must be the position of another row on that day.")
    ids = set()
    for index, spec in enumerate(_list(seed, "lift_overrides")):
        where = f"lift_overrides[{index}]"
        template = _need(spec.get("template_id"), f"{where}.template_id")
        if template in ids:
            _refuse(f"Refused: {where} repeats a template.")
        ids.add(template)
        if spec.get("equipment") not in (None,) + EQUIPMENT:
            _refuse(f"Refused: {where}.equipment is not one of {', '.join(EQUIPMENT)}.")
        if "one_rir" in spec and not isinstance(spec["one_rir"], bool):
            _refuse(f"Refused: {where}.one_rir must be true or false.")
        if spec.get("equipment") is None and not spec.get("one_rir"):
            _refuse(f"Refused: {where} sets nothing (no equipment, no one_rir).")
    for index, spec in enumerate(_list(seed, "hevy_saved_sets")):
        where = f"hevy_saved_sets[{index}]"
        keys = [k for k in ("task", "track") if spec.get(k) is not None]
        if len(keys) != 1:
            _refuse(f"Refused: {where} needs exactly one of task or track.")
        _need(spec[keys[0]], f"{where}.{keys[0]}")
        _need(spec.get("routine_id"), f"{where}.routine_id")
        if spec.get("routine_title") is not None:
            _need(spec["routine_title"], f"{where}.routine_title")
        _need(spec.get("backup_file"), f"{where}.backup_file")
        for key in ("restore", "remove"):
            items = spec.get(key) or []
            if not isinstance(items, list):
                _refuse(f"Refused: {where}.{key} must be a list.")
            for n, item in enumerate(items):
                template = item.get("template_id") if isinstance(item, dict) and key == "remove" else item
                _need(template, f"{where}.{key}[{n}]")
                if isinstance(item, dict) and item.get("title") is not None:
                    _need(item["title"], f"{where}.{key}[{n}].title")
            if len({(i.get("template_id") if isinstance(i, dict) else i) for i in items}) != len(items):
                _refuse(f"Refused: {where}.{key} repeats a template.")
        if not (spec.get("restore") or spec.get("remove")):
            _refuse(f"Refused: {where} restores and removes nothing.")
        for n, alias in enumerate(spec.get("aliases") or []):
            if not re.search(r"[A-Za-z0-9]", _need(alias, f"{where}.aliases[{n}]")):
                _refuse(f"Refused: {where}.aliases[{n}] has no words.")


# ── The backup file (read and checked before anything is written) ──

def _routine_of(data):
    if isinstance(data, dict) and isinstance(data.get("routine"), (dict, list)):
        data = data["routine"]
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    return data if isinstance(data, dict) else None


def check_backups(seed):
    """{index: saved record} built from each backup file: the full snapshot of
    every exercise to put back, its preceding neighbor's template id and its
    index in the saved routine. Refuses, naming the field, when the file is
    missing, unreadable, too big, not the routine, or lacks a template."""
    built = {}
    for index, spec in enumerate(seed.get("hevy_saved_sets") or []):
        where = f"hevy_saved_sets[{index}]"
        path = os.path.expanduser(spec["backup_file"])
        try:
            if not os.path.isfile(path) or os.path.getsize(path) > MAX_BACKUP_BYTES:
                raise OSError
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            _refuse(f"Refused: {where}.backup_file could not be read as a routine backup.")
        routine = _routine_of(data)
        exercises = routine.get("exercises") if routine else None
        if (not isinstance(exercises, list) or not exercises
                or not all(isinstance(e, dict) and isinstance(e.get("exercise_template_id"), str)
                           and e["exercise_template_id"] for e in exercises)):
            _refuse(f"Refused: {where}.backup_file is not a routine backup (it needs exercises with templates).")
        if routine.get("id") is not None and str(routine["id"]) != spec["routine_id"]:
            _refuse(f"Refused: {where}.backup_file is a backup of a different routine.")
        order = [e["exercise_template_id"] for e in exercises]
        restore = []
        for n, template in enumerate(spec.get("restore") or []):
            if order.count(template) != 1:
                _refuse(f"Refused: {where}.restore[{n}] is not in the backup exactly once.")
            at = order.index(template)
            restore.append({"exercise": copy.deepcopy(exercises[at]),
                            "after_template_id": order[at - 1] if at > 0 else None, "index": at})
        restore.sort(key=lambda item: item["index"])
        remove = list(spec.get("remove") or [])
        if {r.get("template_id") if isinstance(r, dict) else r for r in remove} & set(spec.get("restore") or []):
            _refuse(f"Refused: {where} both restores and removes the same template.")
        title = spec.get("routine_title") or routine.get("title")
        built[index] = {"routine_id": spec["routine_id"], "routine_title": title, "restore": restore,
                        "remove": remove, "aliases": list(spec.get("aliases") or [])}
    return built


# ── Writing ──

def _find(conn, spec, where):
    """("task"|"track", id, title) of the one live item the spec names."""
    if spec.get("track") is not None:
        rows = conn.execute("SELECT id, name FROM tracks WHERE archived_at IS NULL AND lower(name) = lower(?)",
                            (spec["track"].strip(),)).fetchall()
        found = [("track", r["id"], r["name"]) for r in rows]
        label = spec["track"]
    else:
        rows = conn.execute("SELECT id, text FROM tasks WHERE archived_at IS NULL AND track_id IS NULL").fetchall()
        found = [("task", r["id"], r["text"]) for r in rows if task_scheduling.same_title(spec["task"], r["text"])]
        label = spec["task"]
    if len(found) != 1:
        _refuse(f"Refused: {where} names {label}, which is {'not an active item' if not found else 'ambiguous'}.")
    return found[0]


def write_steps(conn, seed, report):
    spec = seed.get("steps")
    if spec is None:
        return
    name = spec["name"].strip()
    if conn.execute("SELECT 1 FROM tracks WHERE kind = 'metric' AND lower(name) = lower(?)", (name,)).fetchone():
        report["skipped"].append(f"track: {name}")
        return
    import tracks_seed
    tracks.insert_steps(conn, tracks_seed._NoChange(), name=name, target=spec["target"])
    report["added"].append(f"track: {name}")


def write_pauses(conn, seed, today, report):
    for index, spec in enumerate(seed.get("pauses") or []):
        where = f"pauses[{index}]"
        if spec.get("group") is not None:
            kind, target_id, group, title = "group", None, spec["group"], f"your {spec['group']}"
        else:
            kind, target_id, title = _find(conn, spec, where)
            group = None
        try:
            pauses._target_row(conn, kind, target_id, group)
        except pauses.PauseRefused as exc:
            _refuse(f"Refused: {where}: {str(exc).removeprefix('Nothing was changed. ')}")
        where_sql, args = pauses._same_target(kind, target_id, group)
        if conn.execute(f"SELECT 1 FROM pauses WHERE resumed_at IS NULL AND {where_sql}", args).fetchone():
            report["skipped"].append(f"pause: {title}")
            continue
        resume = resolve_day(spec["resume"], today, f"{where}.resume") if spec.get("resume") is not None else None
        check_in = (resolve_day(spec["check_in"], today, f"{where}.check_in")
                    if spec.get("check_in") is not None else None)
        conn.execute("INSERT INTO pauses (target_kind, target_id, group_name, start_day, resume_day, check_in_day, "
                     "check_in_question, reason_private, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (kind, target_id, group, today, resume, check_in, spec.get("check_in_question"),
                      spec.get("reason"), database.task_clock().isoformat()))
        back = f", back {resume}" if resume else ""
        report["added"].append(f"pause: {title}{back}" + (f", check-in {check_in}" if check_in else ""))


def write_week_plan(conn, seed, report):
    for index, spec in enumerate(seed.get("week_plan") or []):
        where = f"week_plan[{index}]"
        if spec["kind"] == "routine":
            kind, item_id, routine_id, label = "hevy_routine", None, spec["routine_id"].strip(), None
            label = spec.get("routine_title") or routine_id
            same = ("item_kind = 'hevy_routine' AND routine_id = ?", (routine_id,))
        else:
            kind, item_id, label = _find(conn, {spec["kind"]: spec["item"]}, where)
            routine_id = None
            same = ("item_kind = ? AND item_id = ?", (kind, item_id))
        if conn.execute(f"SELECT 1 FROM week_plan WHERE weekday = ? AND {same[0]}",
                        (spec["weekday"],) + same[1]).fetchone():
            report["skipped"].append(f"week plan: {label}, day {spec['weekday']}")
            continue
        conn.execute("INSERT INTO week_plan (weekday, position, item_kind, item_id, routine_id, routine_title, "
                     "body, after_position, alt_group) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (spec["weekday"], spec["position"], kind, item_id, routine_id, spec.get("routine_title"),
                      spec.get("body"), spec.get("after"), spec.get("alt_group")))
        report["added"].append(f"week plan: {label}, day {spec['weekday']}")


def write_lifts(conn, seed, report):
    for spec in seed.get("lift_overrides") or []:
        template = spec["template_id"].strip()
        if conn.execute("SELECT 1 FROM lift_overrides WHERE template_id = ?", (template,)).fetchone():
            report["skipped"].append(f"lift override: {template}")
            continue
        conn.execute("INSERT INTO lift_overrides (template_id, equipment, one_rir) VALUES (?, ?, ?)",
                     (template, spec.get("equipment"), 1 if spec.get("one_rir") else 0))
        report["added"].append(f"lift override: {template}")


def write_saved_sets(conn, seed, backups, report):
    for index, spec in enumerate(seed.get("hevy_saved_sets") or []):
        where = f"hevy_saved_sets[{index}]"
        kind, item_id, title = _find(conn, spec, where)
        if kind == "track":
            row = conn.execute("SELECT id FROM tasks WHERE track_id = ? AND archived_at IS NULL "
                               "ORDER BY (track_role = 'main') DESC, id", (item_id,)).fetchone()
            if row is None:
                _refuse(f"Refused: {where} names {title}, which has no task.")
            item_id = row[0]
        record = backups[index]
        label = f"{title}, {record['routine_title'] or record['routine_id']}"
        if conn.execute("SELECT 1 FROM hevy_saved_sets WHERE task_id = ? AND routine_id = ?",
                        (item_id, record["routine_id"])).fetchone():
            report["skipped"].append(f"saved record: {label}")
            continue
        conn.execute("INSERT INTO hevy_saved_sets (task_id, routine_id, routine_title, restore, remove, aliases, "
                     "created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (item_id, record["routine_id"], record["routine_title"], json.dumps(record["restore"]),
                      json.dumps(record["remove"]), json.dumps(record["aliases"]),
                      database.task_clock().isoformat()))
        report["added"].append(f"saved record: {label}")


def write(conn, seed, backups, report, today):
    """Everything after the items, in an order that lets a later row name an
    earlier one."""
    write_steps(conn, seed, report)
    if seed.get("weekly_review") is not None:
        existing = []
        write_task(conn, seed["weekly_review"], existing, report, "task", today)
    write_pauses(conn, seed, today, report)
    write_week_plan(conn, seed, report)
    write_lifts(conn, seed, report)
    write_saved_sets(conn, seed, backups, report)


REQUIRED = {"tables": ("pauses", "week_plan", "lift_overrides", "hevy_saved_sets"),
            "columns": (("tasks", "schedule"), ("tasks", "category"), ("tasks", "intensity"),
                        ("tracks", "schedule"), ("tracks", "category"), ("tracks", "intensity"))}
