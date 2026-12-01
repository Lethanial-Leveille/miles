"""Resume Skill A: one Hevy card puts its exercises back, then the pause ends.

Piece C of docs/work/pause-schedules-coach-contract.md (migration 056).
Skill A is a daily practice paused for an injury. While it was paused, its
exercises came out of his Hevy routines and placeholders went in. The saved
record (hevy_saved_sets, filled by seed v2) lists, per routine, the exercises
to put back (each with its full snapshot, its preceding neighbor's template
id and its index), the placeholders to remove, Skill A's task id and the
phrases he may use for it ("cleared for skill work" style aliases).

A pause whose task has a saved record is never resumed directly: "resume
Skill A", an alias, the check in's yes and the Resume button in Nova all come
here (pauses.RESUME_ROUTES) and get one card, with the full before and after:

1. in each routine, each saved exercise goes right after its neighbor, or at
   its saved index (capped at the end) when the neighbor is gone;
2. each placeholder is removed;
3. a saved exercise already there with the same template is skipped, so
   proposing again restores only what is missing;
4. a placeholder that is already gone is named on the card, and the rest goes
   ahead only if he approves what is shown.

Hevy first, by hevy_cards' apply rules. The pause ends (resumed_by
'approval') only when every routine matches; a partial result keeps the pause
and the card's result says what happened per routine. Once the restore is
whole, a note card suggests an easier first week back (about two thirds of
the last logged hold time, one fewer negative set, for 7 days). The routine
notes stay exactly as saved.
"""

import json
import os
import re
import sqlite3
import uuid
from contextlib import closing

import approvals
import database
import hevy_cards
import hevy_tools
import pauses
import task_changes


def _conn():
    conn = sqlite3.connect(database.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _words(text):
    return " ".join(re.findall(r"[a-z0-9']+", (text or "").casefold()))


def _records(conn, task_ids=None):
    """The saved record rows, their JSON read. A row that cannot be read
    raises pauses.PauseRefused: no guessing what to put back."""
    try:
        rows = conn.execute("SELECT * FROM hevy_saved_sets ORDER BY id").fetchall()
    except sqlite3.OperationalError:
        return []                      # a database before 056
    out = []
    for row in rows:
        if task_ids is not None and row["task_id"] not in task_ids:
            continue
        try:
            record = dict(row, restore=json.loads(row["restore"]), remove=json.loads(row["remove"]),
                          aliases=json.loads(row["aliases"]))
        except (TypeError, ValueError):
            raise pauses.PauseRefused("Nothing was changed. The saved record of what to put back "
                                      "can't be read, so I can't resume it.", "no_record") from None
        out.append(record)
    return out


def alias_task(text):
    """The task id a seeded alias names ("cleared for skill work"), else None."""
    said = _words(text)
    if not said or len(said.split()) > 8:
        return None
    # A check on a database that is not there never makes one.
    if not os.path.exists(database.DB_PATH):
        return None
    try:
        with closing(sqlite3.connect(database.DB_PATH)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT task_id, aliases FROM hevy_saved_sets").fetchall()
    except sqlite3.Error:
        return None
    for row in rows:
        try:
            aliases = json.loads(row["aliases"] or "[]")
        except ValueError:
            continue
        if any(_words(alias) == said for alias in aliases):
            return row["task_id"]
    return None


def _tasks_of(conn, pause):
    if pause["target_kind"] == "task":
        return {pause["target_id"]}
    if pause["target_kind"] == "track":
        return {r[0] for r in conn.execute("SELECT id FROM tasks WHERE track_id = ?", (pause["target_id"],))}
    return set()                       # a group resume is never Skill A's action


def _template_of(item):
    return item["template_id"] if isinstance(item, dict) else item


def _placeholder_name(item):
    return item.get("title") or item["template_id"] if isinstance(item, dict) else item


def _entries(records, routines):
    """[(routine, ops)] and the notices the card shows."""
    entries, notices = [], []
    for record in records:
        routine = routines.get(record["routine_id"])
        title = record.get("routine_title") or record["routine_id"]
        if routine is None:
            notices.append(f"{title} is no longer in Hevy, so nothing goes back into it.")
            continue
        have = {e["exercise_template_id"] for e in routine.get("exercises", [])}
        ops = [{"type": "insert", "exercise": item["exercise"], "after_template_id": item.get("after_template_id"),
                "index": item.get("index", 0)} for item in record["restore"]]
        for item in record["remove"]:
            if _template_of(item) not in have:
                notices.append(f"The placeholder {_placeholder_name(item)} isn't in {routine.get('title')} "
                               "any more. Approve only if the rest below looks right.")
                continue
            ops.append({"type": "remove", "template_id": _template_of(item)})
        entries.append((routine, ops))
    return entries, notices


def _task_title(conn, task_id):
    row = conn.execute("SELECT text FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return row["text"] if row else "that"


def propose(pause_id, now=None):
    """{"approval_id": N} for this pause's restore card, or None when the
    pause has no saved record (it resumes directly). A pending card for the
    same pause is reused. pauses.PauseRefused when Hevy can't be read."""
    with closing(_conn()) as conn:
        found = conn.execute("SELECT * FROM pauses WHERE id = ?", (pause_id,)).fetchone()
        if found is None or found["resumed_at"] is not None:
            return None
        tasks = _tasks_of(conn, found)
        records = _records(conn, tasks) if tasks else []
        if not records:
            return None
        waiting = conn.execute("SELECT id FROM approvals WHERE dedupe_key LIKE ? AND status = 'pending' "
                               "ORDER BY id LIMIT 1", (f"skill_a:{pause_id}:%",)).fetchone()
        if waiting is not None:
            return {"approval_id": waiting["id"]}
        task_id = records[0]["task_id"]
        title = _task_title(conn, task_id)
    try:
        routines = {r["id"]: r for r in hevy_cards.read_routines()}
    except hevy_cards.HevyUnavailable as exc:
        raise pauses.PauseRefused(f"Nothing was changed. {exc.said}", "hevy") from None
    entries, notices = _entries(records, routines)
    # Each proposal is its own card: proposing again after a used or failed
    # one makes a new one with only what is still missing.
    stamp = uuid.uuid4().hex[:12]
    try:
        rows = hevy_cards.propose(
            "skill_a_restore", f"Put {title} back into your routines and resume it", entries,
            hevy_cards.ASKED_TTL, dedupe_key=f"skill_a:{pause_id}:{stamp}", notices=notices,
            extra={"pause_id": pause_id, "task_id": task_id}, keep_empty=True, now=now)
    except hevy_cards.CardTooLarge as exc:
        raise pauses.PauseRefused(str(exc), "too_large") from None
    return {"approval_id": rows[0]["id"]}


def route(pause_id):
    """pauses.RESUME_ROUTES: a pause with a saved record goes to its card."""
    return propose(pause_id)


def restore_complete(records, routines):
    """True when every routine that is still in Hevy holds every saved
    exercise and none of the placeholders."""
    for record in records:
        routine = routines.get(record["routine_id"])
        if routine is None:
            continue
        have = {e["exercise_template_id"] for e in routine.get("exercises", [])}
        if any(item["exercise"]["exercise_template_id"] not in have for item in record["restore"]):
            return False
        if any(_template_of(item) in have for item in record["remove"]):
            return False
    return True


def after_restore(row, ok, now=None):
    """After a restore card ran: end the pause only when every routine
    matches, then make the first week back note. A partial result keeps the
    pause (the card's own result says what happened per routine)."""
    if not ok:
        return False
    payload = row["payload"]
    pause_id, task_id = payload.get("pause_id"), payload.get("task_id")
    with closing(_conn()) as conn:
        pause = conn.execute("SELECT * FROM pauses WHERE id = ?", (pause_id,)).fetchone()
        if pause is None or task_id not in _tasks_of(conn, pause):
            # The pause the card was made for is gone (undone): the card never
            # resumes another item's pause (review, Nov 30 2026).
            return False
        records = _records(conn, {task_id})
        title = _task_title(conn, task_id)
    routines = {r["id"]: r for r in hevy_cards.read_routines()}
    if not restore_complete(records, routines):
        return False
    try:
        with task_changes.origin("app"):
            pauses.resume(pause_id, by="approval")
    except pauses.PauseRefused:
        pass                           # already resumed: nothing to end
    first_week_card(pause_id, title, records, now=now)
    return True


def _last_holds(template_ids):
    """{template id: seconds} from the newest logged session of each."""
    try:
        workouts = hevy_tools._all_pages("workouts", "workouts", hevy_tools._NAME_SEARCH_PAGES)
    except Exception:
        return {}
    held = {}
    for w in sorted(workouts, key=lambda w: w.get("start_time", ""), reverse=True):
        for e in w.get("exercises", []):
            tid = e.get("exercise_template_id")
            if tid in template_ids and tid not in held:
                seconds = max((s.get("duration_seconds") or 0) for s in e.get("sets", [])) if e.get("sets") else 0
                if seconds:
                    held[tid] = seconds
    return held


def first_week_lines(records, holds):
    lines, seen = [], set()
    for record in records:
        for item in record["restore"]:
            exercise = item["exercise"]
            tid, name = exercise["exercise_template_id"], exercise.get("title") or exercise["exercise_template_id"]
            if tid in seen:
                continue
            seen.add(tid)
            working = [s for s in exercise.get("sets", []) if s.get("type") != "warmup"]
            timed = any(s.get("duration_seconds") for s in working)
            if timed:
                last = holds.get(tid)
                if last:
                    lines.append(f"{name}: hold about {round(last * 2 / 3)} seconds, two thirds of your "
                                 f"last {last} second hold.")
                else:
                    lines.append(f"{name}: hold about two thirds of your last logged hold time.")
            if "negative" in name.lower() and len(working) > 1:
                lines.append(f"{name}: {len(working) - 1} sets instead of {len(working)}.")
    return lines


def first_week_card(pause_id, title, records, now=None):
    template_ids = {item["exercise"]["exercise_template_id"] for r in records for item in r["restore"]}
    lines = first_week_lines(records, _last_holds(template_ids))
    summary = f"Your first week back with {title}: go easier for 7 days."
    detail = "\n".join([summary, *lines, "Your routines stay exactly as saved; this is a note only."])
    row, created = approvals.create_card(approvals.NOTE_KIND, summary, detail,
                                         {"card": "first_week", "pause_id": pause_id, "lines": lines},
                                         dedupe_key=f"skill_a_first_week:{pause_id}",
                                         ttl=hevy_cards.COACH_TTL, now=now)
    if created:
        hevy_cards._push(row)
    return row


def register():
    if route not in pauses.RESUME_ROUTES:
        pauses.RESUME_ROUTES.append(route)


register()
