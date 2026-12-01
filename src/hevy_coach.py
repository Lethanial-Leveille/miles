"""The progression coach: suggestions as cards, never a write of its own.

Piece C of docs/work/pause-schedules-coach-contract.md (migration 056). It
runs from the miles-hevy timer every 15 minutes (hevy_progress.run) and looks
at each new workout once, recorded in hevy_progressions. Every suggestion is
its own card in Nova with Approve and Skip; a skip is remembered for that
suggestion and that workout (the card's dedupe key), so it is not offered
again for it. Nothing here writes to Hevy: an approved card is applied by
hevy_cards.py.

What it reads, per lift in the workout that is also in the routine:

- the target: the routine set's rep range, or its reps when it has none;
- the equipment: the title's suffix, (Barbell), (Dumbbell), (Machine) or
  (Cable), else bodyweight, unless lift_overrides says otherwise;
- the side: the routine's week_plan row (lower, else the upper increments);
- whether it is a one rep in reserve lift (lift_overrides.one_rir).

What it suggests:

- **Progress** (double progression): every working set at the top of its
  range. The next weight: +10 lb lower body barbell, +5 lb upper body
  barbell, the next dumbbell, +10 lb on a machine or cable.
- **Stall:** three counted sessions in a row at the same weight, total reps
  not rising and never at the top. First a note card (OK only), then, if the
  next counted session still stalls, a 10% reset card and a swap card.
- A one rep in reserve lift's session within one rep of the top is not
  counted: it neither adds to a stall nor resets it.
- **Deload:** at least half the coached lifts stalled at once, or six weeks
  of unpaused training since the last deload (or since coaching started).
  Declined, it waits until eight weeks. During the deload week no session is
  counted and no card is made. Approving it makes the return card, shown
  seven days later, which puts the routines back as they were.

A workout on a day the workouts group is paused, or with no routine, is
recorded and skipped. Lifts not in the routine are ignored.
"""

import datetime
import math
import sqlite3
from contextlib import closing

import approvals
import database
import hevy_cards
import hevy_tools
import pauses

LB_PER_KG = 1 / hevy_tools._KG_PER_LB
KG_PER_LB = hevy_tools._KG_PER_LB

# Only workouts this recent are judged, so months of history are never coached
# the day this starts (as the old automatic raise did).
WINDOW = datetime.timedelta(days=3)
DELOAD_WEEKS = 6
DELOAD_WEEKS_AFTER_DECLINE = 8
DELOAD_DAYS = 7
# A lift counts as coached when it had a counted session this recently.
COACHED_WITHIN = datetime.timedelta(days=21)
STALL_SESSIONS = 3
RESET = 0.9
DELOAD_WEIGHT = 0.8
MAX_SWAP_CHOICES = 3

_SUFFIX = {"(barbell)": "barbell", "(dumbbell)": "dumbbell", "(machine)": "machine", "(cable)": "cable"}


def _conn():
    conn = sqlite3.connect(database.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _utc(now=None):
    return now or datetime.datetime.now(datetime.timezone.utc)


def _iso(dt):
    return dt.astimezone(datetime.timezone.utc).isoformat(timespec="seconds")


def _task_day_of(iso):
    local = hevy_tools._local(iso, database.TASK_ZONE).replace(tzinfo=None)
    return database.task_day(local)


# ── What a lift is ──

def equipment_of(title):
    lowered = (title or "").lower()
    for suffix, kind in _SUFFIX.items():
        if lowered.endswith(suffix) or suffix in lowered:
            return kind
    return "bodyweight"


def lift_info(conn, exercise, routine_id):
    """{"equipment", "side", "one_rir"} for one routine exercise."""
    tid = exercise["exercise_template_id"]
    override = conn.execute("SELECT equipment, one_rir FROM lift_overrides WHERE template_id = ?",
                            (tid,)).fetchone()
    equipment = (override["equipment"] if override and override["equipment"] else
                 equipment_of(exercise.get("title")))
    body = conn.execute("SELECT body FROM week_plan WHERE item_kind = 'hevy_routine' AND routine_id = ? "
                        "AND body IS NOT NULL ORDER BY weekday, position LIMIT 1", (routine_id,)).fetchone()
    side = "lower" if body and body["body"] == "lower" else "upper"
    return {"equipment": equipment, "side": side, "one_rir": bool(override and override["one_rir"])}


def step_of(info, title, lb):
    """The lift's loading step in pounds, which every weight is rounded to."""
    if info["equipment"] in ("machine", "cable"):
        return 10
    if info["equipment"] == "dumbbell":
        return 10 if hevy_tools._is_a_pair(title, lb) else 5
    return 5


def increment_of(info, title, lb):
    """Pounds to add when every set reached the top, or None (bodyweight)."""
    if info["equipment"] == "barbell":
        return 10 if info["side"] == "lower" else 5
    if info["equipment"] == "dumbbell":
        return hevy_tools._increment(title, lb)
    if info["equipment"] in ("machine", "cable"):
        return 10
    return None


def round_to_step(lb, step):
    """To the nearest step, a half step going down (the lighter choice), and
    never below one step."""
    return max(step, math.ceil(lb / step - 0.5) * step)


def to_kg(lb):
    return lb * KG_PER_LB


# ── Reading one lift's session ──

def judge(working_sets, routine_sets):
    """{"weight_kg", "lb", "total_reps", "top", "within_one", "high"} or None
    when the routine sets no rep target (a timed hold)."""
    count, rep_range = hevy_tools._planned(routine_sets)
    if rep_range:
        high = rep_range["end"]
    else:
        planned = [s.get("reps") for s in routine_sets if s.get("type") != "warmup" and s.get("reps")]
        if not planned:
            return None
        high = max(planned)
    weight = hevy_tools.working_weight(working_sets)
    at_weight = [s for s in working_sets if (s.get("weight_kg") or 0) == weight and s.get("reps")]
    full = len(at_weight) >= max(count, 1)
    return {"weight_kg": weight or None, "lb": hevy_tools.pounds(weight),
            "total_reps": sum(s["reps"] for s in at_weight),
            "top": full and all(s["reps"] >= high for s in at_weight),
            "within_one": full and all(s["reps"] >= high - 1 for s in at_weight),
            "high": high}


def stall_streak(conn, template_id):
    """(sessions in the current stall, the workout id it started at). Counted
    sessions only, newest first: the run keeps the same weight, total reps
    never rise, and none reached the top."""
    rows = conn.execute("SELECT workout_id, weight_kg, total_reps, top FROM hevy_coach_sessions "
                        "WHERE template_id = ? AND outcome = 'counted' ORDER BY workout_start DESC",
                        (template_id,)).fetchall()
    if not rows or rows[0]["top"]:
        return 0, None
    streak, start = 1, rows[0]["workout_id"]
    for newer, older in zip(rows, rows[1:]):
        if older["top"] or _kg_key(older["weight_kg"]) != _kg_key(newer["weight_kg"]) \
                or newer["total_reps"] > older["total_reps"]:
            break
        streak += 1
        start = older["workout_id"]
    return streak, start


def _kg_key(kg):
    return round(kg or 0, 3)


def _record_session(conn, workout, routine_id, template_id, judged, outcome):
    conn.execute("INSERT OR IGNORE INTO hevy_coach_sessions (workout_id, workout_start, routine_id, template_id, "
                 "weight_kg, total_reps, top, outcome) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                 (workout["id"], workout["start_time"], routine_id, template_id, judged["weight_kg"],
                  judged["total_reps"], int(judged["top"]), outcome))


# ── The clock ──

def _event_at(conn, kind):
    row = conn.execute("SELECT at FROM hevy_coach_events WHERE kind = ? ORDER BY at DESC, id DESC LIMIT 1",
                       (kind,)).fetchone()
    return datetime.datetime.fromisoformat(row["at"]) if row else None


def ensure_started(now=None):
    with closing(_conn()) as conn, conn:
        if _event_at(conn, "started") is None:
            conn.execute("INSERT INTO hevy_coach_events (kind, at) VALUES ('started', ?)", (_iso(_utc(now)),))


def in_deload_week(conn, moment):
    started = _event_at(conn, "deload_started")
    return started is not None and started <= moment < started + datetime.timedelta(days=DELOAD_DAYS)


def unpaused_days(conn, since, until):
    """Days from since to until (dates) on which the workouts group was not paused."""
    day, count = since, 0
    while day < until:
        if not pauses.is_group_paused("workouts", day.isoformat(), conn):
            count += 1
        day += datetime.timedelta(days=1)
    return count


# ── Cards ──

def _pending_with_prefix(conn, prefix):
    return conn.execute("SELECT 1 FROM approvals WHERE dedupe_key LIKE ? AND status = 'pending' LIMIT 1",
                        (prefix + "%",)).fetchone() is not None


def _note(summary, why, payload, key, now):
    detail = summary + (f"\nWhy: {why}" if why else "")
    row, created = approvals.create_card(approvals.NOTE_KIND, summary, detail, dict(payload, why=why),
                                         dedupe_key=key, ttl=hevy_cards.COACH_TTL, now=now)
    if created:
        hevy_cards._push(row)
    return [row] if created else []


def _raise_card(conn, workout, routine, exercise, judged, info, now):
    tid, title = exercise["exercise_template_id"], exercise["title"]
    lb = judged["lb"]
    step = increment_of(info, title, lb or 0)
    if not lb or step is None:
        return []
    new_lb = lb + step
    if info["equipment"] == "dumbbell" and hevy_tools._at_cap(title, lb, new_lb):
        return []
    planned_lb = hevy_tools.pounds(hevy_tools.working_weight(
        [s for s in exercise["sets"] if s.get("type") != "warmup"]))
    if planned_lb is not None and planned_lb >= new_lb:
        return []                 # already there (raised by hand)
    if _pending_with_prefix(conn, f"coach:raise:{tid}:"):
        return []
    day = _task_day_of(workout["start_time"])
    why = f"Every working set reached {judged['high']} reps at {lb:g} pounds on {day}."
    summary = f"Raise {title} in {routine['title']} to {new_lb:g} pounds"
    ops = [{"type": "set_working", "template_id": tid, "weight_kg": to_kg(new_lb)}]
    return hevy_cards.propose("coach_raise", summary, [(routine, ops)], hevy_cards.COACH_TTL,
                              dedupe_key=f"coach:raise:{tid}:{workout['id']}", why=why, now=now)


def _reset_card(conn, workout, routine, exercise, judged, info, streak, now):
    tid, title = exercise["exercise_template_id"], exercise["title"]
    lb = judged["lb"]
    if not lb or _pending_with_prefix(conn, f"coach:reset:{tid}:"):
        return []
    new_lb = round_to_step(lb * RESET, step_of(info, title, lb))
    if new_lb >= lb:
        return []
    why = f"{title} has stalled {streak} sessions at {lb:g} pounds."
    summary = f"Reset {title} in {routine['title']} to {new_lb:g} pounds (10% lighter)"
    ops = [{"type": "set_working", "template_id": tid, "weight_kg": to_kg(new_lb)}]
    return hevy_cards.propose("coach_reset", summary, [(routine, ops)], hevy_cards.COACH_TTL,
                              dedupe_key=f"coach:reset:{tid}:{workout['id']}", why=why, now=now)


def _templates():
    import hevy_edit
    return hevy_edit._all_templates()


def swap_choices(exercise, routine, templates):
    """Up to three templates with the same main muscle and the same logging
    type, not already in the routine, by title."""
    by_id = {t["id"]: t for t in templates}
    current = by_id.get(exercise["exercise_template_id"])
    if not current or not current.get("primary_muscle_group"):
        return []
    have = {e["exercise_template_id"] for e in routine["exercises"]}
    fits = [t for t in templates if t.get("primary_muscle_group") == current["primary_muscle_group"]
            and t.get("type") == current.get("type") and t["id"] not in have]
    return sorted(fits, key=lambda t: t["title"])[:MAX_SWAP_CHOICES]


def _swap_card(conn, workout, routine, exercise, streak, now):
    tid, title = exercise["exercise_template_id"], exercise["title"]
    if _pending_with_prefix(conn, f"coach:swap:{tid}:"):
        return []
    try:
        choices = swap_choices(exercise, routine, _templates())
    except Exception as exc:
        print(f"coach: templates unreadable ({type(exc).__name__}); no swap card", flush=True)
        return []
    if not choices:
        return []
    options = [t["title"] for t in choices]
    ops_by_choice = {t["title"]: [{"type": "swap", "template_id": tid, "new_template_id": t["id"],
                                   "new_title": t["title"]}] for t in choices}
    why = f"{title} has stalled {streak} sessions."
    summary = f"Swap {title} in {routine['title']} for a variation"
    blocks = []
    for option in options:
        target = hevy_cards.apply_ops(routine, ops_by_choice[option])
        blocks.append(f"If you pick {option}:\n" + "\n".join(hevy_cards.diff_lines(routine, target)))
    detail = f"{summary}\nWhy: {why}\nChoices: {', '.join(options)}\n\n" + "\n\n".join(blocks)
    payload = {"card": "coach_swap", "why": why, "options": options,
               "routines": [{"routine_id": routine["id"], "title": routine["title"], "snapshot": routine,
                             "ops": [], "ops_by_choice": ops_by_choice}]}
    try:
        row, created = approvals.create_card(approvals.HEVY_KIND, summary, detail, payload,
                                             dedupe_key=f"coach:swap:{tid}:{workout['id']}",
                                             ttl=hevy_cards.COACH_TTL, now=now)
    except ValueError:
        return []                 # too long to show whole: not offered
    if created:
        hevy_cards._push(row)
    return [row] if created else []


# ── One workout ──

def _seen(workout, routine, kind):
    database.record_hevy_progression(workout, routine or {"id": workout.get("routine_id") or "",
                                                          "title": ""}, [], kind=kind)


def coach_workout(workout, routines, now=None):
    """The cards one workout earned. The workout is recorded as seen."""
    now = _utc(now)
    if not workout.get("routine_id"):
        _seen(workout, None, "coach_skipped")
        return []
    day = _task_day_of(workout["start_time"])
    routine = routines.get(workout["routine_id"])
    with closing(_conn()) as conn:
        paused = pauses.is_group_paused("workouts", day, conn)
    if paused or routine is None:
        _seen(workout, routine, "coach_skipped")
        return []
    started = datetime.datetime.fromisoformat(workout["start_time"].replace("Z", "+00:00"))
    planned = {e["exercise_template_id"]: e for e in routine.get("exercises", [])}
    made, todo = [], []
    with closing(_conn()) as conn, conn:
        deload = in_deload_week(conn, started)
        for e in workout.get("exercises", []):
            exercise = planned.get(e["exercise_template_id"])
            if exercise is None:
                continue
            working = [s for s in e.get("sets", []) if s.get("type") != "warmup"]
            judged = judge(working, exercise.get("sets", [])) if working else None
            if judged is None:
                continue
            info = lift_info(conn, exercise, routine["id"])
            if deload:
                _record_session(conn, workout, routine["id"], exercise["exercise_template_id"], judged,
                                "deload_week")
                continue
            if info["one_rir"] and not judged["top"] and judged["within_one"]:
                _record_session(conn, workout, routine["id"], exercise["exercise_template_id"], judged,
                                "skipped_1rir")
                continue
            _record_session(conn, workout, routine["id"], exercise["exercise_template_id"], judged, "counted")
            todo.append((exercise, judged, info))
    with closing(_conn()) as conn:
        for exercise, judged, info in todo:
            tid, title = exercise["exercise_template_id"], exercise["title"]
            if judged["top"]:
                made += _raise_card(conn, workout, routine, exercise, judged, info, now)
                continue
            streak, start = stall_streak(conn, tid)
            if streak == STALL_SESSIONS:
                made += _note(f"{title} has stalled {STALL_SESSIONS} sessions. Check sleep and food this week.",
                              (f"Three sessions in a row at {judged['lb']:g} pounds with no more reps."
                               if judged["lb"] else "Three sessions in a row with no more reps."),
                              {"card": "stall_note", "template_id": tid},
                              f"coach:stall_note:{tid}:{start}", now)
            elif streak > STALL_SESSIONS:
                made += _reset_card(conn, workout, routine, exercise, judged, info, streak, now)
                made += _swap_card(conn, workout, routine, exercise, streak, now)
    _seen(workout, routine, "coach")
    return made


# ── Deload ──

def _deload_entries(conn, routines):
    entries = []
    for routine in routines.values():
        ops = []
        for e in routine.get("exercises", []):
            working = [s for s in e.get("sets", []) if s.get("type") != "warmup"]
            if not working:
                continue
            op = {"type": "set_working", "template_id": e["exercise_template_id"],
                  "count": math.ceil(len(working) / 2)}
            lb = hevy_tools.pounds(hevy_tools.working_weight(working))
            if lb:
                info = lift_info(conn, e, routine["id"])
                op["weight_kg"] = to_kg(round_to_step(lb * DELOAD_WEIGHT, step_of(info, e["title"], lb)))
            ops.append(op)
        if ops:
            entries.append((routine, ops))
    return entries


def deload_due(conn, now):
    """The why of a due deload, or None."""
    if in_deload_week(conn, now) or _pending_with_prefix(conn, "coach:deload:") \
            or _pending_with_prefix(conn, "coach:deload_return:"):
        return None
    reference = _event_at(conn, "deload_started") or _event_at(conn, "started") or now
    declined = conn.execute("SELECT 1 FROM approvals WHERE dedupe_key LIKE 'coach:deload:%' AND "
                            "status = 'skipped' AND created_at >= ? LIMIT 1", (_iso(reference),)).fetchone()
    today = datetime.date.fromisoformat(database.task_day(now.astimezone(database.TASK_ZONE).replace(tzinfo=None)))
    since = datetime.date.fromisoformat(database.task_day(
        reference.astimezone(database.TASK_ZONE).replace(tzinfo=None)))
    weeks = unpaused_days(conn, since, today) / 7
    if weeks >= (DELOAD_WEEKS_AFTER_DECLINE if declined else DELOAD_WEEKS):
        return f"{int(weeks)} weeks of training since the last deload."
    if declined:
        return None
    recent = _iso(now - COACHED_WITHIN)
    coached = [r[0] for r in conn.execute(
        "SELECT DISTINCT template_id FROM hevy_coach_sessions WHERE outcome = 'counted' AND workout_start >= ?",
        (recent,))]
    stalled = [t for t in coached if stall_streak(conn, t)[0] >= STALL_SESSIONS]
    if coached and 2 * len(stalled) >= len(coached):
        return f"{len(stalled)} of {len(coached)} coached lifts have stalled at once."
    return None


def maybe_deload(routines, now=None):
    now = _utc(now)
    with closing(_conn()) as conn:
        why = deload_due(conn, now)
        if why is None:
            return []
        entries = _deload_entries(conn, routines)
    if not entries:
        return []
    day = database.task_day(now.astimezone(database.TASK_ZONE).replace(tzinfo=None))
    try:
        return hevy_cards.propose("deload", "Deload week: half the working sets at 80% weight, for one week",
                                  entries, hevy_cards.COACH_TTL, dedupe_key=f"coach:deload:{day}", why=why,
                                  now=now)
    except hevy_cards.CardTooLarge as exc:
        print(f"coach: deload card not made ({exc})", flush=True)
        return []


def after_deload(row, outcomes, now=None):
    """An approved deload: its week starts, and the return card is made now,
    hidden until seven days later (contract: no expiry until acted on)."""
    now = _utc(now)
    updated = {rid for rid, _, state in outcomes if state == "updated"}
    if not updated:
        return None
    pre = {r["routine_id"]: r["snapshot"] for r in row["payload"].get("routines", [])
           if r["routine_id"] in updated}
    targets = {r["routine_id"]: r["target"] for r in row["payload"].get("routines", [])
               if r["routine_id"] in updated}
    with closing(_conn()) as conn, conn:
        # Run again by the timer when the first try stopped part way: the
        # week starts once.
        if conn.execute("SELECT 1 FROM hevy_coach_events WHERE kind = 'deload_started' AND approval_id = ?",
                        (row["id"],)).fetchone() is None:
            conn.execute("INSERT INTO hevy_coach_events (kind, at, approval_id) VALUES ('deload_started', ?, ?)",
                         (_iso(now), row["id"]))
    summary = "Put your routines back as they were before the deload."
    payload = {"card": "deload_return", "offer_at": _iso(now + datetime.timedelta(days=DELOAD_DAYS)),
               "offered": False, "pre": pre, "deload_targets": targets, "routines": []}
    returned, _ = approvals.create_card(approvals.HEVY_KIND, summary, summary, payload,
                                        dedupe_key=f"coach:deload_return:{row['id']}", ttl=None, now=now)
    return returned


def offer_returns(now=None):
    """Show each return card whose week is over, refreshed against what is in
    Hevy now: a routine he changed during the week shows the change from what
    is there now, never overwritten blind."""
    now = _utc(now)
    with closing(_conn()) as conn:
        rows = conn.execute("SELECT id FROM approvals WHERE kind = ? AND status = 'pending' AND "
                            "dedupe_key LIKE 'coach:deload_return:%'", (approvals.HEVY_KIND,)).fetchall()
    offered = []
    for (approval_id,) in rows:
        row = approvals.raw(approval_id)
        payload = row["payload"]
        if payload.get("offered") or datetime.datetime.fromisoformat(payload["offer_at"]) > now:
            continue
        routines = {r["id"]: r for r in hevy_cards.read_routines()}
        entries, notices = [], []
        for rid, snapshot in payload["pre"].items():
            current = routines.get(rid)
            if current is None:
                notices.append(f"{snapshot.get('title')} is no longer in Hevy, so it isn't part of this.")
                continue
            if not hevy_cards.same(current, payload["deload_targets"].get(rid, current)):
                notices.append(f"You changed {current.get('title')} during the deload week, so this shows "
                               "the change from what's there now.")
            entries.append((current, [{"type": "restore", "routine": snapshot}]))
        summary = row["summary"]
        detail, new_payload = hevy_cards.build("deload_return", summary, entries, notices=notices,
                                               extra={"offer_at": payload["offer_at"], "offered": True,
                                                      "pre": payload["pre"],
                                                      "deload_targets": payload["deload_targets"]})
        if len(detail) > approvals.MAX_DETAIL_CHARS:
            # One card per routine, each its own return card, shown now.
            for current, ops in entries:
                hevy_cards.propose("deload_return", f"{summary} ({current.get('title')})", [(current, ops)],
                                   None, dedupe_key=f"coach:deload_return_part:{approval_id}:{current['id']}",
                                   now=now)
            # The whole card is replaced by its parts: shown, then set aside.
            approvals.revise_card(approval_id, summary, summary, dict(new_payload, routines=[], split=True))
            approvals.decide(approval_id, False, now=now)
            continue
        if approvals.revise_card(approval_id, summary, detail, new_payload):
            hevy_cards._push(approvals.raw(approval_id))
            offered.append(approval_id)
    return offered


# ── The timer ──

def _read_workouts():
    try:
        return hevy_tools._get("workouts", page=1, pageSize=hevy_tools._PAGE_SIZE).get("workouts", [])
    except Exception as exc:
        raise hevy_cards.HevyUnavailable(hevy_cards._hevy_words(exc)) from None


def tick(now=None):
    """One run of the miles-hevy timer. Returns a line per card made, for the
    log. Never writes to Hevy itself: only an approved card left waiting is
    applied (hevy_cards.run_waiting)."""
    now = _utc(now)
    lines = []
    for row in hevy_cards.run_waiting(now=now):
        lines.append(f"applied card {row['id']}: {row.get('status')}")
    for approval_id in hevy_cards.run_follow_ups(now=now):
        lines.append(f"follow up of card {approval_id} done")
    ensure_started(now)
    try:
        offer_returns(now)
        workouts = _read_workouts()
    except hevy_cards.HevyUnavailable as exc:
        return lines + [f"Hevy unavailable: {exc.said}"]
    seen = database.hevy_workouts_seen()
    fresh = sorted((w for w in workouts if w["id"] not in seen and w.get("end_time")
                    and now - hevy_tools._local(w["end_time"]) <= WINDOW),
                   key=lambda w: w["start_time"])
    if not fresh:
        return lines
    try:
        routines = {r["id"]: r for r in hevy_cards.read_routines()}
    except hevy_cards.HevyUnavailable as exc:
        return lines + [f"Hevy unavailable: {exc.said}"]
    made = []
    for workout in fresh:
        made += coach_workout(workout, routines, now)
    made += maybe_deload(routines, now)
    return lines + [f"card {row['id']}: {row['summary']}" for row in made]
