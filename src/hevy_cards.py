"""Hevy routine edit cards: proposed here, approved in Nova, applied by the Pi.

Piece C of docs/work/pause-schedules-coach-contract.md (migration 056). Since
this piece nothing writes to Hevy except an approved `hevy_routine_edit` card
run through apply() below: the voice edit (hevy_edit.edit_routine), the coach
(hevy_coach.py) and the resume of Skill A (hevy_resume.py) all only make
cards. The timer that used to raise weights by itself no longer writes.

Why each step of apply is there:

- Hevy replaces a routine whole on PUT and has no undo, and his phone keeps
  its own copy. So a card holds the full routine as read when it was
  proposed (the snapshot), and the routine is read again on approval: any
  difference in a field this compares means the routine changed in Hevy
  since, and nothing is written ("Your routine changed in Hevy since this was
  proposed. Nothing was changed.").
- The PUT body is the fresh routine with only the card's operations applied,
  every other field sent back as read.
- The routine is backed up first, mode 600, kept 90 days.
- The routine is read back after the PUT and compared field by field with
  what was meant. A mismatch puts the backup back and says so. Only a full
  match says "Updated".
- A card over several routines stops at the first failure and says which
  routines were updated, put back, or not tried.

The before and after a card shows is never cut off: a proposal longer than
approvals.MAX_DETAIL_CHARS is split into one card per routine, and one
routine that alone is too long is refused.
"""

import contextlib
import copy
import datetime
import difflib
import fcntl
import json
import os
import re
import time

import requests

import approvals
import hevy_edit
import hevy_tools
from tools import ToolNotice

BACKUP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "hevy_backups")
BACKUP_DAYS = 90

# Expiry by kind (contract C): an edit he asked for, a coach card, and the
# deload return, which waits until he acts on it.
ASKED_TTL = datetime.timedelta(hours=2)
COACH_TTL = datetime.timedelta(days=7)
NO_EXPIRY = None

UPDATED_TAIL = "Refresh routines in the Hevy app."


class HevyUnavailable(Exception):
    """Hevy could not be read or written: said is the sentence for him."""

    def __init__(self, said):
        super().__init__(said)
        self.said = said


class CardTooLarge(Exception):
    pass


# ── Reading and writing Hevy (the only two seams; tests replace them) ──

def _hevy_words(exc):
    if isinstance(exc, requests.Timeout):
        return "Hevy didn't answer in time."
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 401:
        return "Hevy refused the key."
    if status == 429:
        return "Hevy asked to slow down. Try again in a minute."
    return "Hevy couldn't be reached."


def _read_routines():
    return hevy_tools._all_pages("routines", "routines", hevy_tools._NAME_SEARCH_PAGES)


def _put(routine_id, body):
    hevy_edit._put(routine_id, body)


def read_routines():
    """Every routine, read now. HevyUnavailable on a timeout, a 401, a rate
    limit or anything else that stops the read."""
    try:
        return _read_routines()
    except Exception as exc:
        raise HevyUnavailable(_hevy_words(exc)) from None


def fresh(routine_id):
    return next((r for r in read_routines() if r.get("id") == routine_id), None)


# ── Comparing routines, field by field ──

def _num(value):
    # Hevy's older rows carry 0 where nothing was set, so 0 and None are the
    # same here; a weight is compared to the gram.
    if not value:
        return None
    return round(float(value), 3)


def _text(value):
    return value or None


def _set_key(s):
    rep_range = s.get("rep_range") or {}
    span = (rep_range.get("start"), rep_range.get("end")) if (rep_range.get("start") or rep_range.get("end")) else None
    return (s.get("type") or "normal", _num(s.get("weight_kg")), s.get("reps") or None, span,
            _num(s.get("duration_seconds")), _num(s.get("distance_meters")), _num(s.get("custom_metric")))


def _exercise_key(e):
    return (e.get("exercise_template_id"), e.get("superset_id"), e.get("rest_seconds") or None,
            _text(e.get("notes")), tuple(_set_key(s) for s in e.get("sets", [])))


def key(routine):
    """Everything apply compares: title, notes and folder; each exercise's
    template, superset, rest and notes; each set's type, weight, reps, rep
    range, duration and distance."""
    return (routine.get("title"), _text(routine.get("notes")), routine.get("folder_id"),
            tuple(_exercise_key(e) for e in routine.get("exercises", [])))


def same(a, b):
    return key(a) == key(b)


# ── Operations ──

def _working(s):
    return s.get("type") != "warmup"


def apply_ops(routine, ops, titles=None):
    """The routine with the card's operations applied, on a copy. titles maps
    a template id to its title for exercises an operation brings in."""
    out = copy.deepcopy(routine)
    for op in ops:
        kind = op["type"]
        if kind == "edit":
            out["exercises"], _ = hevy_edit.apply(out, op["spec"])
        elif kind == "set_working":
            for e in out["exercises"]:
                if e["exercise_template_id"] != op["template_id"]:
                    continue
                kept, seen = [], 0
                for s in e["sets"]:
                    if _working(s):
                        seen += 1
                        if op.get("count") is not None and seen > op["count"]:
                            continue
                        if "weight_kg" in op:
                            s["weight_kg"] = op["weight_kg"]
                    kept.append(s)
                e["sets"] = kept
        elif kind == "swap":
            for e in out["exercises"]:
                if e["exercise_template_id"] == op["template_id"]:
                    e["exercise_template_id"], e["title"] = op["new_template_id"], op["new_title"]
                    for s in e["sets"]:
                        if _working(s):
                            s["weight_kg"] = None
        elif kind == "insert":
            exercise = copy.deepcopy(op["exercise"])
            have = [e["exercise_template_id"] for e in out["exercises"]]
            if exercise["exercise_template_id"] in have:
                continue                     # already there: the restore is idempotent
            after = op.get("after_template_id")
            if after in have:
                at = len(have) - have[::-1].index(after)
            else:
                at = min(int(op.get("index") or 0), len(have))
            out["exercises"].insert(at, exercise)
        elif kind == "remove":
            out["exercises"] = [e for e in out["exercises"] if e["exercise_template_id"] != op["template_id"]]
        elif kind == "restore":
            snap = op["routine"]
            out["title"], out["notes"] = snap.get("title"), snap.get("notes")
            out["exercises"] = copy.deepcopy(snap.get("exercises", []))
        else:
            raise ValueError(f"Unknown operation {kind!r}")
    return out


def put_body(routine):
    return hevy_edit.put_body(routine, routine["exercises"])


# ── What a card shows ──

def _set_line(s, title):
    return hevy_tools.set_words(s, title)


def render(routine):
    lines = [f"Routine: {routine.get('title')}"]
    if routine.get("notes"):
        lines.append(f"Notes: {routine['notes']}")
    for i, e in enumerate(routine.get("exercises", []), 1):
        head = f"{i}. {e.get('title') or e.get('exercise_template_id')}"
        if e.get("superset_id") is not None:
            head += f" (superset {e['superset_id']})"
        if e.get("rest_seconds"):
            head += f", rest {hevy_tools.seconds_words(e['rest_seconds'])}"
        lines.append(head)
        if e.get("notes"):
            lines.append(f"   Notes: {e['notes']}")
        for j, s in enumerate(e.get("sets", []), 1):
            lines.append(f"   Set {j}: {_set_line(s, e.get('title') or '')}")
    return lines


def diff_lines(before, after):
    """The full before and after as one listing: every line, removed lines
    marked "- " and added lines "+ ", unchanged lines "  ". Nothing is cut."""
    out = []
    for line in difflib.ndiff(render(before), render(after)):
        if line.startswith("? "):
            continue
        out.append(line)
    return out


def build(card, summary, entries, why=None, notices=(), extra=None):
    """(detail, payload) for routines [(fresh routine, ops)]. A routine whose
    target already matches what is there is left out, so a fresh proposal
    skips what is already done."""
    routines, blocks = [], []
    for routine, ops in entries:
        target = apply_ops(routine, ops)
        if same(target, routine):
            continue
        routines.append({"routine_id": routine["id"], "title": routine.get("title"),
                         "snapshot": routine, "ops": ops, "target": target})
        blocks.append("\n".join(diff_lines(routine, target)))
    head = [summary]
    if why:
        head.append(f"Why: {why}")
    head.extend(notices)
    detail = "\n".join(head) + ("\n\n" + "\n\n".join(blocks) if blocks else "")
    payload = {"card": card, "why": why, "routines": routines, "notices": list(notices) or None}
    payload.update(extra or {})
    return detail, payload


def propose(card, summary, entries, ttl, dedupe_key=None, why=None, notices=(), extra=None,
            keep_empty=False, now=None):
    """Make the card (or one per routine when too long). Returns the rows
    made; a dedupe key already used makes nothing. An empty proposal
    (everything already as planned) makes nothing
    unless keep_empty. CardTooLarge when one routine alone is too long."""
    detail, payload = build(card, summary, entries, why, notices, extra)
    if not payload["routines"] and not keep_empty:
        return []
    if len(detail) <= approvals.MAX_DETAIL_CHARS:
        row, created = approvals.create_card(approvals.HEVY_KIND, summary, detail, payload,
                                             dedupe_key=dedupe_key, ttl=ttl, now=now)
        if not created:
            # The same suggestion for the same workout: a skip, an expiry or
            # a use already settled it, so it is not offered again.
            return []
        _push(row)
        return [row]
    if len(payload["routines"]) <= 1:
        raise CardTooLarge("Nothing was changed. That change is too long to show whole on one card.")
    rows = []
    kept = [(r["snapshot"], r["ops"]) for r in payload["routines"]]
    for routine, ops in kept:
        part_key = f"{dedupe_key}:{routine['id']}" if dedupe_key else None
        rows += propose(card, f"{summary} ({routine.get('title')})", [(routine, ops)], ttl,
                        dedupe_key=part_key, why=why, notices=notices,
                        extra=dict(extra or {}, split=True), now=now)
    return rows


def _push(row):
    try:
        approvals.notify_new(row)
    except Exception as exc:
        print(f"hevy card push failed ({type(exc).__name__})", flush=True)


# ── Backups ──

def _backup(approval_id, routine):
    os.makedirs(BACKUP_DIR, exist_ok=True)
    _prune()
    stamp = datetime.datetime.now().strftime("%Y-%m-%dT%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9_-]", "", str(routine.get("id")))[:64]
    path = os.path.join(BACKUP_DIR, f"card_{approval_id}_{safe}_{stamp}.json")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(routine, f, indent=1)
    os.chmod(path, 0o600)
    return path


def _prune():
    cutoff = time.time() - BACKUP_DAYS * 86400
    try:
        names = os.listdir(BACKUP_DIR)
    except OSError:
        return
    for name in names:
        if not (name.startswith("card_") and name.endswith(".json")):
            continue
        path = os.path.join(BACKUP_DIR, name)
        try:
            if os.path.getmtime(path) < cutoff:
                os.remove(path)
        except OSError:
            pass


# ── Apply ──

def _ops_for(payload, entry):
    if payload.get("options"):
        return entry["ops_by_choice"][payload["choice"]]
    return entry["ops"]


def _names(titles):
    titles = [t or "a routine" for t in titles]
    if len(titles) <= 1:
        return "".join(titles)
    return ", ".join(titles[:-1]) + " and " + titles[-1]


@contextlib.contextmanager
def routine_lock(routine_id):
    """Hold the write lock of one routine across processes (the server's
    approve and the timer). Two approved cards for the same routine would
    otherwise both pass the compare and PUT whole routines over each other, and
    one's restore could erase the other's edit (review, Nov 30 2026). The lock
    covers the whole read, compare, PUT, read back and restore.

    The wait is bounded (LOCK_WAIT_S): the approve request waits on it, and
    another card's apply can take tens of seconds when Hevy is slow. Past it,
    RoutineBusy is raised with nothing read or written (second review, Nov 30 2026)."""
    import database
    safe = re.sub(r"[^A-Za-z0-9_-]", "", str(routine_id))[:64] or "routine"
    with open(f"{database.DB_PATH}.hevy-{safe}.lock", "a") as handle:
        deadline = time.monotonic() + LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RoutineBusy() from None
                time.sleep(LOCK_POLL_S)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


LOCK_WAIT_S = 15.0
LOCK_POLL_S = 0.1


class RoutineBusy(Exception):
    """Another card is being applied to this routine; nothing was tried."""


def _apply_entry(row, payload, entry):
    """Apply one routine of a card, under that routine's lock. Returns (state,
    sentence); the sentence is None only for updated."""
    rid, title = entry["routine_id"], entry.get("title")
    try:
        with routine_lock(rid):
            return _apply_locked(row, payload, entry, rid, title)
    except RoutineBusy:
        return "busy", (f"Another change to {title} was still being saved in Hevy, so this one wasn't "
                        "tried. Nothing was changed by it. Ask me to propose it again in a minute.")


def _apply_locked(row, payload, entry, rid, title):
    """The read, compare, PUT, read back and restore of one routine; the
    caller holds that routine's lock."""
    try:
        now_there = fresh(rid)
    except HevyUnavailable as exc:
        return "error", exc.said
    if now_there is None:
        return "gone", f"{title} is no longer in Hevy, so it wasn't changed."
    if not same(now_there, entry["snapshot"]):
        return "drift", (f"{title} changed in Hevy since this was proposed, so it wasn't changed. "
                         "I can propose it again.")
    try:
        intended = apply_ops(now_there, _ops_for(payload, entry))
    except (ToolNotice, ValueError, KeyError) as exc:
        return "error", f"{title} couldn't be changed as planned: {exc}"
    path = _backup(row["id"], now_there)
    try:
        _put(rid, put_body(intended))
    except Exception as exc:
        # The write may or may not have landed: nothing more is changed.
        return "unknown", (f"{_hevy_words(exc)} Hevy didn't confirm saving {title}, so check it in the app. "
                           f"The backup is {path}.")
    try:
        back = fresh(rid)
    except HevyUnavailable as exc:
        return "unknown", (f"{exc.said} I couldn't read {title} back to check it, so check it in the app. "
                           f"The backup is {path}.")
    if back is not None and same(back, intended):
        return "updated", None
    put_back = False
    try:
        _put(rid, put_body(now_there))
        again = fresh(rid)
        put_back = again is not None and same(again, now_there)
    except Exception:
        put_back = False
    if put_back:
        return "put_back", f"Hevy didn't save {title} as planned. I put it back as it was."
    return "stuck", (f"Hevy didn't save {title} as planned and I couldn't put it back. "
                     f"The backup is {path}.")


def apply_card(row):
    """Apply a claimed card. Returns (ok, sentence, outcomes) where outcomes
    is [(routine_id, title, state)] with state updated, put_back, stuck,
    unknown, drift, gone, error or busy (its lock was held too long); routines
    after a failure are not tried."""
    payload = row["payload"]
    outcomes, said = [], None
    entries = payload.get("routines", [])
    for entry in entries:
        state, sentence = _apply_entry(row, payload, entry)
        outcomes.append((entry["routine_id"], entry.get("title"), state))
        if state != "updated":
            said = sentence
            break

    updated = [t for _, t, state in outcomes if state == "updated"]
    untried = [e.get("title") for e in entries[len(outcomes):]]
    ok = len(updated) == len(entries)
    if ok:
        if not entries:
            return True, "Your routines already match. Nothing needed changing in Hevy.", outcomes
        return True, f"Updated {_names(updated)}. {UPDATED_TAIL}", outcomes
    parts = []
    if not updated and outcomes and outcomes[-1][2] == "drift":
        said = ("Your routine changed in Hevy since this was proposed. Nothing was changed. "
                "I can propose it again.")
    elif not updated and outcomes and outcomes[-1][2] in ("error", "gone"):
        parts.append("Nothing was changed.")
    if updated:
        parts.append(f"Updated {_names(updated)}.")
    parts.append(said)
    if untried:
        parts.append(f"Not tried: {_names(untried)}.")
    if updated:
        parts.append(UPDATED_TAIL)
    return False, " ".join(parts), outcomes


def run_approved(approval_id, now=None):
    """Claim and apply one approved card, then run what follows it (a deload
    makes its return card; Skill A's restore ends the pause). Returns the
    public row with its result. A card that is not approved any more (already
    used, expired) is returned as it is and nothing runs."""
    row = approvals.claim_for_pi(approval_id, now=now)
    if row is None:
        return approvals.get(approval_id)
    try:
        ok, said, outcomes = apply_card(row)
    except Exception as exc:
        # Never leave a claimed card silent: record what stopped it.
        approvals.report(approval_id, False, f"Something went wrong applying this ({type(exc).__name__}). "
                                             "Check the routine in the Hevy app.", now=now, claimant="pi")
        raise
    card = row["payload"].get("card")
    # What must still run after the result is recorded with it, in one
    # transaction, so a crash or a failed read before it finishes leaves it
    # due and the timer runs it again (review, Nov 30 2026).
    follow_up = ({"card": card, "ok": ok, "outcomes": [list(o) for o in outcomes]}
                 if card in FOLLOW_UPS else None)
    approvals.report(approval_id, ok, said, now=now, claimant="pi", follow_up=follow_up)
    if follow_up is not None:
        _follow_up(approvals.raw(approval_id), follow_up, now=now)
    return approvals.get(approval_id)


FOLLOW_UPS = ("deload", "skill_a_restore")


def _follow_up(row, follow_up, now=None):
    """Run a finished card's follow up; marked done only when it ran to the
    end. Each step is safe to run again (dedupe keys, an already resumed
    pause). True when it is done."""
    try:
        if follow_up["card"] == "deload":
            import hevy_coach
            hevy_coach.after_deload(row, [tuple(o) for o in follow_up["outcomes"]], now=now)
        elif follow_up["card"] == "skill_a_restore":
            import hevy_resume
            hevy_resume.after_restore(row, follow_up["ok"], now=now)
    except Exception as exc:
        print(f"hevy card follow up failed ({type(exc).__name__}); the timer tries again", flush=True)
        return False
    approvals.follow_up_done(row["id"], now=now)
    return True


def run_follow_ups(now=None):
    """The timer: run every follow up still due."""
    return [row["id"] for row, follow_up in approvals.follow_ups_due() if _follow_up(row, follow_up, now=now)]


def run_waiting(now=None):
    """Apply approved cards nobody applied (the server stopped between the
    tap and the apply). Each is claimed once, so a card never runs twice."""
    done = []
    for approval_id in approvals.approved_pi_cards(now=now):
        done.append(run_approved(approval_id, now=now))
    return done
