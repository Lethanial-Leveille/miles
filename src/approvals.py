"""Approvals: what must be tapped in Nova before anything outside the Pi happens.

An agent (the Mac) proposes an action: a text message, an Evallo edit. It is
stored here with the exact words and the chat it is for, pushed to the phone,
and does nothing until Lethanial taps Approve on that one request.

Rules this module enforces, in code, so no caller can forget them:

  * One request, one tap. There is no batch approve and nothing approves itself.
    The routes that approve take a full login; the Mac's token is scope "agent"
    and is refused there (server.py).
  * A request expires 2 hours after it was proposed, approved or not. An
    approval that no agent claimed in time is expired, never run later. An
    expired request does nothing.
  * A claimed request is handed out once. If the agent dies mid-send it stays
    "claimed" and is NOT retried: a text that may have gone out must not go out
    twice. It shows up in the event log for a human to look at.
  * Every step (proposed, approved, skipped, expired, claimed, done, failed) is a
    row in approval_events with a timestamp, the exact text and the chat.

Piece C (migration 056) adds two kinds the Pi makes and applies itself:
hevy_routine_edit (a change to his Hevy routines, applied by hevy_cards.py
after his tap) and coach_note (a text only card, OK only). They carry
`detail`, the full before and after; their expiry is set by kind (2 hours for
an edit he asked for, 7 days for a coach card, none for the deload return);
and no claim the Mac makes ever hands them out (PI_ONLY).

pending_action.py is the voice-turn gate and lives in memory for two minutes;
it cannot hold a request across a restart, be tapped from a phone or be claimed
by another machine, so it is not used here.
"""

import json
import os
import re
import sqlite3
from zoneinfo import ZoneInfo

from runtime_profile import headless
from datetime import datetime, timedelta, timezone

import database
import evallo_filter

TTL = timedelta(hours=2)
NY = ZoneInfo("America/New_York")
# Stage D sends texts; Stage E adds the reschedule. Sessions are on one fixed
# Zoom link, so nothing adds meeting links to Evallo any more.
# evallo_status: "How did Alex's session go?" (tutoring follow ups). The Mac
# marks it in Evallo after he chooses. reschedule_offer is made by the Pi alone
# after a confirmed Canceled and is never claimed by the Mac.
# hevy_routine_edit (piece C, migration 056): a change to his Hevy routines,
# applied by the Pi after his tap (hevy_cards.py). coach_note: a text only
# card from the progression coach, dismissed with OK.
HEVY_KIND = "hevy_routine_edit"
NOTE_KIND = "coach_note"
KINDS = {"imessage", "evallo_reschedule", "evallo_status", "reschedule_offer", HEVY_KIND, NOTE_KIND}
# Kinds with buttons that choose (choose()), not a plain Approve.
CHOICE_KINDS = {"evallo_status", "reschedule_offer"}
# What the Mac may propose. reschedule_offer is Pi only.
AGENT_KINDS = {"imessage", "evallo_reschedule", "evallo_status"}
# Made and claimed by the Pi alone. The claim the Mac calls never hands these
# out, whatever kinds it asks for.
PI_ONLY = {"reschedule_offer", HEVY_KIND, NOTE_KIND}
# A card that waits until he acts on it (the deload return).
NO_EXPIRY = "9999-12-31T00:00:00+00:00"
# The before and after a card shows is never cut off; past this it is refused
# and split (hevy_cards.py).
MAX_DETAIL_CHARS = 60_000
STATUS_OPTIONS = ["Completed", "Canceled"]
OFFER_OPTIONS = ["Yes", "No"]
_FIRST_NAME = re.compile(r"^[^\W\d_](?:[^\W\d_]|['\u2019.-]){0,39}\Z")
MAX_TEXT_CHARS = 400

PENDING, APPROVED, SKIPPED, EXPIRED, CLAIMED, DONE, FAILED = (
    "pending", "approved", "skipped", "expired", "claimed", "done", "failed")


class ApprovalError(Exception):
    """A refusal with an HTTP-ish code: 404 unknown, 409 already decided, 410 expired."""
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _now(now=None):
    return now or datetime.now(timezone.utc)


def _iso(dt):
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _conn():
    conn = sqlite3.connect(database.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


_URL = re.compile(r"https?://\S+|\b[\w.-]+\.(?:com|org|net|io|me|ly|us|edu)/\S*", re.I)
# His fixed UF Zoom meeting, pasted by hand into data/zoom.json as {"link": "..."}.
# The Mac has its own copy; the two must match exactly or the Pi refuses the text.
ZOOM_PATH = None if headless() else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data", "zoom.json"
)
# Query: pwd and/or omn (Zoom's meeting-instance number), nothing else.
_Q = r"(pwd=[A-Za-z0-9_-]+(\.\d+)?|omn=\d+)"
_ZOOM = re.compile(r"^https://([a-z0-9-]+\.)?zoom\.us/(j/\d{9,11}|my/[A-Za-z0-9_-]+)"
                   rf"(\?{_Q}(&{_Q})?)?$")


def zoom_link():
    """The one link a text may carry, or None (then no link is allowed at all).
    Read on every check when configured, so a changed file needs no restart."""
    if ZOOM_PATH is None:
        return None
    try:
        with open(ZOOM_PATH) as f:
            link = (json.load(f).get("link") or "").strip()
    except (OSError, ValueError, AttributeError):
        return None
    return link if _ZOOM.match(link) else None


def check_text(text):
    """Texts go to students and parents, many of them minors: short, and no link
    except his one Zoom link from data/zoom.json. Raises ValueError with the reason."""
    text = (text or "").strip()
    if not text:
        raise ValueError("The message is empty.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"The message is {len(text)} characters; the limit is {MAX_TEXT_CHARS}.")
    urls = _URL.findall(text)
    if urls:
        allowed = zoom_link()
        for url in urls:
            if allowed is None:
                raise ValueError("No links are allowed in a message: the Pi has no Zoom link in "
                                 f"data/zoom.json, so {url!r} was refused.")
            if url.rstrip(".,!?)") != allowed:
                raise ValueError(f"The only link allowed in a message is the Zoom link, not {url!r}.")
    return text


# A reminder is several iMessages from one approval (the words, then the Zoom
# link alone so Messages shows its preview card). text is the parts joined by
# PART_SEP: the card shows it, and the Mac sends the parts only if they join
# back to exactly the text that was approved.
PART_SEP = "\n\n"
MAX_PARTS = 3


def check_parts(text, parts):
    """Each part must pass check_text on its own, and the parts must join to
    exactly text. Raises ValueError with the reason."""
    if not isinstance(parts, list) or not 1 <= len(parts) <= MAX_PARTS \
            or not all(isinstance(p, str) for p in parts):
        raise ValueError(f"A reminder is 1 to {MAX_PARTS} messages.")
    for p in parts:
        if check_text(p) != p:
            raise ValueError("Each message must have no leading or trailing spaces.")
    if PART_SEP.join(parts) != text:
        raise ValueError("The messages do not join to the text shown for approval.")


def _event(conn, row, event, detail=None, now=None):
    conn.execute(
        "INSERT INTO approval_events (at, approval_id, event, kind, chat_name, text, detail) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (_iso(_now(now)), row["id"], event, row["kind"], row["chat_name"], row["text"], detail))


def _public(row):
    d = dict(row)
    d["payload"] = json.loads(d["payload"]) if d.get("payload") else {}
    if d.get("kind") == HEVY_KIND:
        # The routine snapshots stay on the Pi; the phone shows detail.
        d["payload"] = public_hevy_payload(d["payload"])
    return d


def public_hevy_payload(payload):
    """What Nova needs from a Hevy card: the why line, the routines' titles,
    the swap's choices and the one picked."""
    return {key: payload[key] for key in ("card", "why", "options", "choice", "notices")
            if payload.get(key) is not None} | {
        "routines": [r.get("title") for r in payload.get("routines", [])]}


def raw(approval_id):
    """The stored row with its whole payload, for the Pi's own code."""
    conn = _conn()
    try:
        row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    d = dict(row)
    d["payload"] = json.loads(d["payload"] or "{}")
    return d


def hidden(row):
    """A card made ahead of its time (the deload return) is not shown or
    decided until the coach offers it."""
    payload = row["payload"] if isinstance(row["payload"], dict) else json.loads(row["payload"] or "{}")
    return row["kind"] == HEVY_KIND and bool(payload.get("offer_at")) and not payload.get("offered")


# The only payload fields an evallo_status request keeps (exception E1). Anything
# else the caller sends, such as the ignored "suggestion" seam, is dropped.
STATUS_FIELDS = ("session_id", "first_name", "start", "end", "options")
# The Mac asks about sessions that ended 15 minutes to 6 hours ago (contract).
MIN_AGE = timedelta(minutes=15)
MAX_AGE = timedelta(hours=6)


def check_status_payload(payload, dedupe_key, now, new=True):
    """Validate an evallo_status proposal and return the clean payload (only
    STATUS_FIELDS). Raises ValueError with the reason. The id must be one of his
    verified sessions and the filter must be active: after a Pi restart the
    filter is off until the Mac pushes again, so a proposal then is refused and
    the Mac simply tries on its next run. This runs on every proposal, a repeat
    included. The session's age (15 minutes to 6 hours, by the Pi's clock) is
    checked only when a new request would be created."""
    payload = payload or {}
    sid = payload.get("session_id")
    if not isinstance(sid, str) or not evallo_filter.SESSION_ID.match(sid):
        raise ValueError("session_id must be 24 lowercase hex characters.")
    if dedupe_key != f"evallo_followup:{sid}":
        raise ValueError("dedupe_key must be evallo_followup:<session id>.")
    first = payload.get("first_name")
    if not isinstance(first, str) or not _FIRST_NAME.match(first):
        raise ValueError("first_name must be a first name only.")
    if payload.get("options") != STATUS_OPTIONS:
        raise ValueError(f"options must be exactly {STATUS_OPTIONS}.")
    moments = []
    for key in ("start", "end"):
        try:
            moment = datetime.fromisoformat(payload.get(key))
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be an Eastern ISO time.") from None
        if moment.tzinfo is None or moment.utcoffset() != moment.astimezone(NY).utcoffset():
            raise ValueError(f"{key} must be an Eastern ISO time.")
        moments.append(moment)
    if moments[1] <= moments[0]:
        raise ValueError("The session must end after it starts.")
    if new:
        age = now - moments[1]
        if age < MIN_AGE:
            raise ValueError("The session has not ended 15 minutes ago yet.")
        if age >= MAX_AGE:
            raise ValueError("The session ended more than 6 hours ago.")
    state = evallo_filter.load_state()
    if state.outcome(now) != "active":
        raise ValueError("The Evallo filter is not active, so no session can be verified yet.")
    if sid not in state.ids:
        raise ValueError("That session is not in his verified set.")
    return {k: payload[k] for k in STATUS_FIELDS}


def propose(kind, summary, text, chat_name, payload=None, dedupe_key=None, now=None):
    """Store a request. Returns (row, created). A repeat of a dedupe_key returns
    the existing row, whatever became of it, so a Skip, an expiry or a rerun of
    the nightly job never re-asks about the same thing. Two proposals racing on
    one key are caught by the unique index and return the winner's row."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind {kind!r}.")
    now = _now(now)
    if kind == "imessage":
        text = check_text(text)
        if (payload or {}).get("parts") is not None:
            check_parts(text, payload["parts"])
    if kind == "evallo_status":
        # Every proposal is checked, a repeat of an existing row included, so a
        # restart that cleared the verified set cannot be used to get a push.
        # No text or chat belongs to this kind, and the stored payload and
        # summary come from the validated fields only.
        if text or chat_name:
            raise ValueError("A session status request has no text or chat.")
        payload = check_status_payload(payload, dedupe_key, now,
                                       new=_by_key(dedupe_key) is None)
        summary = f"{payload['first_name']}'s session"
    if kind == "reschedule_offer":
        raise ValueError("A reschedule offer is made by the Pi, never proposed.")
    if kind in (HEVY_KIND, NOTE_KIND):
        raise ValueError("Hevy and coach cards are made by the Pi, never proposed.")
    return _insert(kind, summary, text, chat_name, payload, dedupe_key, now)


def create_card(kind, summary, detail, payload, dedupe_key=None, ttl=TTL, now=None):
    """A Pi made card (hevy_routine_edit or coach_note). ttl None never
    expires. Returns (row, created) as propose does; a repeat dedupe key
    returns the existing row whatever became of it, so a skipped suggestion is
    never offered again for the same workout. A detail longer than
    MAX_DETAIL_CHARS is refused, never cut."""
    if kind not in (HEVY_KIND, NOTE_KIND):
        raise ValueError(f"Not a Pi card kind: {kind!r}.")
    if detail is not None and len(detail) > MAX_DETAIL_CHARS:
        raise ValueError("The card is too long to show whole.")
    now = _now(now)
    expires = NO_EXPIRY if ttl is None else _iso(now + ttl)
    return _insert(kind, summary, None, None, payload, dedupe_key, now, detail=detail, expires_at=expires)


def revise_card(approval_id, summary, detail, payload):
    """Rewrite a Pi card that is pending and not shown yet (the deload return,
    refreshed when it is offered). Returns True when it changed the row.

    A card the phone can show is never rewritten under its id: Approve takes
    only the id, so a tap must apply exactly what was on screen (review, Nov 30
    2026). A shown card is replaced instead (supersede_card)."""
    if detail is not None and len(detail) > MAX_DETAIL_CHARS:
        raise ValueError("The card is too long to show whole.")
    conn = _immediate()
    try:
        row = conn.execute("SELECT * FROM approvals WHERE id = ? AND status = 'pending' AND kind IN (?, ?)",
                           (approval_id, HEVY_KIND, NOTE_KIND)).fetchone()
        if row is None or not hidden(row):
            conn.rollback()
            return False
        changed = conn.execute(
            "UPDATE approvals SET summary = ?, detail = ?, payload = ? WHERE id = ? AND status = 'pending'",
            (summary, detail, json.dumps(payload), approval_id)).rowcount
        conn.commit()
        return changed == 1
    finally:
        conn.close()


def supersede_card(approval_id, summary, detail, payload, now=None):
    """Replace a pending, shown Hevy card with a new card holding the revised
    proposal (a second edit said in the same turn joins the first). In one
    transaction the old card is expired and the new one made with the same
    expiry, so an Approve sent for the old card (the version on his screen)
    finds it expired and applies nothing. Returns the new raw row, or None when
    the old card is not pending any more (he already decided it)."""
    if detail is not None and len(detail) > MAX_DETAIL_CHARS:
        raise ValueError("The card is too long to show whole.")
    now = _now(now)
    conn = _immediate()
    try:
        old = conn.execute("SELECT * FROM approvals WHERE id = ? AND status = 'pending' AND kind = ?",
                           (approval_id, HEVY_KIND)).fetchone()
        if old is None or hidden(old):
            conn.rollback()
            return None
        cur = conn.execute(
            "INSERT INTO approvals (kind, summary, text, chat_name, payload, dedupe_key, status, "
            "created_at, expires_at, detail) VALUES (?, ?, NULL, NULL, ?, NULL, 'pending', ?, ?, ?)",
            (HEVY_KIND, summary, json.dumps(payload or {}), _iso(now), old["expires_at"], detail))
        new = conn.execute("SELECT * FROM approvals WHERE id = ?", (cur.lastrowid,)).fetchone()
        conn.execute("UPDATE approvals SET status = 'expired' WHERE id = ?", (approval_id,))
        _event(conn, old, EXPIRED, detail=f"replaced by card {new['id']}", now=now)
        _event(conn, new, "proposed", detail=f"replaces card {approval_id}", now=now)
        conn.commit()
        new_id = new["id"]
    finally:
        conn.close()
    return raw(new_id)


def _by_key(dedupe_key):
    if not dedupe_key:
        return None
    conn = _conn()
    try:
        row = conn.execute("SELECT * FROM approvals WHERE dedupe_key = ?", (dedupe_key,)).fetchone()
        return _public(row) if row else None
    finally:
        conn.close()


def _insert(kind, summary, text, chat_name, payload, dedupe_key, now, detail=None, expires_at=None):
    conn = _conn()
    try:
        if dedupe_key:
            old = conn.execute("SELECT * FROM approvals WHERE dedupe_key = ?", (dedupe_key,)).fetchone()
            if old:
                return _public(old), False
        try:
            if detail is None:
                # Older kinds: the 039 columns only, so this works on any schema.
                cur = conn.execute(
                    "INSERT INTO approvals (kind, summary, text, chat_name, payload, dedupe_key, status, "
                    "created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                    (kind, summary, text, chat_name, json.dumps(payload or {}), dedupe_key,
                     _iso(now), expires_at or _iso(now + TTL)))
            else:
                cur = conn.execute(
                    "INSERT INTO approvals (kind, summary, text, chat_name, payload, dedupe_key, status, "
                    "created_at, expires_at, detail) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
                    (kind, summary, text, chat_name, json.dumps(payload or {}), dedupe_key,
                     _iso(now), expires_at or _iso(now + TTL), detail))
        except sqlite3.IntegrityError:
            # Another request inserted the same key between our read and write.
            conn.rollback()
            old = conn.execute("SELECT * FROM approvals WHERE dedupe_key = ?", (dedupe_key,)).fetchone()
            if old is None:
                raise
            return _public(old), False
        row = conn.execute("SELECT * FROM approvals WHERE id = ?", (cur.lastrowid,)).fetchone()
        _event(conn, row, "proposed", now=now)
        conn.commit()
        return _public(row), True
    finally:
        conn.close()


def needs_push(row, now=None):
    """True for a follow up request that is still pending and unexpired but whose
    push was never accepted (the Pi died between saving and sending). Only the
    new kinds: older kinds keep their one push at creation."""
    if row["kind"] not in CHOICE_KINDS or row["status"] != PENDING:
        return False
    if datetime.fromisoformat(row["expires_at"]) <= _now(now):
        return False
    conn = _conn()
    try:
        return conn.execute("SELECT 1 FROM approval_events WHERE approval_id = ? AND event = 'pushed'",
                            (row["id"],)).fetchone() is None
    finally:
        conn.close()


def _expire_due(conn, now):
    """Anything past its time that has not been claimed is expired for good."""
    rows = conn.execute(
        "SELECT * FROM approvals WHERE status IN ('pending', 'approved') AND expires_at <= ?",
        (_iso(now),)).fetchall()
    for row in rows:
        conn.execute("UPDATE approvals SET status = 'expired' WHERE id = ?", (row["id"],))
        _event(conn, row, "expired", detail=f"was {row['status']}", now=now)
    return len(rows)


def expire_due(now=None):
    conn = _conn()
    try:
        n = _expire_due(conn, _now(now))
        conn.commit()
        return n
    finally:
        conn.close()


def get(approval_id, now=None):
    conn = _conn()
    try:
        _expire_due(conn, _now(now))
        conn.commit()
        row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        if row is None:
            raise ApprovalError(404, "No such request.")
        return _public(row)
    finally:
        conn.close()


def list_pending(now=None):
    conn = _conn()
    try:
        _expire_due(conn, _now(now))
        conn.commit()
        rows = conn.execute(
            "SELECT * FROM approvals WHERE status = 'pending' ORDER BY id").fetchall()
        shown = [r for r in rows if not hidden(r)]
        # The deload return, once offered, comes first (contract C, Deload).
        shown.sort(key=lambda r: 0 if r["kind"] == HEVY_KIND
                   and json.loads(r["payload"] or "{}").get("card") == "deload_return" else 1)
        return [_public(r) for r in shown]
    finally:
        conn.close()


def _immediate():
    """A connection whose transaction starts with BEGIN IMMEDIATE, so two taps on
    one request queue up and the second sees what the first did: exactly one
    winner. Autocommit mode so the BEGIN is ours."""
    conn = sqlite3.connect(database.DB_PATH, timeout=10, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("BEGIN IMMEDIATE")
    return conn


def _pending_row(conn, approval_id, now):
    """The row, locked by our transaction, if it can still be decided. Raises the
    404, 410 or 409 otherwise (committing the expiry first, so it is recorded)."""
    _expire_due(conn, now)
    row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
    if row is None:
        conn.rollback()
        raise ApprovalError(404, "No such request.")
    card = row["kind"] in (HEVY_KIND, NOTE_KIND)
    if row["status"] == EXPIRED:
        conn.commit()
        raise ApprovalError(410, "Nothing was changed. That card expired." if card
                            else "That request expired, so nothing was done.")
    if row["status"] != PENDING:
        conn.rollback()
        raise ApprovalError(409, "Nothing was changed. That card was already used." if card
                            else f"That request is already {row['status']}.")
    if hidden(row):
        conn.rollback()
        raise ApprovalError(409, "Nothing was changed. That card isn't ready yet.")
    return row


def decide(approval_id, approve, now=None):
    """Approve or skip ONE request. Expired or already decided requests refuse.
    Follow up requests have no plain Approve: he must choose (choose())."""
    now = _now(now)
    conn = _immediate()
    try:
        row = _pending_row(conn, approval_id, now)
        if approve and row["kind"] in CHOICE_KINDS:
            conn.rollback()
            raise ApprovalError(422, "Choose a status.")
        if approve and row["kind"] == HEVY_KIND and json.loads(row["payload"] or "{}").get("options"):
            conn.rollback()
            raise ApprovalError(422, "Choose one.")
        new = APPROVED if approve else SKIPPED
        if approve and row["kind"] == NOTE_KIND:
            # A note card's only button is OK: it is read, and nothing runs.
            conn.execute("UPDATE approvals SET status = 'done', decided_at = ?, finished_at = ?, "
                         "result = 'ok' WHERE id = ?", (_iso(now), _iso(now), approval_id))
            _event(conn, row, DONE, detail="ok", now=now)
            conn.commit()
            return _public(conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone())
        conn.execute("UPDATE approvals SET status = ?, decided_at = ? WHERE id = ?",
                     (new, _iso(now), approval_id))
        _event(conn, row, new, now=now)
        conn.commit()
        return _public(conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone())
    finally:
        conn.close()


def choose(approval_id, choice, now=None):
    """He picked one of the request's options. For evallo_status the row becomes
    approved with the choice stored (the Mac then claims it and marks Evallo);
    for reschedule_offer Yes adds the task and finishes it, No skips it. The
    status change, the stored choice and the audit row are ONE transaction, so a
    Choose racing a Skip leaves exactly one winner."""
    now = _now(now)
    conn = _immediate()
    try:
        row = _pending_row(conn, approval_id, now)
        payload = json.loads(row["payload"] or "{}")
        if row["kind"] not in CHOICE_KINDS and not (row["kind"] == HEVY_KIND and payload.get("options")):
            conn.rollback()
            raise ApprovalError(422, "That request has no choices.")
        if choice not in payload.get("options", []):
            conn.rollback()
            raise ApprovalError(422, "That is not one of the choices.")
        payload["choice"] = choice
        if row["kind"] == HEVY_KIND:
            # The swap card: the choice picks which exercise; the Pi then
            # applies it as any approved Hevy card (hevy_cards.run_approved).
            conn.execute("UPDATE approvals SET status = 'approved', decided_at = ?, payload = ? "
                         "WHERE id = ?", (_iso(now), json.dumps(payload), approval_id))
            _event(conn, row, APPROVED, detail=f"choice={choice}", now=now)
        elif row["kind"] == "evallo_status":
            conn.execute("UPDATE approvals SET status = 'approved', decided_at = ?, payload = ? "
                         "WHERE id = ?", (_iso(now), json.dumps(payload), approval_id))
            _event(conn, row, APPROVED, detail=f"choice={choice}", now=now)
        elif choice == "No":
            conn.execute("UPDATE approvals SET status = 'skipped', decided_at = ?, payload = ? "
                         "WHERE id = ?", (_iso(now), json.dumps(payload), approval_id))
            _event(conn, row, SKIPPED, detail="choice=No", now=now)
        else:
            # Yes: the task, the done status and the audit row are ONE
            # transaction (the task write borrows this connection), so a crash
            # can never leave "task added" with no task. If the task cannot be
            # written the whole transaction is undone, then the row is marked
            # failed in a second one, so he sees nothing was added.
            try:
                database.add_task(f"Reschedule {payload['first_name']}'s session",
                                  now=datetime.now(), scheduled_for=database.task_day(),
                                  conn=conn)
            except Exception as exc:
                conn.rollback()
                if not _mark_failed(row, approval_id, exc, now):
                    # Another tap already settled it; report the real state.
                    return get(approval_id, now)
                raise ApprovalError(500, "The task could not be added.") from exc
            conn.execute("UPDATE approvals SET status = 'done', decided_at = ?, finished_at = ?, "
                         "payload = ?, result = 'task added' WHERE id = ?",
                         (_iso(now), _iso(now), json.dumps(payload), approval_id))
            _event(conn, row, DONE, detail="choice=Yes", now=now)
        conn.commit()
    finally:
        conn.close()
    return get(approval_id, now)


def _mark_failed(row, approval_id, exc, now):
    """Record the failure only if the row is still pending. Returns True if it
    did; False (writing nothing) if another tap already settled the row."""
    conn = _immediate()
    try:
        detail = f"task not added: {type(exc).__name__}"
        changed = conn.execute("UPDATE approvals SET status = 'failed', result = ? WHERE id = ? "
                               "AND status = 'pending'", (detail, approval_id)).rowcount
        if changed != 1:
            conn.rollback()
            return False
        _event(conn, row, FAILED, detail=detail, now=now)
        conn.commit()
        return True
    finally:
        conn.close()


def claim_approved(kinds=None, now=None, limit=None):
    """Approved, unexpired requests, each handed out exactly once. With a limit,
    at most that many (oldest first); the rest stay approved."""
    now = _now(now)
    # The write lock is taken before the select, so two overlapping claims queue
    # up and the second finds nothing left; each update is also conditional on
    # the row still being approved, and only rows this call won are returned.
    conn = _immediate()
    try:
        _expire_due(conn, now)
        rows = conn.execute(
            "SELECT * FROM approvals WHERE status = 'approved' ORDER BY id").fetchall()
        out = []
        for row in rows:
            if limit is not None and len(out) >= limit:
                break
            if kinds and row["kind"] not in kinds:
                continue
            if row["kind"] in PI_ONLY:
                # A reschedule offer is a Pi only task add, and a Hevy card is
                # applied by the Pi alone: never handed to the Mac.
                continue
            won = conn.execute("UPDATE approvals SET status = 'claimed', claimed_at = ? "
                               "WHERE id = ? AND status = 'approved'",
                               (_iso(now), row["id"])).rowcount
            if won != 1:
                continue
            _event(conn, row, "claimed", now=now)
            out.append(_public(row))
        conn.commit()
        return out
    finally:
        conn.close()


def claim_for_pi(approval_id, now=None):
    """The Pi takes one approved Hevy card to apply it. Returns the raw row
    (whole payload) when this call won it, else None. A claimed card is never
    handed out again, so a card is applied at most once."""
    now = _now(now)
    conn = _immediate()
    try:
        _expire_due(conn, now)
        row = conn.execute("SELECT * FROM approvals WHERE id = ? AND kind = ? AND status = 'approved'",
                           (approval_id, HEVY_KIND)).fetchone()
        if row is None:
            conn.commit()
            return None
        conn.execute("UPDATE approvals SET status = 'claimed', claimed_at = ? WHERE id = ?",
                     (_iso(now), approval_id))
        _event(conn, row, "claimed", detail="pi", now=now)
        conn.commit()
    finally:
        conn.close()
    return raw(approval_id)


def approved_pi_cards(now=None):
    """Ids of approved Hevy cards nobody has applied yet (the server stopped
    between the tap and the apply); the coach's timer applies them."""
    conn = _conn()
    try:
        _expire_due(conn, _now(now))
        conn.commit()
        return [r[0] for r in conn.execute(
            "SELECT id FROM approvals WHERE kind = ? AND status = 'approved' ORDER BY id", (HEVY_KIND,))]
    finally:
        conn.close()


def report(approval_id, ok, result="", now=None, claimant="agent", follow_up=None):
    """Record how a claimed request ended. Only its claimant may: the agent
    (the Mac) reports only the kinds it can claim, and the Pi ("pi") only the
    Pi only kinds it applies itself, so a Mac result can never settle a Hevy
    card the Pi is still applying (review, Nov 30 2026).

    follow_up (a JSON-able dict) records, in the same transaction as the
    result, the work that must still run after it (a deload's return card,
    the end of Skill A's pause), so a crash after the result cannot lose it:
    follow_ups_due() hands it out until follow_up_done() is called."""
    now = _now(now)
    conn = _immediate()
    try:
        row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        if row is None:
            conn.rollback()
            raise ApprovalError(404, "No such request.")
        if (row["kind"] in PI_ONLY) != (claimant == "pi"):
            conn.rollback()
            raise ApprovalError(403, "That request was not claimed by this caller.")
        if row["status"] != CLAIMED:
            conn.rollback()
            raise ApprovalError(409, f"That request is {row['status']}, not claimed.")
        new = DONE if ok else FAILED
        conn.execute("UPDATE approvals SET status = ?, finished_at = ?, result = ? WHERE id = ?",
                     (new, _iso(now), result[:1000], approval_id))
        _event(conn, row, new, detail=result[:1000], now=now)
        if follow_up is not None:
            _event(conn, row, "follow_up_due", detail=json.dumps(follow_up), now=now)
        if ok and row["kind"] == "evallo_status":
            _offer_reschedule(conn, row, now)
        conn.commit()
        return new
    finally:
        conn.close()


def follow_ups_due():
    """[(raw row, follow up dict)] of every finished card whose follow up was
    recorded and not marked done, oldest first."""
    conn = _conn()
    try:
        found = conn.execute(
            "SELECT approval_id, detail FROM approval_events e WHERE event = 'follow_up_due' AND NOT EXISTS "
            "(SELECT 1 FROM approval_events d WHERE d.approval_id = e.approval_id AND d.event = 'follow_up_done') "
            "ORDER BY id").fetchall()
    finally:
        conn.close()
    out = []
    for approval_id, detail in found:
        row = raw(approval_id)
        if row is not None:
            out.append((row, json.loads(detail or "{}")))
    return out


def follow_up_done(approval_id, now=None):
    conn = _conn()
    try:
        row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        if row is not None:
            _event(conn, row, "follow_up_done", now=now)
            conn.commit()
    finally:
        conn.close()


def _offer_reschedule(conn, row, now):
    """A reported Canceled gets ONE "Want to reschedule?" request. The dedupe key
    makes a repeat report harmless. The Pi pushes it (the route does)."""
    payload = json.loads(row["payload"] or "{}")
    if payload.get("choice") != "Canceled":
        return
    first = payload.get("first_name", "")
    offer = {"session_id": payload.get("session_id"), "first_name": first,
             "start": payload.get("start"), "end": payload.get("end"),
             "options": OFFER_OPTIONS, "source_approval_id": row["id"]}
    try:
        cur = conn.execute(
            "INSERT INTO approvals (kind, summary, text, chat_name, payload, dedupe_key, status, "
            "created_at, expires_at) VALUES ('reschedule_offer', ?, NULL, NULL, ?, ?, 'pending', ?, ?)",
            (f"Reschedule {first}'s session?", json.dumps(offer),
             f"reschedule_offer:{payload.get('session_id')}", _iso(now), _iso(now + TTL)))
    except sqlite3.IntegrityError:
        return
    new = conn.execute("SELECT * FROM approvals WHERE id = ?", (cur.lastrowid,)).fetchone()
    _event(conn, new, "proposed", now=now)


def offer_for(approval_id, now=None):
    """The reschedule offer a reported Canceled created, if its push is still due."""
    conn = _conn()
    try:
        row = conn.execute("SELECT payload FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        if row is None:
            return None
        sid = json.loads(row["payload"] or "{}").get("session_id")
        offer = conn.execute("SELECT * FROM approvals WHERE dedupe_key = ?",
                             (f"reschedule_offer:{sid}",)).fetchone()
    finally:
        conn.close()
    return _public(offer) if offer and needs_push(_public(offer), now) else None


def unpushed_offers(now=None):
    """Pending, unexpired follow up requests whose push was never accepted. The
    watchdog sends these again, so a push that failed after the Evallo write was
    confirmed (APNs took none, or the Pi restarted) is not lost with the report."""
    conn = _conn()
    try:
        rows = conn.execute("SELECT * FROM approvals WHERE kind = 'reschedule_offer' "
                            "AND status = 'pending' ORDER BY id").fetchall()
    finally:
        conn.close()
    return [r for r in map(_public, rows) if needs_push(r, now)]


def events(limit=100):
    conn = _conn()
    try:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM approval_events ORDER BY id DESC LIMIT ?", (limit,))]
    finally:
        conn.close()


# ── Which chat each student's texts go to (names only; ids stay on the Mac) ──

def set_contacts(mapping, now=None):
    """Replace the table with what the Mac's data/contacts.json maps. Only the
    chat's display name is kept, so a tool here can show him where a text would
    go. The Mac alone knows the chat id and never sends it."""
    stamp = _iso(_now(now))
    conn = _conn()
    try:
        conn.execute("DELETE FROM imessage_contacts")
        for first, chat in mapping.items():
            conn.execute("INSERT INTO imessage_contacts (first_name, chat_name, updated_at) "
                         "VALUES (?, ?, ?)", (first.strip().lower(), chat.strip(), stamp))
        conn.commit()
    finally:
        conn.close()


def chat_name_for(first_name):
    conn = _conn()
    try:
        row = conn.execute("SELECT chat_name FROM imessage_contacts WHERE first_name = ?",
                           (first_name.strip().lower(),)).fetchone()
        return row["chat_name"] if row else None
    finally:
        conn.close()


# ── Telling the phone ──

APPROVAL_CATEGORY = "MILES_APPROVAL"
# Completed, Canceled and Skip buttons; Yes and No buttons. Nova registers the actions.
STATUS_CATEGORY = "MILES_SESSION_STATUS"
YESNO_CATEGORY = "MILES_YESNO"
# Hevy and coach cards: no buttons on the lock screen. A routine change is approved only
# with its whole before and after on screen, so the tap opens the card in Approvals.
REVIEW_CATEGORY = "MILES_REVIEW"


def _when(payload):
    """"Friday 4:15 PM to 5:00 PM" in Eastern, from the stored ISO times."""
    start = datetime.fromisoformat(payload["start"]).astimezone(NY)
    end = datetime.fromisoformat(payload["end"]).astimezone(NY)
    return f"{start.strftime('%A')} {start.strftime('%-I:%M %p')} to {end.strftime('%-I:%M %p')}"


def push_words(row):
    """(title, body, category) for a request. Follow ups name the student by
    first name only (exception E1 in the roadmap's Evallo rules)."""
    payload = row["payload"] if isinstance(row["payload"], dict) else json.loads(row["payload"] or "{}")
    if row["kind"] == "evallo_status":
        return (f"How did {payload['first_name']}'s session go?",
                f"{_when(payload)}. Canceled emails the family and cannot be undone.",
                STATUS_CATEGORY)
    if row["kind"] == "reschedule_offer":
        return (f"Want to reschedule {payload['first_name']}'s session?",
                f"{_when(payload)} was canceled.", YESNO_CATEGORY)
    if row["kind"] == "imessage":
        return "Approve?", f"To {row['chat_name']}: {row['text']}", APPROVAL_CATEGORY
    if row["kind"] == NOTE_KIND:
        return "Coach", row["summary"], REVIEW_CATEGORY
    if row["kind"] == HEVY_KIND:
        return "Hevy", row["summary"], REVIEW_CATEGORY
    return "Approve?", row["summary"], APPROVAL_CATEGORY


# A sender holds the right to push one request for this long. A sender that died
# mid send (a restart) is forgotten after it, so the push is tried again.
RESERVE_FOR = timedelta(minutes=2)


def _reserve_push(row, now):
    """Take the right to push this request, atomically: refused if a push was
    accepted, or another sender reserved it and has neither finished nor timed
    out. The reservation is an audit event, so no schema change is needed."""
    conn = _immediate()
    try:
        last = conn.execute(
            "SELECT event, at FROM approval_events WHERE approval_id = ? AND event IN "
            "('push_reserved', 'push_released', 'pushed') ORDER BY id DESC LIMIT 1",
            (row["id"],)).fetchone()
        if last is not None:
            if last["event"] == "pushed":
                conn.rollback()
                return False
            if last["event"] == "push_reserved" and \
                    datetime.fromisoformat(last["at"]) + RESERVE_FOR > now:
                conn.rollback()
                return False
        _event(conn, row, "push_reserved", now=now)
        conn.commit()
        return True
    finally:
        conn.close()


def _finish_push(row, event, now):
    conn = _conn()
    try:
        _event(conn, row, event, now=now)
        conn.commit()
    finally:
        conn.close()


def notify_new(row, now=None):
    """Push one request to the phone with its buttons on the lock screen.
    The buttons are the app's notification category; tapping one opens the app
    on that request (it never approves from the lock screen blind). A push APNs
    accepted is recorded as a 'pushed' event, so a request whose push never went
    out is sent again (needs_push). Only one sender at a time may push a request
    (_reserve_push): a second caller while one is in flight sends nothing and
    returns 0. A rejected or failed send releases the reservation."""
    import push
    now = _now(now)
    if not _reserve_push(row, now):
        return 0
    title, body, category = push_words(row)
    try:
        sent = push.notify(title, body, kind="approval",
                           data={"kind": "approval", "approval_id": row["id"],
                                 "expires_at": row["expires_at"]},
                           category=category, collapse_id=f"approval-{row['id']}")
    except BaseException:
        _finish_push(row, "push_released", now)
        raise
    _finish_push(row, "pushed" if sent >= 1 else "push_released", now)
    return sent
