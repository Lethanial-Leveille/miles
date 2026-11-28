"""The Mac watchdog, and login-expired pushes for every saved session.

The Mac agent checks in on every run and every 30 s poll (heartbeat) and
reports each scheduled job (job_report). check(), run every five minutes by
miles-agent-watchdog.timer, pushes when:

  * there has been no heartbeat since 7 PM by 7:15 PM (the 7 PM drafts), or
  * a scheduled job did not report success within 30 minutes of its time.

One alert per job per day, with three buttons in Nova:

  Retry when awake   the Mac runs the missed job the next time it checks in
  Remind me at 7 AM  the same push again at 7 AM
  Skip tonight       nothing more about it

A job that reports success later on its own (launchd runs it on wake) closes
its alert. Texts are still only proposed, never sent, and the Mac never drafts
one for a session that has already started.

login_expired() is the one way any part of the system says a saved login
(UF Zoom, Evallo, Google) stopped working: one push per service per day, with
the exact command that fixes it and the job that failed.
"""

import json
import os
import sqlite3
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import database
import nightly_backup

TZ = ZoneInfo("America/New_York")

# job -> (when it runs, Eastern; what to call it in a push)
JOBS = {
    "draft": (time(19, 0), "The 7 PM reminder drafts"),
    "summaries": (time(21, 0), "The 9 PM Zoom summary grab"),
}
# Jobs that run on an interval, not at a time of day. They have no run time, so
# check() never raises a "missed" alert for them; they are alerted only when the
# job itself reports a failure, once per day, and a success closes the alert.
FAILURE_ONLY_JOBS = {
    "evallo_sessions": "The hourly Evallo sessions push",
    "session_followups": "The session follow up check",
    "backup": "The Pi backup",
    "backup_pull": "The Mac backup pull",
}
HOURLY_JOBS = FAILURE_ONLY_JOBS
BACKUP_JOBS = ("backup", "backup_pull")
STALE_BACKUPS = {
    "backup_stale": ("The newest verified Pi backup", 36),
    "backup_pull_stale": ("The last successful Mac pull", 72),
}
BACKUP_DETAILS = {
    "verified", "already verified", "verified; retention failed",
    "missing calendar roles", "low disk space", "required input missing",
    "file access denied", "backup operation failed", "backup interrupted",
    "unsafe permissions or file type", "invalid database input", "invalid deployed revision",
    "invalid calendar roles", "database busy", "snapshot could not be made standalone",
    "SQLite integrity check failed", "SQLite quick check failed", "scratch restore mismatch",
    "source schema mismatch", "transfer failed", "no verified set", "verification failed",
    "pull interrupted", "pull configuration invalid", "backup identity conflict",
}
GRACE = timedelta(minutes=30)
# A tapped session status the Mac has not claimed, and one it claimed and never
# reported (tutoring follow ups). Each alerts once.
UNCLAIMED_AFTER = timedelta(minutes=5)
UNREPORTED_AFTER = timedelta(minutes=10)
HEARTBEAT_BY = time(19, 15)       # and since HEARTBEAT_SINCE
HEARTBEAT_SINCE = time(19, 0)
REMIND_AT = time(7, 0)
DECISIONS = ("retry", "remind", "skip")
CATEGORY = "MILES_WATCHDOG"

MAC = "cd ~/PersonalProjects/miles-evallo-mac && .venv-evallo/bin/python"
SERVICES = {
    "zoom": ("UF Zoom", f"{MAC} scripts/zoom_login.py"),
    "google": ("Google", f"{MAC} scripts/gcal_login.py --client-secret "
                         "~/PersonalProjects/client_secret.json"),
    # The login stays on the Mac. Nothing here ever says to copy it anywhere.
    "evallo": ("Evallo", f"{MAC} scripts/evallo_login.py"),
}


def _conn():
    conn = sqlite3.connect(database.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _now(now=None):
    return (now or datetime.now(TZ)).astimezone(TZ)


def _iso(dt):
    return dt.astimezone(TZ).isoformat(timespec="seconds")


def _at(day, t):
    return datetime.combine(day, t, tzinfo=TZ)


def _push(title, body, data=None, category=None, collapse_id=None, kind="watchdog", safe=False):
    # kind, level and detail ride in the push: a plain tap opens Nova's error
    # screen with the whole message.
    data = {"kind": kind, "level": "error", "detail": body, **(data or {})}
    try:
        import push
        return push.notify(title, body, kind=kind, data=data, category=category,
                           collapse_id=collapse_id)
    except Exception as exc:
        if safe:
            print("watchdog: backup push failed", flush=True)
        else:
            print(f"watchdog: push failed ({type(exc).__name__}: {exc}): {body}", flush=True)
        return 0


# ── What the Mac sends ──

def heartbeat(source, now=None):
    """Record a check in. Returns the jobs he asked to retry that the Mac has
    not been handed yet, each handed out once: [{"job", "day"}]."""
    now = _now(now)
    conn = _conn()
    try:
        conn.execute("INSERT INTO agent_heartbeats (source, at) VALUES (?, ?) "
                     "ON CONFLICT(source) DO UPDATE SET at = excluded.at", (source, _iso(now)))
        rows = conn.execute(
            "SELECT id, job, day FROM watchdog_alerts WHERE decision = 'retry' "
            "AND retry_sent_at IS NULL AND resolved_at IS NULL").fetchall()
        for r in rows:
            conn.execute("UPDATE watchdog_alerts SET retry_sent_at = ? WHERE id = ?",
                         (_iso(now), r["id"]))
        conn.commit()
        return [{"job": r["job"], "day": r["day"]} for r in rows]
    finally:
        conn.close()


def last_heartbeat(conn):
    row = conn.execute("SELECT MAX(at) AS at FROM agent_heartbeats").fetchone()
    return datetime.fromisoformat(row["at"]) if row and row["at"] else None


def _backup_detail(detail):
    first, _, rest = detail.partition(" ")
    reason = rest if nightly_backup.SET_NAME.fullmatch(first) else detail
    return detail if reason in BACKUP_DETAILS else "backup operation failed"


def job_report(job, day, ok, detail="", now=None):
    """A scheduled job finished (ok) or could not (not ok, with why). Success
    closes that day's alert, whoever caused the run."""
    if job not in JOBS and job not in FAILURE_ONLY_JOBS:
        raise ValueError(f"Unknown job {job!r}.")
    if job in BACKUP_JOBS:
        detail = _backup_detail(detail or "")
    datetime.strptime(day, "%Y-%m-%d")
    now = _now(now)
    alert_id = None
    conn = _conn()
    try:
        conn.execute(
            "INSERT INTO agent_jobs (job, day, reported_at, ok, detail) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(job, day) DO UPDATE SET reported_at = CASE "
            "WHEN agent_jobs.job IN ('backup', 'backup_pull') "
            "AND agent_jobs.ok AND NOT excluded.ok THEN agent_jobs.reported_at "
            "ELSE excluded.reported_at END, "
            "ok = MAX(agent_jobs.ok, excluded.ok), detail = excluded.detail",
            (job, day, _iso(now), int(bool(ok)), (detail or "")[:2000]))
        if ok:
            conn.execute("UPDATE watchdog_alerts SET resolved_at = ? "
                         "WHERE job = ? AND (day = ? OR ?) AND resolved_at IS NULL",
                         (_iso(now), job, day, job in BACKUP_JOBS))
        elif job in FAILURE_ONLY_JOBS and not conn.execute(
                "SELECT 1 FROM watchdog_alerts WHERE job = ? AND day = ?", (job, day)).fetchone():
            # A failure of a report only job is alerted at once, the first time each day.
            alert_id = conn.execute(
                "INSERT INTO watchdog_alerts (job, day, reason, created_at) VALUES (?, ?, ?, ?)",
                (job, day, (detail or "no reason given")[:500], _iso(now))).lastrowid
        conn.commit()
        if alert_id is not None:
            _alert_push(conn, alert_id)
    finally:
        conn.close()


# ── The five minute check ──

def _job_done(conn, job, day):
    row = conn.execute("SELECT ok FROM agent_jobs WHERE job = ? AND day = ?",
                       (job, day.isoformat())).fetchone()
    return bool(row and row["ok"])


def _why_late(conn, job, day, now):
    """Why this job needs an alert now, or None."""
    if _job_done(conn, job, day):
        return None
    run_at, _ = JOBS[job]
    if job == "draft" and now >= _at(day, HEARTBEAT_BY):
        beat = last_heartbeat(conn)
        if beat is None or beat < _at(day, HEARTBEAT_SINCE):
            return "The Mac has not checked in since 7 PM (asleep or off?)."
    if now >= _at(day, run_at) + GRACE:
        row = conn.execute("SELECT detail FROM agent_jobs WHERE job = ? AND day = ?",
                           (job, day.isoformat())).fetchone()
        if row:
            return f"It did not finish: {row['detail'] or 'no reason given'}"
        return "It did not report in within 30 minutes."
    return None


def _backup_monitor_alert(conn, now, job, reason):
    cur = conn.execute(
        "INSERT OR IGNORE INTO watchdog_alerts (job, day, reason, created_at) "
        "VALUES (?, ?, ?, ?)", (job, now.date().isoformat(), reason, _iso(now)))
    return [cur.lastrowid] if cur.rowcount else []


_DISK_JOB = "backup_disk_low"


def _check_disk_low(conn, now, data):
    try:
        root = nightly_backup.pi_root(data)
        free = nightly_backup.disk_free(root)
    except nightly_backup.LOCAL_ERRORS:
        return
    if free is None:
        return
    new_alert_id = None
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        if free < nightly_backup.DISK_LOW_BYTES:
            free_gib = free / 1024 ** 3
            cur = conn.execute(
                "INSERT OR IGNORE INTO watchdog_alerts (job, day, reason, created_at) "
                "VALUES (?, ?, ?, ?)",
                (_DISK_JOB, now.date().isoformat(),
                 f"Pi backup disk low: {free_gib:.1f} GiB free.", _iso(now)))
            if cur.rowcount:
                new_alert_id = cur.lastrowid
        else:
            conn.execute("UPDATE watchdog_alerts SET resolved_at = ? "
                         "WHERE job = ? AND resolved_at IS NULL",
                         (_iso(now), _DISK_JOB))
    if new_alert_id is not None:
        _alert_push(conn, new_alert_id)


def _pi_report_state(conn):
    return [tuple(row) for row in conn.execute(
        "SELECT day, reported_at, ok, detail FROM agent_jobs "
        "WHERE job = 'backup' ORDER BY reported_at DESC, day DESC LIMIT 1"
    )]


def _backup_alerts(conn, now, activated, observed_pi, before_scan):
    alert_ids = []
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        if activated is None:
            return _backup_monitor_alert(
                conn, now, "backup_monitor", "Backup monitoring configuration is missing or invalid.")
        conn.execute("UPDATE watchdog_alerts SET resolved_at = ? "
                     "WHERE job = 'backup_monitor' AND resolved_at IS NULL", (_iso(now),))
        newest_pull = conn.execute(
            "SELECT MAX(reported_at) FROM agent_jobs WHERE job = 'backup_pull' AND ok = 1"
        ).fetchone()[0]
        pulled = datetime.fromisoformat(newest_pull) if newest_pull else None
        for (job, (label, limit)), observed in zip(STALE_BACKUPS.items(), (observed_pi, pulled)):
            # A Pi report committed during the scan belongs to a newer observation.
            # Apply neither a stale alert nor a stale resolution for that job.
            if job == "backup_stale" and _pi_report_state(conn) != before_scan:
                continue
            if observed is not None and observed > now:
                observed = None
            age = now - max(activated, observed) if observed is not None else now - activated
            if observed is not None and age < timedelta(hours=limit):
                conn.execute("UPDATE watchdog_alerts SET resolved_at = ? "
                             "WHERE job = ? AND resolved_at IS NULL", (_iso(now), job))
            if age >= timedelta(hours=limit):
                alert_ids.extend(_backup_monitor_alert(
                    conn, now, job, f"{label} is stale ({int(age.total_seconds() // 3600)} hours)."))
    return alert_ids


def _check_backup_age(conn, now):
    data = Path(database.DB_PATH).parent
    required = "MILES_BACKUP_MONITORING" in os.environ
    activated = None
    try:
        activated = nightly_backup.monitoring_since(data, now=now, required=required)
    except nightly_backup.LOCAL_ERRORS:
        alert_ids = _backup_alerts(conn, now, None, None, None)
    else:
        if activated is None:
            return []
        before_scan = _pi_report_state(conn)
        try:
            latest = nightly_backup.newest_verified(nightly_backup.pi_root(data), now=now)
        except nightly_backup.LOCAL_ERRORS:
            latest = None
        alert_ids = _backup_alerts(conn, now, activated, latest[0] if latest else None, before_scan)
    if not nightly_backup.PRUNING_ENABLED and activated is not None:
        _check_disk_low(conn, now, data)
    return [_alert_push(conn, alert_id) for alert_id in alert_ids]


def check(now=None):
    """Raise new alerts and repeat due 7 AM reminders. Returns what it pushed."""
    now = _now(now)
    pushed = []
    conn = _conn()
    try:
        for job in JOBS:
            # Today's run, and yesterday's when it is past midnight and that one
            # never got its alert (a Pi that was down at the time).
            for day in (now.date(), now.date() - timedelta(days=1)):
                if day < now.date() and now >= _at(now.date(), REMIND_AT):
                    continue
                if conn.execute("SELECT 1 FROM watchdog_alerts WHERE job = ? AND day = ?",
                                (job, day.isoformat())).fetchone():
                    continue
                why = _why_late(conn, job, day, now)
                if why is None:
                    continue
                cur = conn.execute(
                    "INSERT INTO watchdog_alerts (job, day, reason, created_at) VALUES (?, ?, ?, ?)",
                    (job, day.isoformat(), why, _iso(now)))
                conn.commit()
                pushed.append(_alert_push(conn, cur.lastrowid))
        pushed.extend(_check_backup_age(conn, now))
        for row in conn.execute(
                "SELECT id FROM watchdog_alerts WHERE decision = 'remind' AND remind_at <= ? "
                "AND resolved_at IS NULL", (_iso(now),)).fetchall():
            conn.execute("UPDATE watchdog_alerts SET decision = NULL, remind_at = NULL, "
                         "reminded_at = ? WHERE id = ?", (_iso(now), row["id"]))
            conn.commit()
            pushed.append(_alert_push(conn, row["id"]))
        pushed.extend(_followup_alerts(conn, now))
    finally:
        conn.close()
    _retry_offer_pushes(now)
    return pushed


def _followup_due(row, now, conn):
    """(event, title, body) if this approval row needs a follow up alert now, else
    None. It looks only at the row, so it can be asked again on a fresh read."""
    if row["kind"] != "evallo_status" or row["status"] not in ("approved", "claimed"):
        return None
    expires = datetime.fromisoformat(row["expires_at"])
    payload = json.loads(row["payload"] or "{}")
    first, choice = payload.get("first_name", "the student"), payload.get("choice", "")
    if row["status"] == "approved":
        if expires <= now or now - datetime.fromisoformat(row["decided_at"]) < UNCLAIMED_AFTER:
            return None
        at = expires.astimezone(TZ).strftime('%-I:%M %p')
        beat = last_heartbeat(conn)
        if beat is not None and now - beat <= timedelta(minutes=5):
            # The Mac is checking in, so say only what is observable.
            body = (f"Marking {first}'s session {choice} is still waiting for the Mac "
                    f"to pick it up. It expires at {at}.")
        else:
            body = (f"Marking {first}'s session {choice} is waiting. The Mac is not "
                    f"checking in. It expires at {at}.")
        return ("waiting_alerted", "Session status is waiting", body)
    if now - datetime.fromisoformat(row["claimed_at"]) < UNREPORTED_AFTER:
        return None
    return ("unreported_alerted", "Session status not confirmed",
            f"No result has been recorded yet for {first}'s session ({choice}) after 10 "
            f"minutes. If you do not see a confirmation, check Evallo.")


def _reserve_followup_alert(conn, approval_id, now):
    """Atomically decide to send one alert: under the write lock, read the row
    again, and only if it still qualifies and has no such event, write the event.
    Returns (event, title, body) to send, or None. A report that landed after the
    first scan, or another check running at the same time, makes this None."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        due = _followup_due(row, now, conn) if row else None
        if due is None or conn.execute(
                "SELECT 1 FROM approval_events WHERE approval_id = ? AND event = ?",
                (approval_id, due[0])).fetchone():
            conn.rollback()
            return None
        conn.execute("INSERT INTO approval_events (at, approval_id, event, kind, chat_name, text, "
                     "detail) VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (_iso(now), approval_id, due[0], row["kind"], row["chat_name"], row["text"],
                      json.loads(row["payload"] or "{}").get("choice", "")))
        conn.commit()
        return due
    except BaseException:
        conn.rollback()
        raise


def _followup_alerts(conn, now):
    """One push each for a tapped session status the Mac never claimed, and one
    it claimed but never reported. The approval_events row is written BEFORE the
    push, and only if the request still qualifies at that moment, so a crash or a
    rerun can lose an alert but never repeat it, and a result that arrived while
    this check was sending is never contradicted. Finished and expired requests
    are not alerted."""
    out = []
    ids = [r["id"] for r in conn.execute(
        "SELECT id FROM approvals WHERE kind = 'evallo_status' "
        "AND status IN ('approved', 'claimed')").fetchall()]
    for approval_id in ids:
        due = _reserve_followup_alert(conn, approval_id, now)
        if due is None:
            continue
        event, title, body = due
        # The event stays (once only), but a result recorded since the reservation
        # means the alert would be wrong, so the push is skipped.
        cur = conn.execute("SELECT status FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        # Same for the waiting alert: if the Mac claimed it since, it is no longer waiting.
        want = {"unreported_alerted": "claimed"}.get(event, "approved")
        if cur is None or cur["status"] != want:
            continue
        _push(title, body, data={"approval_id": approval_id},
              collapse_id=f"followup-{approval_id}-{event}")
        out.append(body)
    return out


def _retry_offer_pushes(now):
    """A reschedule question whose push was never accepted (APNs took none, or the
    Pi restarted after the Mac's report) is sent again here, on its own, until it
    is pushed, answered or expires."""
    import approvals
    for offer in approvals.unpushed_offers(now):
        try:
            approvals.notify_new(offer, now)
        except Exception as exc:
            print(f"watchdog: offer push failed ({type(exc).__name__})", flush=True)


def _alert_push(conn, alert_id):
    a = conn.execute("SELECT * FROM watchdog_alerts WHERE id = ?", (alert_id,)).fetchone()
    day = datetime.strptime(a["day"], "%Y-%m-%d").strftime("%a %b %-d")
    backup_alert = a["job"] in BACKUP_JOBS or (a["job"] in STALE_BACKUPS or a["job"] == "backup_monitor"
                                                or a["job"] == _DISK_JOB)
    if a["job"] in STALE_BACKUPS or a["job"] == "backup_monitor" or a["job"] == _DISK_JOB:
        body = a["reason"]
    elif a["job"] in FAILURE_ONLY_JOBS:
        body = f"{FAILURE_ONLY_JOBS[a['job']]} failed on {day}. {a['reason']}"
    else:
        body = f"{JOBS[a['job']][1]} for {day} did not run. {a['reason']}"
    _push("Backup needs attention" if backup_alert else "Mac missed a job", body,
          data={"watchdog_id": a["id"]}, category=None if backup_alert else CATEGORY,
          collapse_id=f"watchdog-{a['id']}", safe=backup_alert)
    conn.execute("UPDATE watchdog_alerts SET pushed_at = ? WHERE id = ?",
                 (_iso(_now()), alert_id))
    conn.commit()
    return body


# ── What he taps ──

class AlertError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def next_remind_time(now):
    at = _at(now.date(), REMIND_AT)
    return at if at > now else at + timedelta(days=1)


def decide(alert_id, decision, now=None):
    if decision not in DECISIONS:
        raise AlertError(422, f"Unknown decision {decision!r}.")
    now = _now(now)
    conn = _conn()
    try:
        a = conn.execute("SELECT * FROM watchdog_alerts WHERE id = ?", (alert_id,)).fetchone()
        if a is None:
            raise AlertError(404, "No such alert.")
        if decision == "retry" and (a["job"] in BACKUP_JOBS or (a["job"] in STALE_BACKUPS
                                                                   or a["job"] == "backup_monitor"
                                                                   or a["job"] == _DISK_JOB)):
            raise AlertError(422, "Run backup retries manually.")
        if a["resolved_at"]:
            return {"status": "already_done", "message": "That job has since run on its own."}
        remind_at = _iso(next_remind_time(now)) if decision == "remind" else None
        conn.execute("UPDATE watchdog_alerts SET decision = ?, decided_at = ?, remind_at = ?, "
                     "retry_sent_at = NULL, resolved_at = ? WHERE id = ?",
                     (decision, _iso(now), remind_at,
                      _iso(now) if decision == "skip" else None, alert_id))
        conn.commit()
    finally:
        conn.close()
    return {"status": decision, "message": {
        "retry": "The Mac will run it the next time it checks in.",
        "remind": "I'll ask again at 7 AM.",
        "skip": "Skipped. Nothing more about it.",
    }[decision]}


def open_alerts():
    conn = _conn()
    try:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM watchdog_alerts WHERE resolved_at IS NULL ORDER BY id DESC LIMIT 20")]
    finally:
        conn.close()


# ── Saved logins ──

def login_expired(service, job, now=None):
    """Push "<Service> login expired" with the command that fixes it, at most
    once per service per day. Returns whether this call pushed."""
    if service not in SERVICES:
        raise ValueError(f"Unknown service {service!r}.")
    name, command = SERVICES[service]
    now = _now(now)
    conn = _conn()
    try:
        try:
            conn.execute("INSERT INTO login_alerts (service, day, job, at) VALUES (?, ?, ?, ?)",
                         (service, now.date().isoformat(), (job or "")[:200], _iso(now)))
            conn.commit()
        except sqlite3.IntegrityError:
            return False
    finally:
        conn.close()
    _push(f"{name} login expired",
          f"{name} login expired (password change?). On the Mac run: {command}  "
          f"Failed job: {job}.", collapse_id=f"login-{service}", kind="login")
    return True
