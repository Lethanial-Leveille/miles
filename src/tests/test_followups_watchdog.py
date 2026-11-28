"""The two once-only alerts for a tapped session status, and the new hourly job."""

import sqlite3
from datetime import datetime, timedelta

import pytest

import agent_watchdog as W
import approvals
import database
import evallo_filter
import push

ET = W.TZ
T0 = datetime(2026, 11, 28, 16, 0, tzinfo=ET)
SID = "0123456789abcdef01234567"


@pytest.fixture
def pushes(monkeypatch):
    sent = []
    monkeypatch.setattr(push, "notify", lambda title, body, **k: sent.append((title, body, k)) or 1)
    return sent


@pytest.fixture(autouse=True)
def verified(monkeypatch):
    class Active(evallo_filter.State):
        def outcome(self, now):
            return "active"
    monkeypatch.setattr(evallo_filter, "load_state", lambda: Active(ids=frozenset({SID})))


def tapped(choice="Completed"):
    row, _ = approvals.propose(
        "evallo_status", "Alex's session", None, None,
        {"session_id": SID, "first_name": "Alex", "start": "2026-11-28T14:45:00-05:00",
         "end": "2026-11-28T15:30:00-05:00", "options": ["Completed", "Canceled"]},
        f"evallo_followup:{SID}", now=T0)
    approvals.choose(row["id"], choice, now=T0)
    return row["id"]


def test_unclaimed_alert_after_five_minutes_once(db, pushes):
    tapped()
    assert W.check(now=T0 + timedelta(minutes=4)) == []
    (body,) = W.check(now=T0 + timedelta(minutes=5))
    assert body == ("Marking Alex's session Completed is waiting. The Mac is not checking in. "
                    "It expires at 6:00 PM.")
    assert W.check(now=T0 + timedelta(minutes=30)) == [] and len(pushes) == 1


def test_event_is_written_before_the_push(db, monkeypatch):
    aid = tapped()
    seen = []

    def spy(title, body, **k):
        conn = sqlite3.connect(database.DB_PATH)
        seen.append(conn.execute("SELECT COUNT(*) FROM approval_events WHERE approval_id = ? "
                                 "AND event = 'waiting_alerted'", (aid,)).fetchone()[0])
        return 0
    monkeypatch.setattr(push, "notify", spy)
    W.check(now=T0 + timedelta(minutes=6))
    W.check(now=T0 + timedelta(minutes=7))
    assert seen == [1]


def test_claimed_in_time_has_no_waiting_alert(db, pushes):
    tapped()
    approvals.claim_approved(now=T0 + timedelta(minutes=2))
    assert W.check(now=T0 + timedelta(minutes=6)) == []


def test_unreported_alert_after_ten_minutes_once(db, pushes):
    tapped("Canceled")
    approvals.claim_approved(now=T0 + timedelta(minutes=1))
    assert W.check(now=T0 + timedelta(minutes=10)) == []
    (body,) = W.check(now=T0 + timedelta(minutes=11))
    assert body == ("No result has been recorded yet for Alex's session (Canceled) after 10 "
                    "minutes. If you do not see a confirmation, check Evallo.")
    assert W.check(now=T0 + timedelta(minutes=40)) == [] and len(pushes) == 1


def test_finished_and_expired_requests_are_not_alerted(db, pushes, monkeypatch):
    aid = tapped()
    approvals.claim_approved(now=T0 + timedelta(minutes=1))
    approvals.report(aid, True, "COMPLETED", now=T0 + timedelta(minutes=3))
    assert W.check(now=T0 + timedelta(minutes=30)) == []
    sid2 = "aaaaaaaaaaaaaaaaaaaaaaaa"
    state = evallo_filter.State(ids=frozenset({sid2}))
    monkeypatch.setattr(state, "outcome", lambda now: "active")
    monkeypatch.setattr(evallo_filter, "load_state", lambda: state)
    row, _ = approvals.propose(
        "evallo_status", "Jordan", None, None,
        {"session_id": sid2, "first_name": "Jordan", "start": "2026-11-28T14:45:00-05:00",
         "end": "2026-11-28T15:30:00-05:00", "options": ["Completed", "Canceled"]},
        f"evallo_followup:{sid2}", now=T0)
    approvals.choose(row["id"], "Completed", now=T0)
    # Nobody claimed it and it has expired: no alert.
    assert W.check(now=T0 + timedelta(hours=2, minutes=1)) == []
    assert pushes == []


def test_followup_job_alerts_like_the_sessions_push(db, pushes):
    assert W.HOURLY_JOBS["session_followups"] == "The session follow up check"
    W.job_report("session_followups", "2026-11-28", False, "login expired", now=T0)
    assert "The session follow up check failed" in pushes[0][1]


# ── review fixes ──

def second_claimed(monkeypatch):
    """A second tapped session, so one check can have two rows."""
    sid2 = "aaaaaaaaaaaaaaaaaaaaaaaa"
    state = evallo_filter.State(ids=frozenset({SID, sid2}))
    monkeypatch.setattr(state, "outcome", lambda now: "active")
    monkeypatch.setattr(evallo_filter, "load_state", lambda: state)
    row, _ = approvals.propose(
        "evallo_status", "Jordan", None, None,
        {"session_id": sid2, "first_name": "Jordan", "start": "2026-11-28T14:45:00-05:00",
         "end": "2026-11-28T15:30:00-05:00", "options": ["Completed", "Canceled"]},
        f"evallo_followup:{sid2}", now=T0)
    approvals.choose(row["id"], "Completed", now=T0)
    return row["id"]


def test_a_report_that_lands_during_the_check_is_not_contradicted(db, monkeypatch):
    tapped("Completed")
    second = second_claimed(monkeypatch)
    approvals.claim_approved(now=T0 + timedelta(minutes=1))
    sent = []

    def spy(title, body, **k):
        sent.append(body)
        if len(sent) == 1:      # the Mac reports the later row while the first push is sending
            approvals.report(second, True, "COMPLETED", now=T0 + timedelta(minutes=12))
        return 1
    monkeypatch.setattr(push, "notify", spy)
    W.check(now=T0 + timedelta(minutes=12))
    assert len(sent) == 1 and "Alex" in sent[0]
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM approval_events WHERE approval_id = ? "
                        "AND event = 'unreported_alerted'", (second,)).fetchone()[0] == 0


def test_two_overlapping_checks_alert_once(db, pushes):
    aid = tapped("Canceled")
    approvals.claim_approved(now=T0 + timedelta(minutes=1))
    now = T0 + timedelta(minutes=12)
    a, b = W._conn(), W._conn()
    try:
        assert W._reserve_followup_alert(a, aid, now) is not None
        assert W._reserve_followup_alert(b, aid, now) is None
    finally:
        a.close()
        b.close()


def test_a_reschedule_question_whose_push_failed_is_sent_again(db, monkeypatch, pushes):
    aid = tapped("Canceled")
    approvals.claim_approved(now=T0 + timedelta(minutes=1))
    approvals.report(aid, True, "CANCEL", now=T0 + timedelta(minutes=2))
    offer = approvals.offer_for(aid, T0 + timedelta(minutes=2))
    monkeypatch.setattr(push, "notify", lambda *a, **k: 0)          # APNs takes none
    assert approvals.notify_new(offer, T0 + timedelta(minutes=2)) == 0
    sent = []
    monkeypatch.setattr(push, "notify", lambda title, body, **k: sent.append(title) or 1)
    W.check(now=T0 + timedelta(minutes=10))                         # a fresh process after a restart
    assert sent == ["Want to reschedule Alex's session?"]
    W.check(now=T0 + timedelta(minutes=15))
    assert len(sent) == 1                                           # delivered, so not again


def test_an_answered_offer_is_not_retried(db, pushes):
    aid = tapped("Canceled")
    approvals.claim_approved(now=T0 + timedelta(minutes=1))
    approvals.report(aid, True, "CANCEL", now=T0 + timedelta(minutes=2))
    offer = approvals.offer_for(aid, T0 + timedelta(minutes=2))
    approvals.decide(offer["id"], False, now=T0 + timedelta(minutes=3))
    W.check(now=T0 + timedelta(minutes=10))
    assert pushes == []


def _beat(at):
    conn = sqlite3.connect(database.DB_PATH)
    conn.execute("INSERT OR REPLACE INTO agent_heartbeats (source, at) VALUES ('mac', ?)",
                 (at.isoformat(timespec="seconds"),))
    conn.commit()
    conn.close()


def test_waiting_alert_says_only_the_fact_when_the_mac_checked_in(db, pushes):
    tapped()
    _beat(T0 + timedelta(minutes=5))
    (body,) = W.check(now=T0 + timedelta(minutes=6))
    assert body == ("Marking Alex's session Completed is still waiting for the Mac to pick it "
                    "up. It expires at 6:00 PM.")
    assert "not checking in" not in body


def test_waiting_alert_keeps_the_not_checking_in_wording_when_the_heartbeat_is_old(db, pushes):
    tapped()
    _beat(T0 - timedelta(minutes=1))
    (body,) = W.check(now=T0 + timedelta(minutes=6))
    assert "The Mac is not checking in." in body


def test_a_report_between_reservation_and_send_sends_nothing(db, monkeypatch, pushes):
    aid = tapped("Canceled")
    approvals.claim_approved(now=T0 + timedelta(minutes=1))
    real = W._reserve_followup_alert

    def reserve_then_report(conn, approval_id, now):
        due = real(conn, approval_id, now)
        approvals.report(aid, True, "CANCEL", now=now)
        return due
    monkeypatch.setattr(W, "_reserve_followup_alert", reserve_then_report)
    assert W.check(now=T0 + timedelta(minutes=12)) == []
    assert not [p for p in pushes if p[0] == "Session status not confirmed"]
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM approval_events WHERE approval_id = ? "
                        "AND event = 'unreported_alerted'", (aid,)).fetchone()[0] == 1


def test_unreported_normal_case_sends_exactly_once(db, pushes):
    tapped("Canceled")
    approvals.claim_approved(now=T0 + timedelta(minutes=1))
    W.check(now=T0 + timedelta(minutes=12))
    W.check(now=T0 + timedelta(minutes=13))
    assert len(pushes) == 1


def test_a_claim_between_reservation_and_send_sends_no_waiting_alert(db, monkeypatch, pushes):
    aid = tapped("Completed")
    real = W._reserve_followup_alert

    def reserve_then_claim(conn, approval_id, now):
        due = real(conn, approval_id, now)
        approvals.claim_approved(now=now)
        return due
    monkeypatch.setattr(W, "_reserve_followup_alert", reserve_then_claim)
    assert W.check(now=T0 + timedelta(minutes=6)) == []
    assert pushes == []
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM approval_events WHERE approval_id = ? "
                        "AND event = 'waiting_alerted'", (aid,)).fetchone()[0] == 1
