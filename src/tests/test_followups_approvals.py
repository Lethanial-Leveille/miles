"""Tutoring session follow ups, Pi side: evallo_status and reschedule_offer."""

import json
import os
import sqlite3
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import database

database.DB_PATH = os.path.join(tempfile.mkdtemp(), "test_miles.db")

import pytest                                    # noqa: E402
from fastapi.testclient import TestClient        # noqa: E402

import approvals                                 # noqa: E402
import auth                                      # noqa: E402
import evallo_filter                             # noqa: E402
import push                                      # noqa: E402
import server                                    # noqa: E402

T0 = datetime(2026, 11, 28, 21, 0, tzinfo=timezone.utc)
SID = "0123456789abcdef01234567"
OTHER = "fedcba9876543210fedcba98"
ET = ZoneInfo("America/New_York")


def payload(sid=SID, **kw):
    """A session that ended 30 minutes before T0 (2:45 to 3:30 PM Eastern)."""
    p = {"session_id": sid, "first_name": "Alex", "start": "2026-11-28T14:45:00-05:00",
         "end": "2026-11-28T15:30:00-05:00", "options": ["Completed", "Canceled"]}
    p.update(kw)
    return p


def live_payload(sid=SID, **kw):
    """A session that ended 30 minutes ago by the real clock (for HTTP tests)."""
    end = datetime.now(timezone.utc).astimezone(ET) - timedelta(minutes=30)
    return payload(sid, start=(end - timedelta(minutes=45)).isoformat(timespec="seconds"),
                   end=end.isoformat(timespec="seconds"), **kw)


@pytest.fixture(autouse=True)
def late_wall_clock(request, monkeypatch):
    """Wall time is years after every fixture's two hour expiry, so any call that
    forgets to pass the supplied clock expires its own rows and fails. HTTP tests
    run on the real clock."""
    if "client" in request.fixturenames:
        return

    class Late(datetime):
        @classmethod
        def now(cls, tz=None):
            moment = datetime(2031, 1, 1, 12, 0, tzinfo=timezone.utc)
            return moment.astimezone(tz) if tz else moment.replace(tzinfo=None)
    monkeypatch.setattr(approvals, "datetime", Late)


@pytest.fixture(autouse=True)
def verified(monkeypatch):
    """The filter is active and SID is one of his sessions."""
    class Active(evallo_filter.State):
        def outcome(self, now):
            return "active"
    monkeypatch.setattr(evallo_filter, "load_state", lambda: Active(ids=frozenset({SID})))


@pytest.fixture
def pushes(monkeypatch):
    sent = []
    monkeypatch.setattr(push, "notify", lambda *a, **k: sent.append((a, k)) or 1)
    return sent


def propose(sid=SID, now=T0, **kw):
    args = dict(kind="evallo_status", summary="Alex's session", text=None, chat_name=None,
                payload=payload(sid), dedupe_key=f"evallo_followup:{sid}", now=now)
    args.update(kw)
    return approvals.propose(**args)


def event_names(aid):
    return [e["event"] for e in reversed(approvals.events()) if e["approval_id"] == aid]


# ── proposal validation ──

def test_valid_proposal_is_pending_for_two_hours(db):
    row, created = propose()
    assert created and row["status"] == "pending"
    assert datetime.fromisoformat(row["expires_at"]) - T0 == timedelta(hours=2)


@pytest.mark.parametrize("bad", [
    payload(session_id="ABC"), payload(session_id=SID + "0"), payload(session_id=SID.upper()),
    payload(first_name=""), payload(first_name="Alex Smith 3"), payload(first_name="a@b.c"),
    payload(options=["Completed"]), payload(options=["Canceled", "Completed"]),
    payload(options=["Completed", "Canceled", "No Show"]),
    payload(start="2026-11-28T15:15:00"), payload(start="nonsense"),
    payload(end="2026-11-28T14:00:00-05:00"),
    payload(start="2026-11-28T20:15:00+00:00", end="2026-11-28T21:00:00+00:00"),
])
def test_bad_payloads_are_refused(db, bad):
    with pytest.raises(ValueError):
        propose(payload=bad)


def _ended(minutes_ago):
    end = (T0 - timedelta(minutes=minutes_ago)).astimezone(ET)
    return payload(start=(end - timedelta(minutes=45)).isoformat(), end=end.isoformat())


@pytest.mark.parametrize("minutes_ago, accepted", [
    (-30, False),                # ends in the future
    (0, False),
    (14.9, False),               # not yet 15 minutes
    (15, True),                  # the 15 minute threshold is inclusive
    (359.9, True),
    (360, False),                # the six hour cutoff is exclusive
    (600, False),                # a delayed first proposal long after the cutoff
])
def test_new_request_only_for_a_session_that_ended_15_minutes_to_6_hours_ago(db, minutes_ago, accepted):
    if accepted:
        assert propose(payload=_ended(minutes_ago))[1] is True
    else:
        with pytest.raises(ValueError, match="ended|end"):
            propose(payload=_ended(minutes_ago))
    assert (len(approvals.list_pending(T0)) == 1) is accepted


def test_status_proposal_keeps_only_the_allowed_fields(db):
    row, _ = propose(payload=payload(suggestion="Completed", email="a@b.example",
                                     session={"first_name": "Alex", "last": "X"}),
                     summary="ignored text from the caller")
    assert set(row["payload"]) == set(approvals.STATUS_FIELDS)
    assert row["summary"] == "Alex's session"
    stored = json.dumps(approvals.get(row["id"], T0)) + json.dumps(approvals.events())
    assert "a@b.example" not in stored and "suggestion" not in stored and "ignored text" not in stored


@pytest.mark.parametrize("extra", [{"text": "hello Pat"}, {"chat_name": "Pat's chat"}])
def test_status_proposal_refuses_text_and_chat(db, extra):
    with pytest.raises(ValueError, match="no text or chat"):
        propose(**extra)
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM approvals").fetchone()[0] == 0
    assert "Pat" not in json.dumps(approvals.events())


def test_dedupe_key_must_match_the_id(db):
    with pytest.raises(ValueError):
        propose(dedupe_key="evallo_followup:" + OTHER)


def test_refused_while_the_filter_is_not_active(db, monkeypatch):
    for outcome in ("off", "stale", "unreadable"):
        state = evallo_filter.State(ids=frozenset({SID}))
        monkeypatch.setattr(state, "outcome", lambda now, o=outcome: o)
        monkeypatch.setattr(evallo_filter, "load_state", lambda s=state: s)
        with pytest.raises(ValueError, match="filter"):
            propose()


def test_refused_when_the_id_is_not_verified(db):
    with pytest.raises(ValueError, match="verified"):
        propose(sid=OTHER)


def test_reschedule_offer_cannot_be_proposed(db):
    with pytest.raises(ValueError):
        approvals.propose("reschedule_offer", "x", None, None, {}, "reschedule_offer:x", now=T0)


# ── choose and skip ──

def test_choose_stores_choice_status_and_audit_row_together(db):
    row, _ = propose()
    out = approvals.choose(row["id"], "Completed", now=T0 + timedelta(minutes=3))
    assert out["status"] == "approved" and out["payload"]["choice"] == "Completed"
    ev = [e for e in approvals.events() if e["approval_id"] == row["id"] and e["event"] == "approved"]
    assert ev[0]["detail"] == "choice=Completed"


def test_choose_refuses_unknown_choice_second_tap_and_expired(db):
    row, _ = propose()
    with pytest.raises(approvals.ApprovalError) as e:
        approvals.choose(row["id"], "No Show", now=T0)
    assert e.value.code == 422
    approvals.choose(row["id"], "Canceled", now=T0)
    with pytest.raises(approvals.ApprovalError) as e:
        approvals.choose(row["id"], "Completed", now=T0)
    assert e.value.code == 409
    assert approvals.get(row["id"], T0)["payload"]["choice"] == "Canceled"


def test_choose_on_expired_and_skipped(db):
    row, _ = propose()
    with pytest.raises(approvals.ApprovalError) as e:
        approvals.choose(row["id"], "Completed", now=T0 + timedelta(hours=2, minutes=1))
    assert e.value.code == 410
    assert approvals.get(row["id"], now=T0 + timedelta(hours=3))["status"] == "expired"


def test_choose_after_skip_refuses(db):
    row, _ = propose()
    approvals.decide(row["id"], False, now=T0)
    with pytest.raises(approvals.ApprovalError) as e:
        approvals.choose(row["id"], "Completed", now=T0)
    assert e.value.code == 409


def test_generic_approve_refuses_but_skip_works(db):
    row, _ = propose()
    with pytest.raises(approvals.ApprovalError) as e:
        approvals.decide(row["id"], True, now=T0)
    assert e.value.code == 422 and "hoose" in str(e.value)
    assert approvals.get(row["id"], T0)["status"] == "pending"
    assert approvals.decide(row["id"], False, now=T0)["status"] == "skipped"


def test_choose_refuses_a_plain_text_request(db, monkeypatch, tmp_path):
    row, _ = approvals.propose("evallo_reschedule", "x", None, None, {}, "k", now=T0)
    with pytest.raises(approvals.ApprovalError) as e:
        approvals.choose(row["id"], "Yes", now=T0)
    assert e.value.code == 422


def test_choose_and_skip_racing_leave_one_winner(db, monkeypatch):
    for round_ in range(5):
        sid = f"{round_:024x}"
        class Active(evallo_filter.State):
            def outcome(self, now):
                return "active"
        monkeypatch.setattr(evallo_filter, "load_state", lambda s=sid: Active(ids=frozenset({s})))
        row, _ = propose(sid=sid)
        results = []

        def run(fn):
            try:
                results.append(("ok", fn()))
            except approvals.ApprovalError as exc:
                results.append(("err", exc.code))
        threads = [threading.Thread(target=run, args=(lambda: approvals.choose(row["id"], "Completed", now=T0),)),
                   threading.Thread(target=run, args=(lambda: approvals.decide(row["id"], False, now=T0),))]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert sorted(r[0] for r in results) == ["err", "ok"]
        assert [r for r in results if r[0] == "err"][0][1] == 409
        events = [e for e in event_names(row["id"]) if e in ("approved", "skipped")]
        assert len(events) == 1


# ── dedupe and push resend ──

def test_dedupe_after_skip_and_expiry_never_asks_again(db):
    row, _ = propose()
    approvals.decide(row["id"], False, now=T0)
    again, created = propose(now=T0 + timedelta(minutes=1))
    assert not created and again["id"] == row["id"] and again["status"] == "skipped"


def test_retry_after_restart_is_refused_until_the_session_is_verified_again(db, monkeypatch, pushes):
    """The Pi saved the request, restarted before any push, and the verified set
    is gone. The Mac's retry must neither be answered nor push."""
    row, _ = propose()
    monkeypatch.setattr(evallo_filter, "load_state", lambda: evallo_filter.State())
    with pytest.raises(ValueError, match="filter"):
        propose()
    # The filter is back but a new snapshot no longer holds the session.
    class Active(evallo_filter.State):
        def outcome(self, now):
            return "active"
    monkeypatch.setattr(evallo_filter, "load_state", lambda: Active(ids=frozenset({OTHER})))
    with pytest.raises(ValueError, match="verified"):
        propose()
    assert pushes == []
    monkeypatch.setattr(evallo_filter, "load_state", lambda: Active(ids=frozenset({SID})))
    again, created = propose()
    assert not created and again["id"] == row["id"]


def test_retry_route_does_not_push_while_the_filter_is_off(client, agent, monkeypatch, pushes):
    import push as push_mod
    monkeypatch.setattr(push_mod, "notify", lambda *a, **k: 0)
    assert _agent_propose(client, agent).status_code == 201
    monkeypatch.setattr(push_mod, "notify", lambda *a, **k: pushes.append(a) or 1)
    monkeypatch.setattr(evallo_filter, "load_state", lambda: evallo_filter.State())
    assert _agent_propose(client, agent).status_code == 422
    assert pushes == []


def test_a_repeat_after_the_six_hour_cutoff_still_answers_the_existing_row(db):
    row, _ = propose()
    again, created = propose(now=T0 + timedelta(hours=7))
    assert not created and again["id"] == row["id"]


def test_insert_race_returns_the_existing_row(db, monkeypatch):
    row, _ = propose()
    # Hide the row from the first lookup so the unique index is what catches it.
    real = approvals._conn

    class Blind:
        def __init__(self, conn):
            self.conn, self.first = conn, True

        def execute(self, sql, *a):
            if self.first and "WHERE dedupe_key" in sql:
                self.first = False
                return self.conn.execute("SELECT * FROM approvals WHERE 0")
            return self.conn.execute(sql, *a)

        def __getattr__(self, name):
            return getattr(self.conn, name)
    monkeypatch.setattr(approvals, "_conn", lambda: Blind(real()))
    again, created = approvals._insert("evallo_status", "x", None, None, payload(), f"evallo_followup:{SID}", T0)
    assert not created and again["id"] == row["id"]


def test_push_is_resent_only_while_no_pushed_event(db, pushes):
    row, created = propose()
    assert created and approvals.needs_push(row, now=T0)
    assert approvals.notify_new(row) == 1
    assert "pushed" in event_names(row["id"])
    again, created = propose()
    assert not created and not approvals.needs_push(again, now=T0)


def test_failed_push_is_resent_and_expired_or_skipped_are_not(db, monkeypatch):
    monkeypatch.setattr(push, "notify", lambda *a, **k: 0)
    row, _ = propose()
    approvals.notify_new(row)
    assert "pushed" not in event_names(row["id"])
    assert approvals.needs_push(row, now=T0 + timedelta(minutes=5))
    assert not approvals.needs_push(row, now=T0 + timedelta(hours=2, seconds=1))
    approvals.decide(row["id"], False, now=T0)
    assert not approvals.needs_push(approvals.get(row["id"], T0), now=T0)


# ── claim and report ──

def test_claim_hands_out_once(db):
    row, _ = propose()
    approvals.choose(row["id"], "Completed", now=T0)
    assert [r["id"] for r in approvals.claim_approved({"evallo_status"}, now=T0)] == [row["id"]]
    assert approvals.claim_approved({"evallo_status"}, now=T0) == []


def test_completed_report_makes_no_offer(db):
    row, _ = propose()
    approvals.choose(row["id"], "Completed", now=T0)
    approvals.claim_approved(now=T0)
    approvals.report(row["id"], True, "COMPLETED", now=T0)
    assert approvals.offer_for(row["id"], T0) is None


def test_failed_canceled_report_makes_no_offer(db):
    row, _ = propose()
    approvals.choose(row["id"], "Canceled", now=T0)
    approvals.claim_approved(now=T0)
    approvals.report(row["id"], False, "unconfirmed", now=T0)
    assert approvals.offer_for(row["id"], T0) is None


def canceled_and_reported():
    row, _ = propose()
    approvals.choose(row["id"], "Canceled", now=T0)
    approvals.claim_approved(now=T0)
    approvals.report(row["id"], True, "CANCEL", now=T0)
    return row


def test_canceled_report_makes_one_offer_never_claimed(db):
    row = canceled_and_reported()
    offer = approvals.offer_for(row["id"], T0)
    assert offer["kind"] == "reschedule_offer" and offer["payload"]["options"] == ["Yes", "No"]
    assert offer["dedupe_key"] == f"reschedule_offer:{SID}"
    assert datetime.fromisoformat(offer["expires_at"]) - T0 == timedelta(hours=2)
    assert approvals.claim_approved(now=T0) == []
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM approvals WHERE kind = 'reschedule_offer'").fetchone()[0] == 1


def test_offer_yes_adds_one_task_and_finishes(db):
    row = canceled_and_reported()
    offer = approvals.offer_for(row["id"], T0)
    out = approvals.choose(offer["id"], "Yes", now=T0)
    assert out["status"] == "done"
    conn = sqlite3.connect(database.DB_PATH)
    assert [r[0] for r in conn.execute("SELECT text FROM tasks")] == ["Reschedule Alex's session"]
    with pytest.raises(approvals.ApprovalError) as e:
        approvals.choose(offer["id"], "Yes", now=T0)
    assert e.value.code == 409
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1


def test_offer_no_skips_and_adds_nothing(db):
    row = canceled_and_reported()
    offer = approvals.offer_for(row["id"], T0)
    assert approvals.choose(offer["id"], "No", now=T0)["status"] == "skipped"
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_offer_yes_failure_marks_failed(db, monkeypatch):
    row = canceled_and_reported()
    offer = approvals.offer_for(row["id"], T0)
    monkeypatch.setattr(database, "add_task", lambda *a, **k: 1 / 0)
    with pytest.raises(approvals.ApprovalError) as e:
        approvals.choose(offer["id"], "Yes", now=T0)
    assert e.value.code == 500 and approvals.get(offer["id"], T0)["status"] == "failed"


# ── push words ──

def test_push_for_status_uses_first_name_and_category(db, pushes):
    row, _ = propose()
    approvals.notify_new(row)
    (args, k), = pushes
    assert args[0] == "How did Alex's session go?"
    assert args[1] == "Saturday 2:45 PM to 3:30 PM. Canceled emails the family and cannot be undone."
    assert k["category"] == "MILES_SESSION_STATUS" and k["kind"] == "approval"
    assert k["data"]["kind"] == "approval" and k["data"]["approval_id"] == row["id"]
    assert SID not in json.dumps(args)


def test_push_for_offer(db, pushes):
    row = canceled_and_reported()
    approvals.notify_new(approvals.offer_for(row["id"], T0))
    (args, k), = pushes
    assert args[0] == "Want to reschedule Alex's session?" and k["category"] == "MILES_YESNO"
    assert k["data"]["kind"] == "approval"


# ── HTTP ──

@pytest.fixture
def client(db, monkeypatch, pushes):
    monkeypatch.setenv("MILES_JWT_SECRET", "test secret")
    server.app.dependency_overrides.clear()
    return TestClient(server.app)


def _h(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def login(client):
    return auth.create_token("Jordan")


@pytest.fixture
def agent(client, login):
    return client.post("/auth/agent", headers=_h(login)).json()["access_token"]


def _agent_propose(client, agent, **kw):
    body = {"kind": "evallo_status", "summary": "Alex's session", "payload": live_payload(),
            "dedupe_key": f"evallo_followup:{SID}"}
    body.update(kw)
    return client.post("/agent/approvals", json=body, headers=_h(agent))


def test_choose_route_needs_a_full_login(client, login, agent):
    aid = _agent_propose(client, agent).json()["approval"]["id"]
    assert client.post(f"/approvals/{aid}/choose", json={"choice": "Completed"},
                       headers=_h(agent)).status_code == 401
    device = client.post("/auth/device", headers=_h(login)).json()["access_token"]
    assert client.post(f"/approvals/{aid}/choose", json={"choice": "Completed"},
                       headers=_h(device)).status_code == 401
    assert client.post(f"/approvals/{aid}/choose", json={"choice": "Bogus"},
                       headers=_h(login)).status_code == 422
    r = client.post(f"/approvals/{aid}/choose", json={"choice": "Completed"}, headers=_h(login))
    assert r.status_code == 200 and r.json()["payload"]["choice"] == "Completed"
    assert client.post(f"/approvals/{aid}/choose", json={"choice": "Completed"},
                       headers=_h(login)).status_code == 409
    assert client.post(f"/approvals/{aid}/approve", headers=_h(login)).status_code == 409


def test_generic_approve_route_refuses_status(client, login, agent):
    aid = _agent_propose(client, agent).json()["approval"]["id"]
    assert client.post(f"/approvals/{aid}/approve", headers=_h(login)).status_code == 422
    assert client.post(f"/approvals/{aid}/skip", headers=_h(login)).json()["status"] == "skipped"


def test_agent_cannot_propose_an_offer_or_a_bad_id(client, agent):
    assert _agent_propose(client, agent, kind="reschedule_offer").status_code == 422
    r = _agent_propose(client, agent, payload=live_payload(sid=OTHER), dedupe_key=f"evallo_followup:{OTHER}")
    assert r.status_code == 422


def test_propose_route_resends_a_push_that_never_went(client, agent, monkeypatch, pushes):
    monkeypatch.setattr(push, "notify", lambda *a, **k: 0)
    r = _agent_propose(client, agent)
    assert r.status_code == 201 and r.json()["pushed"] == 0
    monkeypatch.setattr(push, "notify", lambda *a, **k: pushes.append((a, k)) or 1)
    r = _agent_propose(client, agent)
    assert r.json()["created"] is False and r.json()["pushed"] == 1
    r = _agent_propose(client, agent)
    assert r.json()["pushed"] == 0 and len(pushes) == 1


def test_canceled_flow_over_http_pushes_the_offer(client, login, agent, pushes):
    aid = _agent_propose(client, agent).json()["approval"]["id"]
    client.post(f"/approvals/{aid}/choose", json={"choice": "Canceled"}, headers=_h(login))
    claimed = client.post("/agent/approvals/claim?kinds=evallo_status", headers=_h(agent)).json()["approvals"]
    assert [c["id"] for c in claimed] == [aid]
    pushes.clear()
    client.post(f"/agent/approvals/{aid}/result", json={"ok": True, "result": "CANCEL"}, headers=_h(agent))
    assert [a[0] for a, _ in pushes] == ["Want to reschedule Alex's session?"]
    offers = [a for a in client.get("/approvals", headers=_h(login)).json()["approvals"]
              if a["kind"] == "reschedule_offer"]
    assert len(offers) == 1
    assert client.post("/agent/approvals/claim", headers=_h(agent)).json()["approvals"] == []
    r = client.post(f"/approvals/{offers[0]['id']}/choose", json={"choice": "Yes"}, headers=_h(login))
    assert r.json()["status"] == "done"


def test_heartbeat_and_job_report_accept_the_new_names(client, agent, monkeypatch):
    monkeypatch.setattr(server, "development", lambda: False)
    assert client.post("/agent/heartbeat", json={"source": "followup"}, headers=_h(agent)).status_code == 200
    r = client.post("/agent/jobs/report", headers=_h(agent),
                    json={"job": "session_followups", "day": "2026-11-28", "ok": True})
    assert r.status_code == 200


def test_follow_ups_add_no_migration(db):
    # Follow ups add no migration of their own: the schema is whatever main's
    # latest migration is (51 when they shipped, 53 since task editing and
    # tracks), and no migration is named for them.
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == database.MIGRATIONS[-1][0]
    assert not any("follow" in step.__name__ for _, step in database.MIGRATIONS)


# ── review fixes: one transaction for Yes, one winner per claim, one push in flight ──

def _offer_row():
    return approvals.offer_for(canceled_and_reported()["id"], T0)


def test_offer_yes_task_status_and_audit_row_commit_together(db):
    offer = _offer_row()
    approvals.choose(offer["id"], "Yes", now=T0)
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1
    assert "done" in event_names(offer["id"])


def test_interrupted_task_insert_leaves_no_done_receipt(db, monkeypatch):
    offer = _offer_row()
    real = database.add_task

    def insert_then_die(*a, **k):
        real(*a, **k)               # the row is written inside the open transaction
        raise RuntimeError("the Pi stopped here")
    monkeypatch.setattr(database, "add_task", insert_then_die)
    with pytest.raises(approvals.ApprovalError) as e:
        approvals.choose(offer["id"], "Yes", now=T0)
    assert e.value.code == 500
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
    row = approvals.get(offer["id"], T0)
    assert row["status"] == "failed" and row["result"] != "task added"
    assert "done" not in event_names(offer["id"])


def test_a_late_failure_path_never_overwrites_a_done_offer(db):
    offer = _offer_row()
    assert approvals.choose(offer["id"], "Yes", now=T0)["status"] == "done"
    row = approvals.get(offer["id"], T0)
    assert approvals._mark_failed(row, offer["id"], RuntimeError("x"), T0) is False
    after = approvals.get(offer["id"], T0)
    assert after["status"] == "done" and after["result"] == "task added"
    assert "failed" not in event_names(offer["id"])
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1


def test_a_failure_after_another_tap_won_returns_the_real_state(db, monkeypatch):
    offer = _offer_row()
    real = database.add_task

    def other_tap_wins(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(database, "add_task", other_tap_wins)
    monkeypatch.setattr(approvals, "_mark_failed", lambda *a, **k: False)
    assert approvals.choose(offer["id"], "Yes", now=T0)["status"] == "pending"
    monkeypatch.setattr(database, "add_task", real)


def test_a_commit_that_never_happened_leaves_the_offer_open_for_a_second_tap(db, monkeypatch):
    """A crash before the commit rolls back task, status and audit row alike."""
    offer = _offer_row()

    class Crash(BaseException):
        pass
    real = database.add_task

    def insert_then_crash(*a, **k):
        real(*a, **k)
        raise Crash()
    monkeypatch.setattr(database, "add_task", insert_then_crash)
    with pytest.raises(Crash):
        approvals.choose(offer["id"], "Yes", now=T0)
    monkeypatch.setattr(database, "add_task", real)
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
    assert approvals.get(offer["id"], T0)["status"] == "pending"
    assert approvals.choose(offer["id"], "Yes", now=T0)["status"] == "done"
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1


def test_overlapping_claims_hand_each_request_to_one_caller(db, monkeypatch):
    for round_ in range(5):
        sid = f"{round_ + 1:024x}"

        class Active(evallo_filter.State):
            def outcome(self, now):
                return "active"
        monkeypatch.setattr(evallo_filter, "load_state", lambda s=sid: Active(ids=frozenset({s})))
        row, _ = propose(sid=sid)
        approvals.choose(row["id"], "Completed", now=T0)
        got = []
        threads = [threading.Thread(target=lambda: got.append(approvals.claim_approved(now=T0)))
                   for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert sorted(len(g) for g in got) == [0, 0, 0, 1]
        assert event_names(row["id"]).count("claimed") == 1


def test_two_simultaneous_http_claims_give_one_winner(client, login, agent):
    aid = _agent_propose(client, agent).json()["approval"]["id"]
    client.post(f"/approvals/{aid}/choose", json={"choice": "Completed"}, headers=_h(login))
    got = []
    threads = [threading.Thread(target=lambda: got.append(
        client.post("/agent/approvals/claim?kinds=evallo_status", headers=_h(agent)).json()["approvals"]))
        for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(len(g) for g in got) == [0, 0, 1]
    assert event_names(aid).count("claimed") == 1
    # Only the winner can report, once.
    assert client.post(f"/agent/approvals/{aid}/result", json={"ok": True, "result": "COMPLETED"},
                       headers=_h(agent)).status_code == 200
    assert client.post(f"/agent/approvals/{aid}/result", json={"ok": True, "result": "COMPLETED"},
                       headers=_h(agent)).status_code == 409


def test_overlapping_proposals_push_once_while_the_first_is_in_flight(db, monkeypatch):
    row, _ = propose()
    started, release, sent = threading.Event(), threading.Event(), []

    def slow(*a, **k):
        sent.append(a)
        started.set()
        release.wait(5)
        return 1
    monkeypatch.setattr(push, "notify", slow)
    first = []
    t = threading.Thread(target=lambda: first.append(approvals.notify_new(row, T0)))
    t.start()
    assert started.wait(5)
    again, created = propose()
    assert not created
    assert approvals.needs_push(again, now=T0)           # nothing accepted yet ...
    assert approvals.notify_new(again, T0) == 0          # ... but a send is in flight
    release.set()
    t.join()
    assert first == [1] and len(sent) == 1
    assert event_names(row["id"]).count("pushed") == 1
    assert approvals.notify_new(again, T0) == 0 and len(sent) == 1


def test_a_rejected_push_releases_the_reservation_and_an_abandoned_one_times_out(db, monkeypatch):
    row, _ = propose()
    calls = []
    monkeypatch.setattr(push, "notify", lambda *a, **k: calls.append(1) or 0)
    assert approvals.notify_new(row, T0) == 0
    assert approvals.notify_new(row, T0) == 0 and len(calls) == 2     # released, so retried
    assert approvals._reserve_push(row, T0)                            # a sender that then died
    assert approvals.notify_new(row, T0 + timedelta(seconds=30)) == 0 and len(calls) == 2
    monkeypatch.setattr(push, "notify", lambda *a, **k: calls.append(1) or 1)
    assert approvals.notify_new(row, T0 + approvals.RESERVE_FOR + timedelta(seconds=1)) == 1
    assert len(calls) == 3


def test_a_push_that_raises_releases_the_reservation(db, monkeypatch):
    row, _ = propose()
    monkeypatch.setattr(push, "notify", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        approvals.notify_new(row, T0)
    monkeypatch.setattr(push, "notify", lambda *a, **k: 1)
    assert approvals.notify_new(row, T0) == 1


def test_result_route_survives_a_failed_offer_push_and_the_offer_is_still_due(client, login, agent, monkeypatch):
    aid = _agent_propose(client, agent).json()["approval"]["id"]
    client.post(f"/approvals/{aid}/choose", json={"choice": "Canceled"}, headers=_h(login))
    client.post("/agent/approvals/claim?kinds=evallo_status", headers=_h(agent))
    monkeypatch.setattr(push, "notify", lambda *a, **k: 1 / 0)
    r = client.post(f"/agent/approvals/{aid}/result", json={"ok": True, "result": "CANCEL"}, headers=_h(agent))
    assert r.status_code == 200
    (offer,) = approvals.unpushed_offers()
    assert offer["kind"] == "reschedule_offer"


def test_a_losing_yes_returns_the_real_skipped_row(db, monkeypatch):
    """The task add fails, and a Skip that queued behind the tap won: the tap gets
    the real current row (skipped), not a made up success."""
    offer = _offer_row()

    def boom(*a, **k):
        raise RuntimeError("boom")
    real_mark = approvals._mark_failed

    def skip_wins(row, approval_id, exc, now):
        approvals.decide(approval_id, False, now=now)
        return real_mark(row, approval_id, exc, now)         # row is settled: returns False
    monkeypatch.setattr(database, "add_task", boom)
    monkeypatch.setattr(approvals, "_mark_failed", skip_wins)
    got = approvals.choose(offer["id"], "Yes", now=T0)
    assert got["status"] == "skipped" and got["result"] != "task added"
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
