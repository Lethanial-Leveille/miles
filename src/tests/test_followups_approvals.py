"""Tutoring session follow ups, Pi side: evallo_status and reschedule_offer."""

import json
import os
import sqlite3
import tempfile
import threading
from datetime import datetime, timedelta, timezone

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


def payload(sid=SID, **kw):
    p = {"session_id": sid, "first_name": "Alex", "start": "2026-11-28T15:15:00-05:00",
         "end": "2026-11-28T16:00:00-05:00", "options": ["Completed", "Canceled"]}
    p.update(kw)
    return p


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
    payload(end="2026-11-28T15:00:00-05:00"),
    payload(start="2026-11-28T20:15:00+00:00", end="2026-11-28T21:00:00+00:00"),
])
def test_bad_payloads_are_refused(db, bad):
    with pytest.raises(ValueError):
        propose(payload=bad)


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
    assert approvals.get(row["id"])["payload"]["choice"] == "Canceled"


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
    assert approvals.get(row["id"])["status"] == "pending"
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


def test_existing_row_is_answered_even_after_the_filter_goes_off(db, monkeypatch):
    row, _ = propose()
    monkeypatch.setattr(evallo_filter, "load_state", lambda: evallo_filter.State())
    again, created = propose()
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
    assert not approvals.needs_push(approvals.get(row["id"]), now=T0)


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
    assert approvals.offer_for(row["id"]) is None


def test_failed_canceled_report_makes_no_offer(db):
    row, _ = propose()
    approvals.choose(row["id"], "Canceled", now=T0)
    approvals.claim_approved(now=T0)
    approvals.report(row["id"], False, "unconfirmed", now=T0)
    assert approvals.offer_for(row["id"]) is None


def canceled_and_reported():
    row, _ = propose()
    approvals.choose(row["id"], "Canceled", now=T0)
    approvals.claim_approved(now=T0)
    approvals.report(row["id"], True, "CANCEL", now=T0)
    return row


def test_canceled_report_makes_one_offer_never_claimed(db):
    row = canceled_and_reported()
    offer = approvals.offer_for(row["id"])
    assert offer["kind"] == "reschedule_offer" and offer["payload"]["options"] == ["Yes", "No"]
    assert offer["dedupe_key"] == f"reschedule_offer:{SID}"
    assert datetime.fromisoformat(offer["expires_at"]) - T0 == timedelta(hours=2)
    assert approvals.claim_approved(now=T0) == []
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM approvals WHERE kind = 'reschedule_offer'").fetchone()[0] == 1


def test_offer_yes_adds_one_task_and_finishes(db):
    row = canceled_and_reported()
    offer = approvals.offer_for(row["id"])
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
    offer = approvals.offer_for(row["id"])
    assert approvals.choose(offer["id"], "No", now=T0)["status"] == "skipped"
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0


def test_offer_yes_failure_marks_failed(db, monkeypatch):
    row = canceled_and_reported()
    offer = approvals.offer_for(row["id"])
    monkeypatch.setattr(database, "add_task", lambda *a, **k: 1 / 0)
    with pytest.raises(approvals.ApprovalError) as e:
        approvals.choose(offer["id"], "Yes", now=T0)
    assert e.value.code == 500 and approvals.get(offer["id"])["status"] == "failed"


# ── push words ──

def test_push_for_status_uses_first_name_and_category(db, pushes):
    row, _ = propose()
    approvals.notify_new(row)
    (args, k), = pushes
    assert args[0] == "How did Alex's session go?"
    assert args[1] == "Saturday 3:15 PM to 4:00 PM. Canceled emails the family and cannot be undone."
    assert k["category"] == "MILES_SESSION_STATUS" and k["kind"] == "approval"
    assert k["data"]["kind"] == "approval" and k["data"]["approval_id"] == row["id"]
    assert SID not in json.dumps(args)


def test_push_for_offer(db, pushes):
    row = canceled_and_reported()
    approvals.notify_new(approvals.offer_for(row["id"]))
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
    return auth.create_token("Lethanial")


@pytest.fixture
def agent(client, login):
    return client.post("/auth/agent", headers=_h(login)).json()["access_token"]


def _agent_propose(client, agent, **kw):
    body = {"kind": "evallo_status", "summary": "Alex's session", "payload": payload(),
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
    r = _agent_propose(client, agent, payload=payload(sid=OTHER), dedupe_key=f"evallo_followup:{OTHER}")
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


def test_schema_version_stays_fifty(db):
    conn = sqlite3.connect(database.DB_PATH)
    assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == 50
