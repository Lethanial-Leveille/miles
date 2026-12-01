"""Hevy edit approvals (piece C of docs/work/pause-schedules-coach-contract.md,
migration 056): the card, the full field compare, the PUT that keeps every
field it was not asked to change, the read back, the backup, the split, the
expiries, the Pi only claim and the approvals table rebuild. Hevy is faked
(fake_hevy.py); made up routines only (Lift L1 to L3)."""

import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest
import requests
from fastapi.testclient import TestClient

import approvals
import auth
import database
import hevy_cards
import server
from fake_hevy import LB, FakeHevy, install, lift_l1, lift_l2, lift_l3

T0 = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)


@pytest.fixture
def hevy(db, monkeypatch, tmp_path):
    return install(monkeypatch, tmp_path, FakeHevy(lift_l1(), lift_l2(), lift_l3()))


def raise_squat(lb=235):
    return [{"type": "set_working", "template_id": "SQ", "weight_kg": lb * LB}]


def card(hevy, entries=None, ttl=hevy_cards.ASKED_TTL, **kw):
    entries = entries or [(hevy.routines["r1"], raise_squat())]
    rows = hevy_cards.propose("edit", "Raise squat", entries, ttl, now=T0, **kw)
    return rows


def approve(row, now=None):
    approvals.decide(row["id"], True, now=now or T0 + timedelta(minutes=1))
    return hevy_cards.run_approved(row["id"], now=now or T0 + timedelta(minutes=1))


# ── Proposal ──

def test_a_card_holds_the_full_before_and_after_and_the_snapshot(hevy):
    [row] = card(hevy)
    assert row["kind"] == "hevy_routine_edit" and row["status"] == "pending"
    detail = row["detail"]
    assert "-    Set 2: 5 to 8 reps at 225 pounds" in detail
    assert "+    Set 2: 5 to 8 reps at 235 pounds" in detail
    assert "     Set 1: 5 reps at 135 pounds (warmup)" in detail, "unchanged lines are shown too"
    raw = approvals.raw(row["id"])
    assert raw["payload"]["routines"][0]["snapshot"] == hevy.routines["r1"]
    assert hevy.puts == []


def test_a_proposal_that_changes_nothing_makes_no_card(hevy):
    assert card(hevy, [(hevy.routines["r1"], raise_squat(225))]) == []


# ── Apply ──

def test_approve_applies_reads_back_and_says_updated(hevy):
    [row] = card(hevy)
    done = approve(row)
    assert done["status"] == "done"
    assert done["result"] == "Updated Lift L1. Refresh routines in the Hevy app."
    squat = hevy.routines["r1"]["exercises"][0]
    assert [round(s["weight_kg"] / LB) for s in squat["sets"]] == [135, 235, 235, 235]


def test_the_put_keeps_every_field_it_was_not_asked_to_change(hevy):
    [row] = card(hevy)
    approve(row)
    _, body = hevy.puts[-1]
    squat, extension = body["routine"]["exercises"]
    assert squat["notes"] == "Brace hard." and squat["rest_seconds"] == 180
    assert squat["sets"][0]["type"] == "warmup" and squat["sets"][0]["weight_kg"] == pytest.approx(135 * LB)
    assert all(s["rep_range"] == {"start": 5, "end": 8} for s in squat["sets"][1:])
    assert extension["rest_seconds"] == 75
    assert [s["weight_kg"] for s in extension["sets"]] == [150 * LB, 150 * LB]
    assert body["routine"]["title"] == "Lift L1"


@pytest.mark.parametrize("change", [
    lambda r: r.update(title="Lift L1 new"),
    lambda r: r.update(notes="new notes"),
    lambda r: r.update(folder_id=99),
    lambda r: r["exercises"][0].update(exercise_template_id="FSQ"),
    lambda r: r["exercises"][0].update(superset_id=1),
    lambda r: r["exercises"][0].update(rest_seconds=120),
    lambda r: r["exercises"][0].update(notes="other"),
    lambda r: r["exercises"][0]["sets"][1].update(type="failure"),
    lambda r: r["exercises"][0]["sets"][1].update(weight_kg=230 * LB),
    lambda r: r["exercises"][0]["sets"][1].update(reps=6),
    lambda r: r["exercises"][0]["sets"][1].update(rep_range={"start": 6, "end": 8}),
    lambda r: r["exercises"][0]["sets"][1].update(duration_seconds=30),
    lambda r: r["exercises"][0]["sets"][1].update(distance_meters=100),
    lambda r: r["exercises"][1]["sets"].pop(),
    lambda r: r["exercises"].reverse(),
])
def test_any_change_in_hevy_since_the_proposal_refuses_and_writes_nothing(hevy, change):
    [row] = card(hevy)
    change(hevy.routines["r1"])
    done = approve(row)
    assert done["status"] == "failed"
    assert done["result"] == ("Your routine changed in Hevy since this was proposed. Nothing was changed. "
                              "I can propose it again.")
    assert hevy.puts == []


def test_zero_and_none_read_the_same_so_old_rows_do_not_look_changed(hevy):
    [row] = card(hevy)
    for s in hevy.routines["r1"]["exercises"][1]["sets"]:
        s.update(duration_seconds=0, distance_meters=0)
    assert approve(row)["status"] == "done"


def test_a_read_back_mismatch_puts_the_backup_back_and_says_so(hevy):
    [row] = card(hevy)
    before = [dict(s) for s in hevy.routines["r1"]["exercises"][0]["sets"]]
    hevy.mangle = lambda stored: stored["exercises"][1].update(rest_seconds=10)
    done = approve(row)
    assert done["status"] == "failed"
    assert done["result"] == "Hevy didn't save Lift L1 as planned. I put it back as it was."
    assert len(hevy.puts) == 2
    assert hevy.routines["r1"]["exercises"][0]["sets"][1]["weight_kg"] == pytest.approx(before[1]["weight_kg"])
    assert hevy.routines["r1"]["exercises"][1]["rest_seconds"] == 75


def test_a_failed_put_back_names_the_backup(hevy):
    [row] = card(hevy)
    hevy.mangle = lambda stored: stored["exercises"][1].update(rest_seconds=10)
    hevy.fail_restore = True
    done = approve(row)
    assert done["result"].startswith("Hevy didn't save Lift L1 as planned and I couldn't put it back. "
                                     "The backup is ")
    path = done["result"].split("The backup is ")[1].rstrip(".")
    assert os.path.exists(path)


def test_the_backup_is_mode_600_and_old_ones_go_after_90_days(hevy):
    os.makedirs(hevy_cards.BACKUP_DIR)
    old = os.path.join(hevy_cards.BACKUP_DIR, "card_1_r1_2026-01-01T000000.json")
    other = os.path.join(hevy_cards.BACKUP_DIR, "progress_r1_2026-01-01T000000.json")
    for path in (old, other):
        with open(path, "w") as f:
            f.write("{}")
        os.utime(path, (time.time() - 91 * 86400,) * 2)
    [row] = card(hevy)
    approve(row)
    [made] = [n for n in os.listdir(hevy_cards.BACKUP_DIR) if n.startswith(f"card_{row['id']}_")]
    assert os.stat(os.path.join(hevy_cards.BACKUP_DIR, made)).st_mode & 0o777 == 0o600
    assert not os.path.exists(old) and os.path.exists(other), "only this module's own backups are pruned"


def test_a_card_over_several_routines_stops_at_the_first_failure_and_reports(hevy):
    entries = [(hevy.routines["r1"], raise_squat()),
               (hevy.routines["r2"], [{"type": "set_working", "template_id": "BP", "weight_kg": 190 * LB}]),
               (hevy.routines["r3"], [{"type": "set_working", "template_id": "PU", "count": 2}])]
    [row] = card(hevy, entries)
    calls = {"n": 0}
    real = hevy.put

    def put(rid, body):
        real(rid, body)
        calls["n"] += 1
        if rid == "r2" and calls["n"] == 2:
            hevy.routines["r2"]["exercises"][0]["rest_seconds"] = 5     # saved wrong
    hevy_cards._put = put
    done = approve(row)
    assert done["status"] == "failed"
    assert done["result"] == ("Updated Lift L1. Hevy didn't save Lift L2 as planned. I put it back as it was. "
                              "Not tried: Lift L3. Refresh routines in the Hevy app.")
    assert len(hevy.routines["r3"]["exercises"][0]["sets"]) == 3


def test_a_second_approve_is_refused_as_already_used(hevy):
    [row] = card(hevy)
    approve(row)
    with pytest.raises(approvals.ApprovalError) as refused:
        approvals.decide(row["id"], True, now=T0 + timedelta(minutes=2))
    assert refused.value.code == 409
    assert str(refused.value) == "Nothing was changed. That card was already used."
    assert hevy_cards.run_approved(row["id"])["status"] == "done"
    assert len(hevy.puts) == 1


def test_two_cards_for_one_routine_never_write_over_each_other(hevy):
    # Review, Nov 30 2026: the read, compare, PUT, read back and restore of
    # one routine run under one lock across processes, so the second card
    # reads after the first wrote, finds the routine changed, and writes nothing.
    import threading
    [first] = card(hevy)
    [second] = card(hevy, [(hevy.routines["r1"], [{"type": "set_working", "template_id": "LE",
                                                     "weight_kg": 160 * LB}])])
    for row in (first, second):
        approvals.decide(row["id"], True, now=T0 + timedelta(minutes=1))
    entered, release = threading.Event(), threading.Event()
    real_put = hevy.put

    def slow_put(routine_id, body):
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        real_put(routine_id, body)

    hevy_cards._put = slow_put       # the fixture's monkeypatch restores it
    done = {}
    one = threading.Thread(target=lambda: done.update(a=hevy_cards.run_approved(first["id"], now=T0)))
    one.start()
    assert entered.wait(5)
    reads_while_held = hevy.reads
    two = threading.Thread(target=lambda: done.update(b=hevy_cards.run_approved(second["id"], now=T0)))
    two.start()
    time.sleep(0.3)
    assert hevy.reads == reads_while_held, "the second card waited for the lock before reading"
    release.set()
    one.join(5)
    two.join(5)
    assert done["a"]["status"] == "done"
    assert done["b"]["status"] == "failed" and "changed in Hevy since" in done["b"]["result"]
    assert len(hevy.puts) == 1


def test_a_routine_lock_held_too_long_says_try_again_and_touches_nothing(hevy, monkeypatch):
    # Second review nit, Nov 30 2026: the wait for the routine lock is bounded.
    import fcntl
    monkeypatch.setattr(hevy_cards, "LOCK_WAIT_S", 0.3)
    [row] = card(hevy)
    approvals.decide(row["id"], True, now=T0 + timedelta(minutes=1))
    reads = hevy.reads
    with open(f"{database.DB_PATH}.hevy-r1.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)      # another process applying a card to r1
        started = time.monotonic()
        done = hevy_cards.run_approved(row["id"], now=T0 + timedelta(minutes=1))
        waited = time.monotonic() - started
        fcntl.flock(held, fcntl.LOCK_UN)
    assert waited < 5
    assert done["status"] == "failed"
    assert "wasn't tried" in done["result"] and "propose it again in a minute" in done["result"]
    assert hevy.puts == [] and hevy.reads == reads


def test_the_agent_cannot_report_a_result_for_a_card_the_pi_claimed(hevy):
    # Review, Nov 30 2026: only the claimant settles a claimed request.
    [row] = card(hevy)
    approvals.decide(row["id"], True, now=T0 + timedelta(minutes=1))
    assert approvals.claim_for_pi(row["id"], now=T0 + timedelta(minutes=1)) is not None
    with pytest.raises(approvals.ApprovalError) as refused:
        approvals.report(row["id"], True, "done by the Mac")
    assert refused.value.code == 403
    assert approvals.raw(row["id"])["status"] == "claimed"
    assert approvals.report(row["id"], True, "Updated.", claimant="pi") == "done"


def test_a_fresh_proposal_skips_what_already_matches(hevy):
    [row] = card(hevy, [(hevy.routines["r1"], raise_squat()), (hevy.routines["r2"], [])])
    assert approvals.raw(row["id"])["payload"]["routines"][0]["routine_id"] == "r1"
    assert len(approvals.raw(row["id"])["payload"]["routines"]) == 1
    approve(row)
    assert card(hevy, [(hevy.routines["r1"], raise_squat())]) == [], "already at the target"


@pytest.mark.parametrize("error, said", [
    (requests.Timeout("slow"), "Hevy didn't answer in time."),
    (requests.HTTPError(response=type("R", (), {"status_code": 401})()), "Hevy refused the key."),
    (requests.HTTPError(response=type("R", (), {"status_code": 429})()),
     "Hevy asked to slow down. Try again in a minute."),
])
def test_a_hevy_error_before_any_write_changes_nothing(hevy, error, said):
    [row] = card(hevy)
    hevy.read_error = error
    done = approve(row)
    assert done["status"] == "failed" and done["result"] == f"Nothing was changed. {said}"
    assert hevy.puts == []


def test_a_timeout_on_the_put_reports_and_changes_nothing_more(hevy):
    [row] = card(hevy, [(hevy.routines["r1"], raise_squat()),
                        (hevy.routines["r2"], [{"type": "set_working", "template_id": "BP", "weight_kg": 190 * LB}])])
    hevy.put_error = requests.Timeout("slow")
    done = approve(row)
    assert done["status"] == "failed"
    assert done["result"].startswith("Hevy didn't answer in time. Hevy didn't confirm saving Lift L1, so check it "
                                     "in the app. The backup is ")
    assert done["result"].endswith("Not tried: Lift L2.")
    assert hevy.puts == []


# ── The size limit ──

def test_an_oversize_card_is_split_one_per_routine_and_never_cut(hevy, monkeypatch):
    monkeypatch.setattr(approvals, "MAX_DETAIL_CHARS", 900)
    entries = [(hevy.routines["r1"], raise_squat()),
               (hevy.routines["r2"], [{"type": "set_working", "template_id": "BP", "weight_kg": 190 * LB}])]
    rows = card(hevy, entries, dedupe_key="k")
    assert [r["payload"]["routines"] for r in rows] == [["Lift L1"], ["Lift L2"]]
    assert all(len(r["detail"]) <= 900 for r in rows)
    assert all(r["summary"].startswith("Raise squat (") for r in rows)


def test_one_routine_too_long_alone_is_refused(hevy, monkeypatch):
    monkeypatch.setattr(approvals, "MAX_DETAIL_CHARS", 200)
    with pytest.raises(hevy_cards.CardTooLarge):
        card(hevy)
    assert approvals.list_pending() == []


def test_create_card_refuses_a_detail_past_the_limit(db):
    with pytest.raises(ValueError):
        approvals.create_card(approvals.HEVY_KIND, "x", "y" * (approvals.MAX_DETAIL_CHARS + 1), {})


# ── Expiry by kind ──

def test_the_kinds_expiries(hevy):
    [asked] = card(hevy)
    [coach] = hevy_cards.propose("coach_raise", "Raise", [(hevy.routines["r2"], [
        {"type": "set_working", "template_id": "BP", "weight_kg": 190 * LB}])], hevy_cards.COACH_TTL, now=T0)
    ret, _ = approvals.create_card(approvals.HEVY_KIND, "Back", "Back", {"card": "deload_return"}, ttl=None, now=T0)
    assert datetime.fromisoformat(asked["expires_at"]) == T0 + timedelta(hours=2)
    assert datetime.fromisoformat(coach["expires_at"]) == T0 + timedelta(days=7)
    assert ret["expires_at"] == approvals.NO_EXPIRY
    later = T0 + timedelta(days=8)
    statuses = {r["id"]: r["status"] for r in (approvals.get(x["id"], now=later) for x in (asked, coach, ret))}
    assert statuses == {asked["id"]: "expired", coach["id"]: "expired", ret["id"]: "pending"}


def test_an_expired_card_is_refused(hevy):
    [row] = card(hevy)
    with pytest.raises(approvals.ApprovalError) as refused:
        approvals.decide(row["id"], True, now=T0 + timedelta(hours=3))
    assert refused.value.code == 410
    assert hevy.puts == []


# ── Claiming: the Pi only ──

def test_the_mac_can_never_claim_a_hevy_card(hevy):
    [row] = card(hevy)
    approvals.decide(row["id"], True, now=T0)
    assert approvals.claim_approved(now=T0) == []
    assert approvals.claim_approved({"hevy_routine_edit"}, now=T0) == []
    assert approvals.claim_approved({"hevy_routine_edit", "coach_note"}, now=T0, limit=5) == []
    assert approvals.get(row["id"], now=T0)["status"] == "approved"


def test_the_agent_claim_route_never_hands_out_a_hevy_card(hevy, monkeypatch):
    monkeypatch.setenv("MILES_JWT_SECRET", "test secret")
    monkeypatch.setattr(server, "development", lambda: False)
    server.app.dependency_overrides.clear()
    client = TestClient(server.app)
    login = auth.create_token("Jordan")
    agent = client.post("/auth/agent", headers={"Authorization": f"Bearer {login}"}).json()["access_token"]
    [row] = hevy_cards.propose("edit", "Raise squat", [(hevy.routines["r1"], raise_squat())], hevy_cards.ASKED_TTL)
    approvals.decide(row["id"], True)
    for kinds in (None, "hevy_routine_edit", "imessage,hevy_routine_edit"):
        params = {"kinds": kinds} if kinds else {}
        answer = client.post("/agent/approvals/claim", params=params,
                             headers={"Authorization": f"Bearer {agent}"})
        assert answer.status_code == 200 and answer.json() == {"approvals": []}
    assert client.post("/agent/approvals", headers={"Authorization": f"Bearer {agent}"},
                       json={"kind": "hevy_routine_edit", "summary": "x"}).status_code == 422
    assert approvals.get(row["id"])["status"] == "approved"


def test_the_agent_cannot_propose_a_hevy_card(db):
    with pytest.raises(ValueError):
        approvals.propose("hevy_routine_edit", "x", None, None, {}, None)


def test_the_approve_route_applies_the_card_and_answers_the_result(hevy, monkeypatch):
    monkeypatch.setenv("MILES_JWT_SECRET", "test secret")
    server.app.dependency_overrides.clear()
    client = TestClient(server.app)
    login = {"Authorization": f"Bearer {auth.create_token('Jordan')}"}
    [row] = hevy_cards.propose("edit", "Raise squat", [(hevy.routines["r1"], raise_squat())], hevy_cards.ASKED_TTL)
    listed = client.get("/approvals", headers=login).json()["approvals"]
    assert [a["id"] for a in listed] == [row["id"]] and listed[0]["detail"] == row["detail"]
    answer = client.post(f"/approvals/{row['id']}/approve", headers=login)
    assert answer.status_code == 200
    assert answer.json()["result"] == "Updated Lift L1. Refresh routines in the Hevy app."
    again = client.post(f"/approvals/{row['id']}/approve", headers=login)
    assert again.status_code == 409 and len(hevy.puts) == 1


def test_an_approved_card_left_by_a_stopped_server_is_applied_once_by_the_timer(hevy):
    [row] = card(hevy)
    approvals.decide(row["id"], True, now=T0)
    assert [r["status"] for r in hevy_cards.run_waiting(now=T0)] == ["done"]
    assert hevy_cards.run_waiting(now=T0) == []
    assert len(hevy.puts) == 1


def test_a_note_card_is_ok_only(db):
    note, _ = approvals.create_card(approvals.NOTE_KIND, "Lift L1 has stalled", "Lift L1 has stalled", {})
    done = approvals.decide(note["id"], True)
    assert done["status"] == "done" and done["result"] == "ok"
    assert approvals.claim_approved() == []


# ── The table rebuild (056) ──

def _db_at_55(tmp_path, monkeypatch, name):
    path = str(tmp_path / name)
    monkeypatch.setattr(database, "DB_PATH", path)
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", [e for e in database.MIGRATIONS if e[0] <= 55])
        database.init_db()
    return path


ROWS = [(1, "imessage", "a", "t1", "c", '{"x": 1}', "k1", "done", "2026-11-01", "2026-11-01"),
        (2, "evallo_status", "b", None, None, "{}", "k2", "expired", "2026-11-02", "2026-11-02"),
        (5, "reschedule_offer", "c", None, None, "{}", None, "pending", "2026-11-03", "2026-11-03")]


def _fill(conn):
    conn.executemany("INSERT INTO approvals (id, kind, summary, text, chat_name, payload, dedupe_key, status, "
                     "created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", ROWS)
    conn.execute("INSERT INTO approvals (id, kind, summary, payload, status, created_at, expires_at) "
                 "VALUES (9, 'imessage', 'gone', '{}', 'done', 't', 't')")
    conn.execute("DELETE FROM approvals WHERE id = 9")       # the counter is now 9


def _check_after(path):
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == database.MIGRATIONS[-1][0]
        got = conn.execute("SELECT id, kind, summary, text, chat_name, payload, dedupe_key, status, created_at, "
                           "expires_at, detail FROM approvals ORDER BY id").fetchall()
        assert [r[:-1] for r in got] == ROWS and all(r[-1] is None for r in got)
        assert conn.execute("SELECT seq FROM sqlite_sequence WHERE name = 'approvals'").fetchone() == (9,)
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index' "
                                            "AND tbl_name = 'approvals'")}
        assert "idx_approvals_status" in names
        conn.execute("INSERT INTO approvals (kind, summary, payload, status, created_at, expires_at) "
                     "VALUES ('hevy_routine_edit', 'x', '{}', 'pending', 't', 't')")
        assert conn.execute("SELECT MAX(id) FROM approvals").fetchone() == (10,), "no id is handed out twice"
        try:
            conn.execute("INSERT INTO approvals (kind, summary, payload, dedupe_key, status, created_at, expires_at) "
                         "VALUES ('imessage', 'x', '{}', 'k1', 'pending', 't', 't')")
            raise AssertionError("dedupe_key must stay unique")
        except sqlite3.IntegrityError:
            pass
        assert {"lift_overrides", "hevy_saved_sets", "hevy_coach_sessions", "hevy_coach_events"} <= {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_056_keeps_every_approval_row_and_id(tmp_path, monkeypatch):
    path = _db_at_55(tmp_path, monkeypatch, "plain.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        _fill(conn)
    database.init_db()
    database.init_db()
    _check_after(path)


def test_056_rebuilds_an_approvals_table_with_a_check_on_kind_keeping_every_row(tmp_path, monkeypatch):
    path = _db_at_55(tmp_path, monkeypatch, "checked.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'approvals'").fetchone()[0]
        checked = sql.replace("kind TEXT NOT NULL,",
                              "kind TEXT NOT NULL CHECK (kind IN ('imessage', 'evallo_reschedule', "
                              "'evallo_status', 'reschedule_offer')),")
        assert checked != sql
        conn.execute("DROP TABLE approvals")
        conn.execute(checked)
        conn.execute("CREATE INDEX idx_approvals_status ON approvals (status)")
        _fill(conn)
    database.init_db()
    _check_after(path)
    with closing(sqlite3.connect(path)) as conn:
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'approvals'").fetchone()[0]
        assert "CHECK" not in sql


def test_056_rebuilds_an_approvals_table_with_a_table_level_check_on_kind(tmp_path, monkeypatch):
    # Review, Nov 30 2026: a CHECK written after the columns is found too.
    path = _db_at_55(tmp_path, monkeypatch, "table_check.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'approvals'").fetchone()[0]
        body_end = sql.rindex(")")
        checked = (sql[:body_end] + ", CONSTRAINT kinds CHECK (kind IN ('imessage', 'evallo_reschedule', "
                   "'evallo_status', 'reschedule_offer'))" + sql[body_end:])
        conn.execute("DROP TABLE approvals")
        conn.execute(checked)
        conn.execute("CREATE INDEX idx_approvals_status ON approvals (status)")
        _fill(conn)
    database.init_db()
    _check_after(path)
    with closing(sqlite3.connect(path)) as conn:
        assert "CHECK" not in conn.execute("SELECT sql FROM sqlite_master WHERE name = 'approvals'").fetchone()[0]


def test_a_table_check_on_kind_and_another_column_is_refused_not_loosened():
    with pytest.raises(sqlite3.OperationalError):
        database._without_kind_check("CREATE TABLE approvals (id INTEGER, kind TEXT, status TEXT, "
                                     "CHECK (kind IN ('a') OR status = 'x'))")
    assert database._without_kind_check(
        "CREATE TABLE approvals (id INTEGER, kind TEXT, text TEXT, CHECK (kind IN ('text', 'b')))") == \
        "CREATE TABLE approvals (id INTEGER, kind TEXT, text TEXT)"


def test_the_kind_check_is_found_only_on_the_kind_column():
    assert database._without_kind_check(
        "CREATE TABLE approvals (id INTEGER, kind TEXT NOT NULL CHECK (kind IN ('a', 'b')), "
        "status TEXT CHECK (status IN ('x')))") == \
        "CREATE TABLE approvals (id INTEGER, kind TEXT NOT NULL , status TEXT CHECK (status IN ('x')))"
    assert database._without_kind_check("CREATE TABLE approvals (id INTEGER, kind TEXT NOT NULL)") is None
