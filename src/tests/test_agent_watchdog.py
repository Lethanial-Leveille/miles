"""The Mac watchdog and the once-a-day login-expired push."""

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

import agent_watchdog as W
import auth
import evallo_session
import push
import server

ET = W.TZ
DAY = "2026-11-24"


def t(h, m=0, day=24):
    return datetime(2026, 11, day, h, m, tzinfo=ET)


@pytest.fixture
def pushes(monkeypatch):
    sent = []
    monkeypatch.setattr(push, "notify", lambda title, body, **k: sent.append((title, body, k)) or 1)
    return sent


# ── when an alert goes out ──

def test_nothing_before_the_deadlines(db, pushes):
    assert W.check(now=t(19, 10)) == [] and pushes == []


def test_no_heartbeat_since_7pm_alerts_at_7_15_once(db, pushes):
    W.heartbeat("poll", now=t(18, 50))
    (body,) = W.check(now=t(19, 15))
    assert "has not checked in since 7 PM" in body
    title, _, k = pushes[0]
    assert k["category"] == W.CATEGORY and "watchdog_id" in k["data"]
    assert W.check(now=t(19, 20)) == [] and W.check(now=t(19, 45)) == []
    assert len(pushes) == 1


def test_heartbeat_but_no_draft_report_alerts_at_7_30(db, pushes):
    W.heartbeat("poll", now=t(19, 5))
    assert W.check(now=t(19, 15)) == []
    (body,) = W.check(now=t(19, 30))
    assert "did not report in within 30 minutes" in body


def test_a_successful_report_means_no_alert(db, pushes):
    W.heartbeat("draft", now=t(19, 0))
    W.job_report("draft", DAY, True, "2 proposed", now=t(19, 1))
    assert W.check(now=t(20, 0)) == []


def test_a_failed_report_alerts_with_its_reason(db, pushes):
    W.heartbeat("draft", now=t(19, 0))
    W.job_report("draft", DAY, False, "Google login expired", now=t(19, 1))
    (body,) = W.check(now=t(19, 30))
    assert "Google login expired" in body


def test_summaries_alert_at_9_30(db, pushes):
    W.heartbeat("poll", now=t(21, 20))
    W.job_report("draft", DAY, True, now=t(19, 1))
    assert W.check(now=t(21, 29)) == []
    (body,) = W.check(now=t(21, 30))
    assert "9 PM Zoom summary" in body


def test_a_pi_down_overnight_still_alerts_for_yesterday_before_7am(db, pushes):
    bodies = W.check(now=t(2, 0, day=25))
    assert any("Tue Nov 24" in b for b in bodies)


# ── what the buttons do ──

def _alert(db, pushes):
    # Only the drafts missed; the summary grab ran fine.
    W.job_report("summaries", DAY, True, now=t(21, 5))
    W.check(now=t(19, 15))
    (a,) = W.open_alerts()
    return a["id"]


def test_retry_is_handed_to_the_mac_once(db, pushes):
    aid = _alert(db, pushes)
    W.decide(aid, "retry", now=t(19, 20))
    assert W.heartbeat("poll", now=t(23, 0)) == [{"job": "draft", "day": DAY}]
    assert W.heartbeat("poll", now=t(23, 1)) == []


def test_success_after_retry_closes_the_alert(db, pushes):
    aid = _alert(db, pushes)
    W.decide(aid, "retry", now=t(19, 20))
    W.heartbeat("poll", now=t(23, 0))
    W.job_report("draft", DAY, True, now=t(23, 1))
    assert W.open_alerts() == []
    assert W.decide(aid, "retry")["status"] == "already_done"


def test_remind_pushes_again_at_7am_with_the_buttons(db, pushes):
    aid = _alert(db, pushes)
    r = W.decide(aid, "remind", now=t(19, 20))
    assert "7 AM" in r["message"]
    assert W.check(now=t(6, 59, day=25)) == []
    (body,) = W.check(now=t(7, 0, day=25))
    assert pushes[-1][2]["category"] == W.CATEGORY
    assert W.check(now=t(7, 5, day=25)) == []


def test_pushes_carry_what_nova_needs_to_open_them(db, pushes):
    aid = _alert(db, pushes)
    data = pushes[0][2]["data"]
    assert (data["kind"], data["level"], data["watchdog_id"]) == ("watchdog", "error", aid)
    assert data["detail"] == pushes[0][1]
    W.login_expired("zoom", "the 9 PM summary grab", now=t(21, 0))
    title, body, k = pushes[-1]
    assert k["kind"] == "login" and k["data"]["level"] == "error" and k["data"]["detail"] == body


def test_skip_ends_it(db, pushes):
    aid = _alert(db, pushes)
    W.decide(aid, "skip", now=t(19, 20))
    assert W.open_alerts() == [] and W.heartbeat("poll", now=t(23, 0)) == []
    assert W.check(now=t(7, 0, day=25)) == []


def test_unknown_decision_and_alert(db):
    with pytest.raises(W.AlertError):
        W.decide(1, "approve")
    with pytest.raises(W.AlertError) as e:
        W.decide(999, "skip")
    assert e.value.code == 404


# ── login expired ──

def test_login_expired_pushes_once_per_service_per_day(db, pushes):
    assert W.login_expired("zoom", "the 9 PM summary grab", now=t(21, 0))
    assert not W.login_expired("zoom", "the 8 AM login check", now=t(22, 0))
    assert W.login_expired("google", "the 7 PM drafts", now=t(22, 0))
    assert W.login_expired("zoom", "the 8 AM login check", now=t(8, 0, day=25))
    title, body, _ = pushes[0]
    assert title == "UF Zoom login expired"
    assert body.startswith("UF Zoom login expired (password change?). On the Mac run: ")
    assert "scripts/zoom_login.py" in body and "Failed job: the 9 PM summary grab." in body
    assert len(pushes) == 3


def test_evallo_login_expired_says_how_to_fix_it(db, pushes):
    assert evallo_session.login_expired("the nightly Evallo canary")
    assert not evallo_session.login_expired("marking Taylor's session Completed")
    (title, body, _), = pushes
    assert title == "Evallo login expired"
    assert "scripts/evallo_login.py" in body
    assert "scp" not in body and "evallo_state.json" not in body
    assert "Failed job: the nightly Evallo canary." in body


def test_evallo_runner_routes_login_expired_through_the_daily_alert(db, pushes, monkeypatch, tmp_path):
    import evallo_runner
    monkeypatch.setattr(evallo_runner, "LOCK", tmp_path / "synthetic-evallo.lock")
    monkeypatch.setattr(evallo_runner, "_run",
                        lambda *a, **k: evallo_runner.Result("login_expired", "Evallo login expired, log in again"))
    r = evallo_runner.set_session_status("Taylor", datetime(2026, 11, 24, 16, 15), "Completed")
    assert r.outcome == "login_expired"
    (title, body, _), = pushes
    assert title == "Evallo login expired" and "Taylor's session Completed" in body


def test_evallo_8am_check_is_silent_when_the_login_works(db, pushes, monkeypatch):
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location(
        "evallo_canary", pathlib.Path(__file__).resolve().parents[2] / "scripts" / "evallo_canary.py")
    canary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(canary)
    monkeypatch.setattr(canary.evallo_session, "load_state", lambda: {})
    monkeypatch.setattr(canary.evallo_runner, "next_session", lambda: None)
    assert canary.login_only() == 0 and pushes == []
    monkeypatch.setattr(canary.evallo_runner, "next_session",
                        lambda: canary.evallo_runner.Result("login_expired", "x"))
    assert canary.login_only() == 1
    assert pushes[0][0] == "Evallo login expired" and "8 AM login check" in pushes[0][1]


def test_evallo_8am_check_with_no_saved_login(db, pushes, monkeypatch):
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location(
        "evallo_canary2", pathlib.Path(__file__).resolve().parents[2] / "scripts" / "evallo_canary.py")
    canary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(canary)

    def gone():
        raise evallo_session.LoginExpired("none")
    monkeypatch.setattr(canary.evallo_session, "load_state", gone)
    assert canary.login_only() == 1 and pushes[0][0] == "Evallo login expired"


# ── HTTP ──

@pytest.fixture
def client(db, monkeypatch, pushes):
    monkeypatch.setenv("MILES_JWT_SECRET", "test secret")
    return TestClient(server.app)


def _h(token):
    return {"Authorization": f"Bearer {token}"}


def test_agent_routes_take_the_agent_token(client):
    agent = auth.create_token("lethanial", scope=auth.AGENT_SCOPE)
    r = client.post("/agent/heartbeat", json={"source": "poll"}, headers=_h(agent))
    assert r.status_code == 200 and r.json() == {"retry": []}
    r = client.post("/agent/jobs/report", json={"job": "draft", "day": DAY, "ok": True},
                    headers=_h(agent))
    assert r.status_code == 200
    r = client.post("/agent/login-expired", json={"service": "zoom", "job": "x"}, headers=_h(agent))
    assert r.json() == {"pushed": True}
    r = client.post("/agent/login-expired", json={"service": "gmail", "job": "x"}, headers=_h(agent))
    assert r.status_code == 422


def test_the_agent_token_cannot_decide_alerts(client):
    agent = auth.create_token("lethanial", scope=auth.AGENT_SCOPE)
    assert client.post("/watchdog/1/retry", headers=_h(agent)).status_code == 401
    assert client.get("/watchdog", headers=_h(agent)).status_code == 401


def test_he_can_decide_with_his_login(client):
    W.check(now=datetime.now(ET).replace(hour=23, minute=0))
    full = auth.create_token("lethanial")
    alerts = client.get("/watchdog", headers=_h(full)).json()["alerts"]
    if alerts:
        r = client.post(f"/watchdog/{alerts[0]['id']}/skip", headers=_h(full))
        assert r.status_code == 200 and r.json()["status"] == "skip"
    assert client.post("/watchdog/1/approve", headers=_h(full)).status_code == 422


# ── the hourly Evallo sessions push ──

def test_a_failed_evallo_sessions_report_alerts_like_a_failed_draft(db, pushes):
    W.job_report("evallo_sessions", DAY, False, "Evallo answered with an unexpected shape",
                 now=t(10, 5))
    (title, body, k), = pushes
    assert title == "Mac missed a job" and k["category"] == W.CATEGORY
    assert "The hourly Evallo sessions push failed on Tue Nov 24" in body
    assert "unexpected shape" in body
    (alert,) = W.open_alerts()
    assert alert["job"] == "evallo_sessions" and k["data"]["watchdog_id"] == alert["id"]


def test_a_second_failure_the_same_day_does_not_push_twice(db, pushes):
    W.job_report("evallo_sessions", DAY, False, "one", now=t(10, 5))
    W.job_report("evallo_sessions", DAY, False, "two", now=t(11, 5))
    assert len(pushes) == 1 and len(W.open_alerts()) == 1
    W.job_report("evallo_sessions", "2026-11-25", False, "next day", now=t(10, 5, day=25))
    assert len(pushes) == 2


def test_an_ok_report_closes_the_alert(db, pushes):
    W.job_report("evallo_sessions", DAY, False, "down", now=t(10, 5))
    W.job_report("evallo_sessions", DAY, True, "stored 3", now=t(12, 5))
    assert W.open_alerts() == []


def test_no_missed_job_alert_is_ever_raised_for_it(db, pushes):
    assert "evallo_sessions" not in W.JOBS
    W.heartbeat("poll", now=t(21, 20))
    W.job_report("draft", DAY, True, now=t(19, 1))
    W.job_report("summaries", DAY, True, now=t(21, 1))
    assert W.check(now=t(23, 0)) == [] and W.check(now=t(2, 0, day=25)) == []
    assert pushes == [] and W.open_alerts() == []


def test_other_job_names_are_still_rejected(db):
    with pytest.raises(ValueError):
        W.job_report("lunch", DAY, True)


def test_the_route_accepts_evallo_sessions_and_rejects_other_names(db, pushes, monkeypatch):
    monkeypatch.setenv("MILES_JWT_SECRET", "test secret")
    server.app.dependency_overrides.clear()
    client = TestClient(server.app)
    login = auth.create_token("Lethanial")
    agent = client.post("/auth/agent", headers=_h(login)).json()["access_token"]
    ok = client.post("/agent/jobs/report", headers=_h(agent),
                     json={"job": "evallo_sessions", "day": DAY, "ok": False, "detail": "down"})
    assert ok.status_code == 200 and len(pushes) == 1
    bad = client.post("/agent/jobs/report", headers=_h(agent),
                      json={"job": "lunch", "day": DAY, "ok": True})
    assert bad.status_code == 422


def test_no_recovery_command_tells_him_to_copy_a_login_anywhere():
    for service, (_, command) in W.SERVICES.items():
        for word in ("scp", "rsync", "sftp", "evallo_state.json", "token", "cookie"):
            assert word not in command.lower(), (service, word)


def test_backup_failure_is_sanitized_deduplicated_and_resolved(db, pushes):
    W.job_report("backup", DAY, False, "/private/example/test-only", now=t(4))
    W.job_report("backup", DAY, False, "low disk space", now=t(5))
    assert len(pushes) == 1
    assert "backup operation failed" in pushes[0][1]
    assert "/private/" not in pushes[0][1]
    assert pushes[0][2]["category"] is None
    W.job_report("backup", DAY, True, "20261124-030000 verified", now=t(6))
    assert W.open_alerts() == []


def test_backup_staleness_and_recovery(db, pushes, monkeypatch):
    from pathlib import Path
    from datetime import timezone

    sets = []
    monkeypatch.setattr(W.nightly_backup, "newest_verified", lambda _, **kw: sets[0] if sets else None)
    start = t(4)
    W.nightly_backup.enable_monitoring(Path(db.DB_PATH).parent, now=start)
    W.job_report("backup", DAY, True, "verified", now=start)
    W.job_report("backup_pull", DAY, True, "verified", now=start)
    W.job_report("backup_pull", DAY, False, "transfer failed", now=start + timedelta(hours=8))
    W.check(now=start + timedelta(hours=36))
    later = start + timedelta(hours=72)
    W.check(now=later)
    W.check(now=later + timedelta(minutes=5))
    assert sum("36 hours" in body for _, body, _ in pushes) == 1
    assert sum("Mac pull is stale (72 hours)" in body for _, body, _ in pushes) == 1
    sets.append((later.astimezone(timezone.utc), None))
    W.job_report("backup_pull", later.date().isoformat(), True, "verified", now=later)
    W.check(now=later + timedelta(minutes=10))
    assert not {"backup_stale", "backup_pull_stale"} & {a["job"] for a in W.open_alerts()}


def test_only_mac_backup_job_is_accepted_with_agent_authorization(client, pushes):
    agent = auth.create_token("test-agent", scope=auth.AGENT_SCOPE)
    payload = {"job": "backup_pull", "day": DAY, "ok": False, "detail": "transfer failed"}
    assert client.post("/agent/jobs/report", json=payload).status_code in (401, 403)
    assert client.post("/agent/jobs/report", headers=_h(agent), json=payload).status_code == 200
    assert client.post("/agent/jobs/report", headers=_h(agent),
                       json={**payload, "job": "backup"}).status_code == 422
    assert len(pushes) == 1


def test_enabled_backup_detects_missing_first_reports_and_recovers(db, pushes, monkeypatch):
    from pathlib import Path

    data = Path(db.DB_PATH).parent
    started = t(4)
    W.nightly_backup.enable_monitoring(data, now=started)
    W.check(now=started + timedelta(hours=35))
    assert not any("backup" in a["job"] for a in W.open_alerts())
    W.check(now=started + timedelta(hours=36))
    later = started + timedelta(hours=72)
    W.check(now=later)
    W.check(now=later + timedelta(minutes=5))
    assert sum("verified Pi backup is stale (36 hours)" in body for _, body, _ in pushes) == 1
    assert sum("Mac pull is stale (72 hours)" in body for _, body, _ in pushes) == 1
    monkeypatch.setattr(W.nightly_backup, "newest_verified", lambda _, **kw: (later, None))
    W.job_report("backup_pull", later.date().isoformat(), True, "verified", now=later)
    W.check(now=later + timedelta(minutes=10))
    assert not any("backup" in a["job"] for a in W.open_alerts())


def test_backup_clears_prior_days_without_redelivering_daily_push(db, pushes):
    W.job_report("backup_pull", DAY, False, "transfer failed", now=t(4))
    W.job_report("backup_pull", DAY, False, "transfer failed", now=t(5))
    W.job_report("backup_pull", "2026-11-25", True, "verified", now=t(4, day=25))
    assert not W.open_alerts()
    W.job_report("backup_pull", DAY, False, "transfer failed", now=t(5))
    assert len(pushes) == 1


@pytest.mark.parametrize("damage", ["missing marker", "damaged marker", "missing tree", "both markers"])
def test_installed_monitor_reports_missing_or_damaged_rollout_state(db, pushes, monkeypatch, damage):
    import shutil
    from pathlib import Path

    data = Path(db.DB_PATH).parent
    started = t(4)
    W.nightly_backup.enable_monitoring(data, now=started)
    root = W.nightly_backup.pi_root(data)
    marker = root / W.nightly_backup.MONITORING
    if damage == "missing tree":
        shutil.rmtree(root)
    elif damage == "damaged marker":
        marker.write_text("synthetic damage")
    else:
        marker.unlink()
        if damage == "both markers":
            (data / W.nightly_backup.ROLLOUT).unlink()
    monkeypatch.setenv("MILES_BACKUP_MONITORING", "1")
    now = started + timedelta(days=10)
    W.check(now=now)
    W.check(now=now + timedelta(minutes=5))
    assert sum("monitoring configuration is missing or invalid" in body for _, body, _ in pushes) == 1


def test_live_database_writes_continue_during_freshness_scan_and_win_over_stale_result(db, pushes, monkeypatch):
    import sqlite3
    from contextlib import closing
    from pathlib import Path

    started = t(4)
    W.nightly_backup.enable_monitoring(Path(db.DB_PATH).parent, now=started)
    now = started + timedelta(days=5)
    day = now.date().isoformat()

    def slow_scan(*args, **kwargs):
        with closing(sqlite3.connect(db.DB_PATH, timeout=0)) as independent:
            independent.execute("INSERT INTO agent_heartbeats (source, at) VALUES (?, ?)",
                                ("synthetic", now.isoformat()))
            independent.commit()
        W.job_report("backup", day, True, "verified", now=now)
        W.job_report("backup_pull", day, True, "verified", now=now)
        return None

    monkeypatch.setattr(W.nightly_backup, "newest_verified", slow_scan)
    W.check(now=now)
    with closing(sqlite3.connect(db.DB_PATH)) as independent:
        assert independent.execute("SELECT count(*) FROM agent_heartbeats").fetchone() == (1,)
    assert not any(a["job"] in W.STALE_BACKUPS for a in W.open_alerts())


def test_future_dated_pull_does_not_mask_staleness(db, pushes, monkeypatch):
    """A backup_pull receipt timestamped in the future must not hide a stale alert."""
    from pathlib import Path

    data = Path(db.DB_PATH).parent
    started = t(4)
    W.nightly_backup.enable_monitoring(data, now=started)

    # Advance the clock 80 hours past activation (well past the 72-hour limit).
    later = started + timedelta(hours=80)

    # Insert a backup_pull success with reported_at 48 hours AFTER the check time (future).
    future_report = later + timedelta(hours=48)
    W.job_report("backup_pull", future_report.date().isoformat(), True, "verified",
                 now=future_report)

    # At check time 80 hours after activation, the future-dated receipt must NOT mask staleness.
    W.check(now=later)

    open_jobs = {a["job"] for a in W.open_alerts()}
    assert "backup_pull_stale" in open_jobs, (
        "A future-dated pull receipt must not mask the staleness alert"
    )


def test_disk_low_alert(db, pushes, monkeypatch):
    from pathlib import Path

    data = Path(db.DB_PATH).parent
    started = t(4)
    W.nightly_backup.enable_monitoring(data, now=started)
    monkeypatch.setattr(W.nightly_backup, "PRUNING_ENABLED", False)

    # Mock disk_free to return below threshold.
    low = W.nightly_backup.DISK_LOW_BYTES - 1
    monkeypatch.setattr(W.nightly_backup, "disk_free", lambda root: low)

    W.check(now=started + timedelta(hours=1))

    open_jobs = {a["job"] for a in W.open_alerts()}
    assert W._DISK_JOB in open_jobs, "disk-low alert should be created when free < DISK_LOW_BYTES"
    disk_push = [body for _, body, _ in pushes if "GiB free" in body]
    assert disk_push, "disk-low push should include GiB free in body"
    assert pushes[-1][2]["category"] is None, "disk-low alert uses safe=True (backup alert)"

    # Mock disk_free to return above threshold; check clears the alert.
    high = W.nightly_backup.DISK_LOW_BYTES + 1
    monkeypatch.setattr(W.nightly_backup, "disk_free", lambda root: high)

    W.check(now=started + timedelta(hours=2))

    open_jobs = {a["job"] for a in W.open_alerts()}
    assert W._DISK_JOB not in open_jobs, "disk-low alert should be resolved when free >= DISK_LOW_BYTES"
