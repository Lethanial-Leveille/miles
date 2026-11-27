import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import nightly_backup as backup

NOW = datetime(2026, 11, 27, 8, tzinfo=timezone.utc)


@pytest.fixture
def layout(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    root = data / "backups" / "nightly"
    with closing(sqlite3.connect(data / "miles.db")) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        for table in (*backup.CORE_TABLES, "push_devices"):
            conn.execute(f'CREATE TABLE "{table}" (value TEXT)')
        conn.execute("INSERT INTO memories VALUES ('example')")
        conn.execute("INSERT INTO push_devices VALUES ('synthetic-routing-id')")
        conn.commit()
    roles = data / "calendar_roles.json"
    roles.write_text('{"fake-calendar": "blocking"}')
    roles.chmod(0o600)
    (data / "deployed_commit").write_text("a" * 40)
    return data, root


def make(layout, now=NOW):
    ok, detail = backup.create_set(*layout, now=now)
    assert ok, detail
    return layout[1] / now.strftime("%Y%m%d-%H%M%S")


def test_live_wal_snapshot_has_consistent_counts_during_concurrent_write(layout, monkeypatch):
    data, _ = layout
    copy = backup._copy_db
    wrote = False

    def copy_during_write(source, destination):
        nonlocal wrote
        if not wrote:
            with closing(sqlite3.connect(data / "miles.db")) as writer:
                writer.execute("INSERT INTO memories VALUES ('committed after snapshot starts')")
                writer.commit()
            wrote = True
        return copy(source, destination)

    monkeypatch.setattr(backup, "_copy_db", copy_during_write)
    path = make(layout)
    manifest = backup.verify_set(path)
    assert wrote
    assert manifest["restore_test"]["live_counts_at_backup"]["memories"] == 1
    assert manifest["restore_test"]["tables"]["memories"] == 1
    assert {f.name for f in path.iterdir()} == {*backup.PAYLOAD, backup.MANIFEST}
    assert path.stat().st_mode & 0o777 == 0o700
    assert all(f.stat().st_mode & 0o777 == 0o600 for f in path.iterdir())
    with closing(sqlite3.connect(data / "miles.db")) as live:
        assert live.execute("SELECT count(*) FROM memories").fetchone() == (2,)
    with closing(backup._db_read(path / "miles.db", snapshot=True)) as snapshot:
        assert snapshot.execute("SELECT count(*) FROM push_devices").fetchone() == (1,)


def test_copies_committed_wal_pages_without_copying_sidecars(layout):
    data, _ = layout
    with closing(sqlite3.connect(data / "miles.db")) as writer:
        writer.execute("INSERT INTO memories VALUES ('still in wal')")
        writer.commit()
        assert (data / "miles.db-wal").stat().st_size > 0
        path = make(layout)
    assert backup.verify_set(path)["restore_test"]["tables"]["memories"] == 2
    assert not (path / "miles.db-wal").exists()


def test_verify_cli_refuses_network_and_never_loads_app(layout):
    path = make(layout)
    guard = """
import runpy, sys
def guard(event, args):
    if event.startswith('socket.') or event == 'subprocess.Popen':
        raise AssertionError('restore attempted external communication')
sys.addaudithook(guard)
script, *args = sys.argv[1:]
sys.argv[:] = [script, *args]
try:
    runpy.run_path(script, run_name='__main__')
finally:
    assert 'push' not in sys.modules and 'config' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-I", "-c", guard,
                             str(REPO / "scripts/nightly_backup.py"), "--verify", str(path)],
                            check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["restore_test"]["ok"]
    assert not list(path.parent.glob(".restore-*"))


def test_interruption_before_publish_preserves_prior_backups(layout, monkeypatch):
    prior = make(layout, NOW - timedelta(days=20))

    def interrupted(stage, destination):
        assert not destination.exists()
        assert (stage / backup.MANIFEST).is_file()
        raise KeyboardInterrupt

    monkeypatch.setattr(backup, "publish", interrupted)
    with pytest.raises(KeyboardInterrupt):
        make(layout)
    assert backup.verify_set(prior)
    assert not list(prior.parent.glob(".tmp-*"))


def test_interruption_while_syncing_publication_rolls_back(layout, monkeypatch):
    root = layout[1]
    sync = backup._sync_dir

    def interrupted(directory):
        if directory == root:
            raise KeyboardInterrupt
        sync(directory)

    monkeypatch.setattr(backup, "_sync_dir", interrupted)
    with pytest.raises(KeyboardInterrupt):
        make(layout)
    assert backup.verified_sets(root) == []
    assert not list(root.glob(".tmp-*"))


def test_corruption_before_restore_never_publishes(layout, monkeypatch):
    prior = make(layout, NOW - timedelta(days=20))
    restore = backup.scratch_restore

    def corrupt(snapshot, work):
        snapshot.write_bytes(b"synthetic corruption")
        return restore(snapshot, work)

    monkeypatch.setattr(backup, "scratch_restore", corrupt)
    with pytest.raises(sqlite3.DatabaseError):
        make(layout)
    assert [p for _, p in backup.verified_sets(prior.parent)] == [prior]
    assert not list(prior.parent.glob(".tmp-*"))


def test_corruption_after_publication_and_manifest_schema_mismatch_are_rejected(layout):
    path = make(layout)
    manifest_path = path / backup.MANIFEST
    manifest = backup.verify_set(path)
    manifest["schema_version"] += 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(backup.BackupError, match="schema mismatch"):
        backup.verify_set(path)
    with (path / "miles.db").open("ab") as stream:
        stream.write(b"!")
    with pytest.raises(backup.BackupError, match="manifest file mismatch"):
        backup.verify_set(path)


def test_scratch_row_count_mismatch_discards_scratch_and_stage(layout, monkeypatch):
    copy = backup._copy_db

    def tamper(source, destination):
        copy(source, destination)
        if destination.parent.name.startswith(".restore-"):
            with closing(sqlite3.connect(destination)) as conn:
                conn.execute("DELETE FROM memories")
                conn.commit()

    monkeypatch.setattr(backup, "_copy_db", tamper)
    with pytest.raises(backup.BackupError, match="scratch restore mismatch"):
        make(layout)
    assert [p.name for p in layout[1].iterdir()] == [".lock"]


def test_pi_retention_cutoff_floor_and_incomplete_set(layout):
    data, root = layout
    old = [make(layout, NOW - timedelta(days=age)) for age in (22, 21, 20)]
    (data / "calendar_roles.json").unlink()
    success, detail = backup.create_set(data, root, now=NOW - timedelta(days=19))
    assert success is False and "missing calendar roles" in detail
    salvage = root / detail.split()[0]
    assert salvage.exists() and len(backup.verified_sets(root)) == 3
    roles = data / "calendar_roles.json"
    roles.write_text("{}")
    roles.chmod(0o600)
    manual = root / "miles-before-example.db"
    manual.touch()
    cutoff = make(layout, NOW - timedelta(days=14))
    newest = make(layout)
    assert [p for _, p in backup.verified_sets(root)] == [newest, cutoff, old[-1]]
    assert manual.exists() and salvage.exists()


def test_repeat_lock_and_leftover_staging(layout):
    _, root = layout
    with backup.locked(root):
        assert backup.create_set(*layout, now=NOW)[0] is None
    stale = root / ".tmp-20260101-000000"
    stale.mkdir(mode=0o700)
    path = make(layout)
    before = (path / backup.MANIFEST).read_bytes()
    assert make(layout) == path
    assert before == (path / backup.MANIFEST).read_bytes()
    assert not stale.exists()


def test_low_disk_and_invalid_roles_do_not_publish(layout, monkeypatch):
    data, root = layout
    with monkeypatch.context() as m:
        m.setattr(backup, "MIN_FREE", 10 ** 18)
        with pytest.raises(backup.BackupError, match="low disk"):
            make(layout)
    (data / "calendar_roles.json").write_text("[]")
    with pytest.raises(backup.BackupError, match="invalid calendar roles"):
        make(layout)
    assert backup.verified_sets(root) == []


def test_pi_schedule_and_report_only_entry_point():
    timer = (REPO / "systemd/miles-backup.timer").read_text().splitlines()
    service = (REPO / "systemd/miles-backup.service").read_text().splitlines()
    assert {"OnCalendar=*-*-* 03:30:00", "RandomizedDelaySec=5min", "Persistent=true"} <= set(timer)
    assert {"Type=oneshot", "UMask=0077", "Nice=10", "IOSchedulingClass=idle",
            "TimeoutStartSec=15min"} <= set(service)
    assert any(line.endswith("/scripts/nightly_backup.py --run") for line in service)
