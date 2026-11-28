import json
import os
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


def make(layout, now=NOW, *, retention_ok=True, elapsed=None, boot="synthetic-boot"):
    elapsed = now if elapsed is None else elapsed
    ok, detail = backup.create_set(*layout, now=now,
                                   clock_sample=lambda: (boot, int(elapsed.timestamp() * 10**9)))
    assert ok is retention_ok, detail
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
    assert not list(path.parent.glob(".scratch-*"))


def test_interruption_before_publish_preserves_prior_backups(layout, monkeypatch):
    prior = make(layout, NOW - timedelta(days=20))

    def interrupted(stage, destination, **kwargs):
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
        if snapshot.parent.name.startswith(".tmp-"):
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
        if destination.parent.name.startswith(".scratch-"):
            with closing(sqlite3.connect(destination)) as conn:
                conn.execute("DELETE FROM memories")
                conn.commit()

    monkeypatch.setattr(backup, "_copy_db", tamper)
    with pytest.raises(backup.BackupError, match="scratch restore mismatch"):
        make(layout)
    assert {p.name for p in layout[1].iterdir()} == {".lock", ".work-lock"}


def test_pi_retention_cutoff_floor_and_incomplete_set(layout, monkeypatch):
    monkeypatch.setattr(backup, "PRUNING_ENABLED", True)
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


def test_unusable_manifests_do_not_authorize_pruning_or_newest(layout):
    old = make(layout, NOW - timedelta(days=20))
    for age in (2, 1):
        invalid = make(layout, NOW - timedelta(days=age))
        file = invalid / backup.MANIFEST
        manifest = json.loads(file.read_bytes())
        manifest["schema_version"] += 1
        file.write_text(json.dumps(manifest))
    assert backup.newest_verified(old.parent, now=NOW)[1] == old
    new = make(layout)
    assert {p for _, p in backup.verified_sets(old.parent, now=NOW)} == {old, new}


@pytest.mark.parametrize("hours", [24 * 365, -24 * 365])
def test_changed_manifest_time_is_rejected_before_inventory(layout, hours):
    path = make(layout)
    manifest_path = path / backup.MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    manifest["created_at"] = (NOW + timedelta(hours=hours)).isoformat()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(backup.BackupError):
        backup.verify_set(path, now=NOW)
    assert not backup.verified_sets(path.parent, now=NOW)


def test_forward_clock_jump_does_not_prune_on_current_or_following_run(layout, monkeypatch):
    monkeypatch.setattr(backup, "PRUNING_ENABLED", True)
    old = [make(layout, NOW - timedelta(days=days)) for days in (3, 2, 1)]
    make(layout, NOW + timedelta(days=30), elapsed=NOW, retention_ok=False)
    make(layout, NOW + timedelta(days=31), elapsed=NOW + timedelta(days=1), retention_ok=False)
    assert all(p.exists() for p in old)


def test_restore_checkpoint_recovers_both_files_after_first_replacement(layout, monkeypatch):
    data, _ = layout
    selected = make(layout)
    roles = data / "calendar_roles.json"
    roles.write_text('{"rollback-only":"club"}')
    checkpoint = data / "restore-checkpoint"
    with closing(sqlite3.connect(data / "miles.db")) as old:
        old.execute("INSERT INTO memories VALUES ('committed before restore')")
        old.commit()
        assert (data / "miles.db-wal").stat().st_size > 0
        backup.prepare_restore(data, selected, checkpoint, now=NOW)
    (data / "miles.db-wal").write_bytes(b"stale sidecar")
    (data / "miles.db-shm").write_bytes(b"stale shared memory")
    replace = backup._replace_restore_file

    def interrupt(source, path):
        replace(source, path)
        if path.name == "miles.db":
            raise KeyboardInterrupt

    monkeypatch.setattr(backup, "_replace_restore_file", interrupt)
    with pytest.raises(KeyboardInterrupt):
        backup.restore_pair(data, checkpoint, "selected")
    assert roles.read_text() == '{"rollback-only":"club"}'
    assert not list(data.glob("miles.db-*"))
    monkeypatch.setattr(backup, "_replace_restore_file", replace)
    backup.restore_pair(data, checkpoint, "rollback")
    with closing(sqlite3.connect(data / "miles.db")) as conn:
        assert conn.execute("SELECT count(*) FROM memories").fetchone() == (2,)
    assert roles.read_text() == '{"rollback-only":"club"}'
    backup.restore_pair(data, checkpoint, "selected")
    with closing(sqlite3.connect(data / "miles.db")) as conn:
        assert conn.execute("SELECT count(*) FROM memories").fetchone() == (1,)
    assert roles.read_text() == '{"fake-calendar": "blocking"}'


def test_timestamp_matches_producer_local_offset_and_rejects_consistent_future(layout):
    local = NOW.astimezone(timezone(timedelta(hours=-5)))
    path = make(layout, local)
    assert backup.verify_set(path, now=NOW)["producer_offset_seconds"] == -18000
    future = make(layout, local + timedelta(hours=1))
    with pytest.raises(backup.BackupError, match="future timestamp"):
        backup.verify_set(future, now=NOW)
    assert backup.newest_verified(path.parent, now=NOW)[1] == path


@pytest.mark.parametrize("duplicate", [False, True])
def test_cli_never_emits_an_extra_or_ambiguous_manifest_field(layout, duplicate):
    path = make(layout)
    manifest = path / backup.MANIFEST
    data = json.loads(manifest.read_bytes())
    sentinel = "synthetic-never-display"
    if duplicate:
        manifest.write_text(json.dumps(data).replace('"integrity": "ok"', '"integrity": "' + sentinel + '", "integrity": "ok"', 1))
    else:
        data["restore_test"]["unapproved"] = sentinel
        manifest.write_text(json.dumps(data))
    result = subprocess.run([sys.executable, "-I", str(REPO / "scripts/nightly_backup.py"),
                             "--verify", str(path)], capture_output=True, text=True)
    assert result.returncode == 1
    assert sentinel not in result.stdout + result.stderr


def test_refuses_linked_backup_parent_and_marker(layout, tmp_path):
    data, root = layout
    other = tmp_path / "other"
    other.mkdir(mode=0o700)
    (other / "nightly").mkdir(mode=0o700)
    root.parent.symlink_to(other, target_is_directory=True)
    with pytest.raises(OSError):
        make(layout)
    assert not list((other / "nightly").iterdir())
    root.parent.unlink()
    marker = data / "deployed_commit"
    other_marker = other / "revision"
    marker.rename(other_marker)
    marker.symlink_to(other_marker)
    with pytest.raises(OSError):
        make(layout)
    assert backup.verified_sets(root) == []


def test_pruning_disabled_keeps_all_sets(layout, monkeypatch):
    # With PRUNING_ENABLED=False, no sets are deleted even when more than 3 exist
    # and some are older than 14 days.
    monkeypatch.setattr(backup, "PRUNING_ENABLED", False)
    old = [make(layout, NOW - timedelta(days=age)) for age in (20, 19, 18, 17)]
    ok, detail = backup.create_set(*layout, now=NOW,
                                   clock_sample=lambda: ("synthetic-boot", int(NOW.timestamp() * 10**9)))
    assert ok is True, detail
    present = {p for _, p in backup.verified_sets(layout[1])}
    for path in old:
        assert path in present, f"Set {path.name} was pruned but PRUNING_ENABLED is False"
    newest = layout[1] / NOW.strftime("%Y%m%d-%H%M%S")
    assert newest in present


def test_pruning_enabled_prunes(layout, monkeypatch):
    # With PRUNING_ENABLED=True, sets older than 14 days that have been witnessed
    # for 14 elapsed kernel days become eligible and are pruned beyond the keep=3 floor.
    monkeypatch.setattr(backup, "PRUNING_ENABLED", True)
    boot = "synthetic-boot"
    old = [make(layout, NOW - timedelta(days=age),
                elapsed=NOW - timedelta(days=age), boot=boot) for age in (22, 21, 20)]
    ok, detail = backup.create_set(*layout, now=NOW,
                                   clock_sample=lambda: (boot, int(NOW.timestamp() * 10**9)))
    assert ok is True, detail
    sets = backup.verified_sets(layout[1])
    # Keep floor is 3; the fourth (oldest) set must have been pruned.
    assert len(sets) == 3
    present_paths = {p for _, p in sets}
    assert old[0] not in present_paths, "Oldest set should have been pruned"


def test_read_uses_the_same_descriptor_if_roles_path_is_substituted(layout, monkeypatch):
    data, _ = layout
    original = backup._require_info
    roles = data / "calendar_roles.json"
    inode = roles.stat().st_ino

    def substitute(info, *args):
        if info.st_ino == inode and roles.exists() and not roles.is_symlink():
            roles.rename(data / "original.json")
            substitute_file = data / "substitute"
            substitute_file.write_text('{"other":"holiday"}')
            roles.symlink_to(substitute_file)
        return original(info, *args)

    monkeypatch.setattr(backup, "_require_info", substitute)
    result = make(layout)
    assert (result / "calendar_roles.json").read_text() == '{"fake-calendar": "blocking"}'


@pytest.mark.parametrize("prefix", [".scratch-", ".expired-"])
def test_workspaces_keep_live_leases_and_reclaim_hard_killed_process(layout, prefix):
    data, root = layout
    backup.pi_root(data, create=True)
    child = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import nightly_backup as b
with b._workspace(Path(sys.argv[2]), sys.argv[3]) as work:
    if sys.argv[3] == '.expired-':
        ready = Path(sys.argv[2]) / 'expiry-test-source'
        ready.mkdir(mode=0o700)
        (ready / 'synthetic.db').write_bytes(b'synthetic')
        ready.rename(work / 'renamed-set')
    else:
        (work / 'synthetic.db').write_bytes(b'synthetic')
    print(work.name, flush=True)
    sys.stdin.read()
"""
    with subprocess.Popen([sys.executable, "-I", "-c", child, str(REPO / "src"),
                           str(root), prefix], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as proc:
        try:
            name = proc.stdout.readline().strip()
            assert name.startswith(prefix)
            backup.reclaim_workspaces(root)
            assert list((root / name).rglob("synthetic.db"))
        finally:
            proc.kill()
            proc.wait(timeout=5)
    make(layout)
    assert not (root / name).exists()


def test_pruning_failure_reports_publication_separately(layout, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(backup, "PRUNING_ENABLED", True)
    monkeypatch.setattr(backup, "prune", Mock(side_effect=OSError("synthetic sensitive detail")))
    path = make(layout, retention_ok=False)
    assert backup.verify_set(path)
    make(layout, retention_ok=False)


def test_space_guard_counts_uncheckpointed_growth(layout, monkeypatch):
    from types import SimpleNamespace

    data, root = layout
    monkeypatch.setattr(backup, "MIN_FREE", 0)
    with closing(sqlite3.connect(data / "miles.db")) as writer:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        size = (data / "miles.db").stat().st_size
        writer.execute("INSERT INTO memories VALUES (zeroblob(524288))")
        writer.commit()
        assert (data / "miles.db").stat().st_size == size
        monkeypatch.setattr(backup.shutil, "disk_usage", lambda _: SimpleNamespace(free=5 * size))
        with pytest.raises(backup.BackupError, match="low disk"):
            make(layout)
    assert not backup.verified_sets(root)


def test_restore_checkpoint_records_empty_rebuilt_state(layout, tmp_path):
    chosen = make(layout)
    rebuilt = tmp_path / "rebuilt"
    rebuilt.mkdir()
    checkpoint = tmp_path / "checkpoint"
    backup.prepare_restore(rebuilt, chosen, checkpoint, now=NOW)
    backup.restore_pair(rebuilt, checkpoint, "selected")
    assert all((rebuilt / item).is_file() for item in backup.PAYLOAD)
    backup.restore_pair(rebuilt, checkpoint, "rollback")
    assert not list(rebuilt.iterdir())


def test_smaller_forward_jump_cannot_expire_a_set_one_minute_early(layout, monkeypatch):
    monkeypatch.setattr(backup, "PRUNING_ENABLED", True)
    victim_at = NOW - timedelta(days=14) + timedelta(minutes=1)
    victim = make(layout, victim_at)
    for hours in (72, 48, 24):
        make(layout, NOW - timedelta(hours=hours))
    make(layout, NOW + timedelta(hours=23), elapsed=NOW, retention_ok=False)
    assert victim.exists()


def test_reboot_and_missing_clock_witness_start_age_again(layout, monkeypatch):
    monkeypatch.setattr(backup, "PRUNING_ENABLED", True)
    victim = make(layout, NOW - timedelta(days=45))
    for age in (2, 1):
        make(layout, NOW - timedelta(days=age))
    make(layout, NOW, boot="new-synthetic-boot")
    assert victim.exists()
    (layout[1] / backup.RETENTION_CLOCK).unlink()
    make(layout, NOW + timedelta(days=1), boot="new-synthetic-boot")
    assert victim.exists()


def test_post_publication_interruption_does_not_become_idempotent_success(layout, monkeypatch):
    original = backup.publish

    def interrupted(stage, destination, **kwargs):
        original(stage, destination, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(backup, "publish", interrupted)
        with pytest.raises(KeyboardInterrupt):
            make(layout)
    published = layout[1] / NOW.strftime("%Y%m%d-%H%M%S")
    assert backup.verify_set(published, now=NOW)
    assert make(layout, retention_ok=False) == published
    make(layout, NOW + timedelta(days=1))
    assert not (layout[1] / backup.RETENTION_PENDING).exists()


def test_abandoned_intent_for_unpublished_candidate_is_reconciled(layout, monkeypatch):
    with monkeypatch.context() as patch:
        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt

        patch.setattr(backup, "publish", interrupted)
        with pytest.raises(KeyboardInterrupt):
            make(layout)
    assert (layout[1] / backup.RETENTION_PENDING).exists()
    make(layout)
    assert not (layout[1] / backup.RETENTION_PENDING).exists()


def test_replacing_checked_backup_parent_aborts_before_publication(layout, monkeypatch):
    data, root = layout
    before = make(layout, NOW - timedelta(days=1))
    original = backup.scratch_restore
    moved = data / "interrupted-backups"

    def change_parent(snapshot, workspace):
        outcome = original(snapshot, workspace)
        if workspace.name.startswith(".tmp-"):
            root.parent.rename(moved)
            root.mkdir(parents=True, mode=0o700)
            (root / "keep").touch()
        return outcome

    monkeypatch.setattr(backup, "scratch_restore", change_parent)
    with pytest.raises(backup.BackupError, match="backup directory changed"):
        make(layout)
    assert [path.name for path in root.iterdir()] == ["keep"]
    assert (moved / "nightly" / before.name).is_dir()


def test_publication_rename_stays_bound_if_parent_is_moved_at_rename(layout, monkeypatch):
    data, root = layout
    original = os.rename
    moved = data / "moved-backups"

    def swap(src, dst, **kwargs):
        if src == ".tmp-" + NOW.strftime("%Y%m%d-%H%M%S"):
            assert kwargs["src_dir_fd"] == kwargs["dst_dir_fd"]
            original(root.parent, moved)
            root.mkdir(parents=True, mode=0o700)
            (root / "keep").touch()
        return original(src, dst, **kwargs)

    monkeypatch.setattr(backup.os, "rename", swap)
    with pytest.raises(backup.BackupError, match="backup directory changed"):
        make(layout)
    assert [p.name for p in root.iterdir()] == ["keep"]
    old_root = moved / "nightly"
    assert backup.verify_set(old_root / NOW.strftime("%Y%m%d-%H%M%S"), now=NOW)
    assert backup.reconcile_retention(old_root)
