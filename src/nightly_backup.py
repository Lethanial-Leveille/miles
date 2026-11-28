"""Private SQLite backup sets. Verification and restore use only local SQLite."""

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import time
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import mkdtemp, mkstemp

CORE_TABLES = (
    "tasks", "task_completions", "memories", "capture_keys", "agent_jobs",
    "conversation_history", "session_messages",
)
SET_NAME = re.compile(r"[0-9]{8}-[0-9]{6}")
REVISION = re.compile(r"[0-9a-f]{40}")
PAYLOAD = ("miles.db", "calendar_roles.json")
MANIFEST = "MANIFEST.json"
MIN_FREE = 1024 ** 3
CLOCK_SKEW = timedelta(minutes=5)
RETENTION_AGE = timedelta(days=14)
CLOCK_DRIFT = timedelta(minutes=5)
MONITORING = ".monitoring-since"
ROLLOUT = ".nightly-backup-enabled"
RETENTION_CLOCK = ".retention-clock"
RETENTION_PENDING = ".retention-pending"
# Disabled until the cleanup and inventory TOCTOU defects in KNOWN_LIMITS are fixed.
PRUNING_ENABLED = False
DISK_LOW_BYTES = 2 * 1024 ** 3  # 2 GiB: alert before the 1 GiB creation guard fires
MANIFEST_FIELDS = {
    "name", "created_at", "producer_offset_seconds", "files", "schema_version",
    "table_count", "deployed_commit", "integrity", "restore_test", "calendar_roles",
}
RESTORE_FIELDS = {
    "ok", "integrity", "tables", "matches_set_copy", "temp_file_removed",
    "live_counts_at_backup",
}


class BackupError(Exception):
    """An operator safe reason supplied by this module."""


@contextmanager
def _lock_file(path):
    with os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600), "rb") as lock:
        _require_info(os.fstat(lock.fileno()), stat.S_ISREG, 0o600)
        yield lock


@contextmanager
def locked(root):
    root.mkdir(mode=0o700, exist_ok=True, parents=True)
    require_mode(root, stat.S_ISDIR, 0o700)
    with _lock_file(root / ".lock") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def _require_info(info, kind, mode=None):
    if (not kind(info.st_mode) or info.st_uid != os.getuid()
            or (mode is not None and stat.S_IMODE(info.st_mode) != mode)):
        raise BackupError("unsafe permissions or file type")
    return info


@contextmanager
def _input(path, mode=None, *, parent_fd=None):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    with os.fdopen(fd, "rb") as stream:
        _require_info(os.fstat(stream.fileno()), stat.S_ISREG, mode)
        yield stream


@contextmanager
def _directory(path, *, parent_fd=None):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    try:
        info = _require_info(os.fstat(fd), stat.S_ISDIR)
        if info.st_mode & 0o022:
            raise BackupError("unsafe permissions or file type")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _pi_directory(data, *, create=False):
    # Refuse linked descendants of the explicitly chosen data directory.
    with _directory(data) as data_fd:
        if create:
            try:
                os.mkdir("backups", mode=0o700, dir_fd=data_fd)
            except FileExistsError:
                pass
        with _directory("backups", parent_fd=data_fd) as backups_fd:
            if create:
                try:
                    os.mkdir("nightly", mode=0o700, dir_fd=backups_fd)
                except FileExistsError:
                    pass
            with _directory("nightly", parent_fd=backups_fd) as root_fd:
                _require_info(os.fstat(root_fd), stat.S_ISDIR, 0o700)
                parent = data / "backups"
                root = parent / "nightly"
                anchored = ((data, data_fd), (parent, backups_fd), (root, root_fd))

                def check():
                    for path, fd in anchored:
                        try:
                            seen = path.lstat()
                        except FileNotFoundError:
                            raise BackupError("backup directory changed") from None
                        mode = 0o700 if path == root else None
                        _require_info(seen, stat.S_ISDIR, mode)
                        if seen.st_mode & 0o022 or not os.path.samestat(seen, os.fstat(fd)):
                            raise BackupError("backup directory changed")

                check()
                yield root, root_fd, check


def pi_root(data, *, create=False):
    with _pi_directory(data, create=create) as (root, _, __):
        return root


def disk_free(root):
    """Return free bytes on the volume holding root, or None on error."""
    try:
        return shutil.disk_usage(root).free
    except OSError:
        return None


@contextmanager
def _workspace(root, prefix, *, root_fd=None):
    # Hold the registry lock until the private workspace has an active lease.
    with _lock_file(root / ".work-lock") as registry:
        fcntl.flock(registry, fcntl.LOCK_EX)
        work = Path(mkdtemp(prefix=prefix, dir=root))
        with _lock_file(work / ".lease") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            fcntl.flock(registry, fcntl.LOCK_UN)
            try:
                yield work
            finally:
                # Keep the lease live and serialize deletion with reclamation.
                fcntl.flock(registry, fcntl.LOCK_EX)
                if root_fd is None:
                    shutil.rmtree(work)
                else:
                    shutil.rmtree(work.name, dir_fd=root_fd)


def reclaim_workspaces(root):
    with _lock_file(root / ".work-lock") as registry:
        fcntl.flock(registry, fcntl.LOCK_EX)
        for work in root.iterdir():
            if not re.fullmatch(r"\.(scratch|expired)-[a-z0-9_]{8}", work.name):
                continue
            require_mode(work, stat.S_ISDIR, 0o700)
            with _lock_file(work / ".lease") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                shutil.rmtree(work)


def require_mode(path, kind, mode):
    return _require_info(path.lstat(), kind, mode)

def _create(path):
    return os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb")


def _db_read(path, *, snapshot=False):
    options = "?mode=ro&immutable=1" if snapshot else "?mode=ro"
    return sqlite3.connect(path.absolute().as_uri() + options, uri=True)


def _copy_db(source, destination):
    with _create(destination):
        pass
    with closing(sqlite3.connect(destination)) as target:
        # A bounded failure is preferable to repeatedly waiting on a blocked writer.
        def progress(status, remaining, total):
            if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise BackupError("database busy")

        source_version = source.execute("PRAGMA schema_version").fetchone()[0]
        source.backup(target, pages=128, progress=progress)
        if target.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
            raise BackupError("snapshot could not be made standalone")
        # SQLite increments the destination schema cookie during backup. Preserve
        # the source value in this fresh, private destination for exact restore checks.
        target.execute(f"PRAGMA schema_version={source_version}")


def _schema(conn):
    return (conn.execute("PRAGMA schema_version").fetchone()[0],
            conn.execute("SELECT count(*) FROM sqlite_schema WHERE type = 'table'").fetchone()[0])


def _counts(conn):
    return {name: conn.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
            for name in CORE_TABLES}


def _integrity(conn, *, quick=False):
    if conn.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise BackupError("SQLite integrity check failed")
    if quick and conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise BackupError("SQLite quick check failed")


def scratch_restore(snapshot, workspace):
    """Restore without importing app code, starting a service or using the network."""
    with _workspace(workspace, ".scratch-") as temp:
        restored = Path(temp) / "miles.db"
        with closing(_db_read(snapshot, snapshot=True)) as source:
            _integrity(source, quick=True)
            expected = _schema(source), _counts(source)
            _copy_db(source, restored)
        with closing(_db_read(restored, snapshot=True)) as conn:
            _integrity(conn)
            if (_schema(conn), _counts(conn)) != expected:
                raise BackupError("scratch restore mismatch")
    return {
        "ok": True, "integrity": "ok", "tables": expected[1],
        "matches_set_copy": True, "temp_file_removed": True,
    }


def _strict_json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise BackupError("duplicate JSON field")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=unique)


def _roles(raw):
    roles = _strict_json(raw)
    if not isinstance(roles, dict) or any(
        not key or value not in ("blocking", "club", "holiday") for key, value in roles.items()
    ):
        raise BackupError("invalid calendar roles")


def _file_record(path):
    with _input(path, 0o600) as stream:
        return {"size": os.fstat(stream.fileno()).st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def _utc(value, now):
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() != timedelta(0) or instant > now + CLOCK_SKEW:
        raise BackupError("invalid or future timestamp")
    return instant


def _time(manifest, now):
    instant = _utc(manifest["created_at"], now)
    offset = manifest["producer_offset_seconds"]
    if type(offset) is not int or abs(offset) >= 86400:
        raise BackupError("invalid producer offset")
    producer_time = instant.astimezone(timezone(timedelta(seconds=offset)))
    if producer_time.strftime("%Y%m%d-%H%M%S") != manifest["name"]:
        raise BackupError("timestamp does not match set name")
    return instant


def _integer(value):
    return type(value) is int and value >= 0


def inspect_set(path, *, name=None, now=None, hashes=True):
    """Require a complete, verified manifest and exact expected file inventory."""
    now = now or datetime.now(timezone.utc)
    name = path.name if name is None else name
    if not SET_NAME.fullmatch(name):
        raise BackupError("invalid set name")
    datetime.strptime(name, "%Y%m%d-%H%M%S")
    require_mode(path, stat.S_ISDIR, 0o700)
    if {entry.name for entry in path.iterdir()} != {*PAYLOAD, MANIFEST}:
        raise BackupError("incomplete set")
    manifest_file = path / MANIFEST
    with _input(manifest_file, 0o600) as stream:
        raw = stream.read()
    manifest = _strict_json(raw)
    if (not isinstance(manifest, dict) or set(manifest) != MANIFEST_FIELDS
            or manifest["name"] != name or manifest["integrity"] != "ok"
            or manifest["calendar_roles"] != "present"
            or not REVISION.fullmatch(manifest["deployed_commit"])
            or not all(_integer(manifest[key]) for key in ("schema_version", "table_count"))):
        raise BackupError("invalid manifest metadata")
    _time(manifest, now)
    result = manifest["restore_test"]
    if (not isinstance(result, dict) or set(result) != RESTORE_FIELDS
            or result["ok"] is not True or result["integrity"] != "ok"
            or result["matches_set_copy"] is not True or result["temp_file_removed"] is not True):
        raise BackupError("unverified restore")
    for counts in (result["tables"], result["live_counts_at_backup"]):
        if set(counts) != set(CORE_TABLES) or not all(map(_integer, counts.values())):
            raise BackupError("invalid restore counts")
    if set(manifest["files"]) != set(PAYLOAD):
        raise BackupError("invalid manifest file inventory")
    for item in PAYLOAD:
        item_path = path / item
        record = manifest["files"][item]
        if (not isinstance(record, dict) or set(record) != {"size", "sha256"}
                or not _integer(record["size"]) or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
                or require_mode(item_path, stat.S_ISREG, 0o600).st_size != record["size"]
                or (hashes and _file_record(item_path) != record)):
            raise BackupError("manifest file mismatch")
    return manifest, hashlib.sha256(raw).hexdigest()


LOCAL_ERRORS = (BackupError, OSError, sqlite3.Error, ValueError, KeyError, TypeError, AttributeError, OverflowError)


def verify_set(path, *, name=None, now=None, expected_digest=None, with_digest=False):
    manifest, digest = inspect_set(path, name=name, now=now)
    if expected_digest is not None and digest != expected_digest:
        raise BackupError("backup identity conflict")
    with _input(path / "calendar_roles.json", 0o600) as stream:
        _roles(stream.read())
    result = scratch_restore(path / "miles.db", path.parent)
    if result["tables"] != manifest["restore_test"]["tables"]:
        raise BackupError("manifest restore counts mismatch")
    with closing(_db_read(path / "miles.db", snapshot=True)) as conn:
        if _schema(conn) != (manifest["schema_version"], manifest["table_count"]):
            raise BackupError("manifest schema mismatch")
    return (manifest, digest) if with_digest else manifest


def _verified_candidates(root, *, now=None):
    if not root.exists() and not root.is_symlink():
        return []
    require_mode(root, stat.S_ISDIR, 0o700)
    now = now or datetime.now(timezone.utc)
    sets = []
    for path in root.iterdir():
        if not SET_NAME.fullmatch(path.name):
            continue
        try:
            manifest, digest = verify_set(path, now=now, with_digest=True)
            sets.append((_time(manifest, now), path, digest))
        except LOCAL_ERRORS:
            continue
    return sorted(sets, reverse=True)


def verified_sets(root, *, now=None):
    return [(at, path) for at, path, _ in _verified_candidates(root, now=now)]


def newest_verified(root, *, now=None):
    if not root.exists() and not root.is_symlink():
        return None
    require_mode(root, stat.S_ISDIR, 0o700)
    now = now or datetime.now(timezone.utc)
    candidates = []
    for path in root.iterdir():
        if not SET_NAME.fullmatch(path.name):
            continue
        try:
            manifest, digest = inspect_set(path, now=now, hashes=False)
            candidates.append((_time(manifest, now), path, digest))
        except LOCAL_ERRORS:
            continue
    for candidate in sorted(candidates, reverse=True):
        _, path, digest = candidate
        try:
            verify_set(path, now=now, expected_digest=digest)
        except LOCAL_ERRORS:
            continue
        return candidate
    return None


def _write_state(root, name, payload):
    with _workspace(root, ".scratch-") as work:
        pending = work / "state"
        with _create(pending) as stream:
            stream.write(json.dumps(payload, sort_keys=True).encode())
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(root / name)
        _sync_dir(root)


def _read_state(root, name):
    with _input(root / name, 0o600) as stream:
        return _strict_json(stream.read())


def _marker_since(root, name, now):
    return _utc(_read_state(root, name), now)


def enable_monitoring(data, *, now=None):
    now = now or datetime.now(timezone.utc)
    with _pi_directory(data, create=True) as (root, _, check), locked(root) as held:
        if not held:
            raise BackupError("backup already running")
        present = [(folder / marker).exists() or (folder / marker).is_symlink()
                   for folder, marker in ((data, ROLLOUT), (root, MONITORING))]
        if all(present):
            monitoring_since(data, now=now, required=True)
        elif any(present):
            raise BackupError("incomplete monitoring state")
        else:
            check()
            instant = now.astimezone(timezone.utc).isoformat()
            _write_state(data, ROLLOUT, instant)
            check()
            _write_state(root, MONITORING, instant)


def monitoring_since(data, *, now=None, required=False):
    now = now or datetime.now(timezone.utc)
    outside = data / ROLLOUT
    try:
        root = pi_root(data)
    except FileNotFoundError:
        if required or outside.exists() or outside.is_symlink():
            raise BackupError("backup monitoring state missing") from None
        return None
    inside = root / MONITORING
    if not required and not any(p.exists() or p.is_symlink() for p in (outside, inside)):
        return None
    try:
        activated = _marker_since(data, ROLLOUT, now)
        if activated != _marker_since(root, MONITORING, now):
            raise BackupError("backup monitoring state mismatch")
    except FileNotFoundError:
        raise BackupError("backup monitoring state missing") from None
    return activated


def _retention_intents(root):
    try:
        entries = _read_state(root, RETENTION_PENDING)
    except FileNotFoundError:
        return {}
    if (not isinstance(entries, dict) or not entries
            or any(not SET_NAME.fullmatch(name) or not isinstance(digest, str)
                   or not re.fullmatch(r"[0-9a-f]{64}", digest) for name, digest in entries.items())):
        raise BackupError("invalid retention intent")
    return entries


def _save_intents(root, entries):
    if entries:
        _write_state(root, RETENTION_PENDING, entries)
    else:
        (root / RETENTION_PENDING).unlink(missing_ok=True)
        _sync_dir(root)


def reconcile_retention(root):
    entries = _retention_intents(root)
    published = {}
    for name, digest in entries.items():
        destination = root / name
        if destination.exists() or destination.is_symlink():
            require_mode(destination, stat.S_ISDIR, 0o700)
            if _file_record(destination / MANIFEST)["sha256"] != digest:
                raise BackupError("backup identity conflict")
            published[name] = digest
    if entries != published:
        _save_intents(root, published)
    return bool(published)


def record_retention_intent(root, name, digest):
    entries = _retention_intents(root)
    entries[name] = digest
    _save_intents(root, entries)


def complete_retention(root):
    _save_intents(root, {})


def _retention_sample():
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    return boot, time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def aged_for_retention(root, candidates, now, sample):
    """Only delete an exact manifest witnessed for fourteen kernel elapsed days."""
    boot, tick = sample
    if not isinstance(boot, str) or not boot or not _integer(tick):
        raise BackupError("backup clock unavailable")
    try:
        state = _read_state(root, RETENTION_CLOCK)
    except FileNotFoundError:
        state = None
    witnesses = {}
    if state is not None:
        if set(state) != {"boot", "tick", "wall", "witnesses"}:
            raise BackupError("invalid retention clock")
        if state["boot"] == boot:
            wall = _utc(state["wall"], now)
            old_tick = state["tick"]
            if not _integer(old_tick) or tick < old_tick:
                raise BackupError("backup clock discontinuity")
            elapsed = timedelta(microseconds=(tick - old_tick) // 1000)
            if abs(now - wall - elapsed) > CLOCK_DRIFT:
                raise BackupError("backup clock discontinuity")
            witnesses = state["witnesses"]
            if (not isinstance(witnesses, dict)
                    or any(not re.fullmatch(r"[0-9a-f]{64}", key) or not _integer(value)
                           or value > old_tick for key, value in witnesses.items())):
                raise BackupError("invalid retention witnesses")
    current = {digest: witnesses.get(digest, tick) for _, _, digest in candidates}
    _write_state(root, RETENTION_CLOCK, {"boot": boot, "tick": tick, "wall": now.isoformat(),
                                       "witnesses": current})
    minimum_ns = int(RETENTION_AGE.total_seconds()) * 10**9
    return {path for created, path, digest in candidates
            if tick - current[digest] >= minimum_ns and created < now - RETENTION_AGE}


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(stage, destination, *, root_fd=None):
    if destination.exists() or destination.is_symlink():
        raise BackupError("set already exists")
    for path in stage.iterdir():
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
    _sync_dir(stage)
    if root_fd is None:
        stage.rename(destination)
    else:
        os.rename(stage.name, destination.name, src_dir_fd=root_fd, dst_dir_fd=root_fd)
    try:
        if root_fd is None:
            _sync_dir(destination.parent)
        else:
            os.fsync(root_fd)
    except BaseException:
        if root_fd is None:
            destination.rename(stage)
        else:
            os.rename(destination.name, stage.name, src_dir_fd=root_fd, dst_dir_fd=root_fd)
        raise


def prune(root, sets, *, keep, eligible=None, check=None, root_fd=None):
    for _, path in sets[keep:]:
        if eligible is not None and path not in eligible:
            continue
        # Move the whole set out of the verified namespace before removing files.
        if check is not None:
            check()
        with _workspace(root, ".expired-", root_fd=root_fd) as trash:
            if check is not None:
                check()
            if root_fd is None:
                path.rename(trash / path.name)
            else:
                with _directory(trash.name, parent_fd=root_fd) as trash_fd:
                    os.rename(path.name, path.name, src_dir_fd=root_fd, dst_dir_fd=trash_fd)


def cleanup_staging(root, prefix):
    for item in root.iterdir():
        if item.name.startswith(prefix) and SET_NAME.fullmatch(item.name[len(prefix):]):
            if item.is_dir() and not item.is_symlink():
                require_mode(item, stat.S_ISDIR, 0o700)
                shutil.rmtree(item)


def create_set(data, root, *, now=None, clock_sample=None):
    """Return (ok, safe detail). A skipped overlapping run returns (None, detail)."""
    now = now or datetime.now().astimezone()
    clock_sample = clock_sample or _retention_sample
    if root == data / "backups" / "nightly":
        with _pi_directory(data, create=True) as (anchored, root_fd, check):
            return _create_set(data, anchored, now, clock_sample, check, root_fd)
    return _create_set(data, root, now, clock_sample, lambda: None, None)


def _create_set(data, root, now, clock_sample, check, root_fd):
    name = now.strftime("%Y%m%d-%H%M%S")
    check()
    with locked(root) as held:
        if not held:
            return None, "backup already running"
        check()
        cleanup_staging(root, ".tmp-")
        reclaim_workspaces(root)
        pending = reconcile_retention(root)
        try:
            sampled = clock_sample()
        except LOCAL_ERRORS:
            sampled = None
        destination = root / name
        if destination.exists() or destination.is_symlink():
            verify_set(destination, now=now)
            if pending:
                return False, f"{name} verified; retention failed"
            return True, f"{name} already verified"
        db_path = data / "miles.db"
        source = db_path.lstat()
        if not stat.S_ISREG(source.st_mode):
            raise BackupError("invalid database input")
        with _directory(data) as data_fd:
            with _input("deployed_commit", parent_fd=data_fd) as stream:
                revision = stream.read().decode().strip()
            if not REVISION.fullmatch(revision):
                raise BackupError("invalid deployed revision")
            try:
                with _input("calendar_roles.json", 0o600, parent_fd=data_fd) as stream:
                    roles = stream.read()
            except FileNotFoundError:
                roles = None
        if roles is not None:
            _roles(roles)
        stage = root / (".tmp-" + name)
        check()
        stage.mkdir(mode=0o700)
        try:
            snapshot = stage / "miles.db"
            with closing(_db_read(db_path)) as live:
                live.execute("BEGIN")
                schema_version, table_count = _schema(live)
                pages = live.execute("PRAGMA page_count").fetchone()[0]
                page_size = live.execute("PRAGMA page_size").fetchone()[0]
                if shutil.disk_usage(root).free < max(MIN_FREE, 5 * pages * page_size):
                    raise BackupError("low disk space")
                counts = _counts(live)
                _copy_db(live, snapshot)
            with closing(_db_read(snapshot, snapshot=True)) as conn:
                if _schema(conn) != (schema_version, table_count):
                    raise BackupError("source schema mismatch")
            if roles is not None:
                with _create(stage / "calendar_roles.json") as stream:
                    stream.write(roles)
            restore_test = scratch_restore(snapshot, stage)
            check()
            restore_test["live_counts_at_backup"] = counts
            files = {key: _file_record(stage / key) for key in PAYLOAD if (stage / key).exists()}
            (stage / ".work-lock").unlink()
            created = now.astimezone(timezone.utc)
            manifest = {
                "name": name, "created_at": created.isoformat(), "files": files,
                "producer_offset_seconds": int(now.utcoffset().total_seconds()),
                "schema_version": schema_version, "table_count": table_count,
                "deployed_commit": revision, "integrity": "ok", "restore_test": restore_test,
                "calendar_roles": "present" if roles is not None else "absent",
            }
            with _create(stage / MANIFEST) as stream:
                stream.write(json.dumps(manifest, sort_keys=True).encode() + b"\n")
            if roles is not None:
                _, digest = inspect_set(stage, name=name, now=now)
                record_retention_intent(root, name, digest)
            check()
            publish(stage, destination, root_fd=root_fd)
        finally:
            check()
            if stage.exists():
                shutil.rmtree(stage)
        if roles is None:
            return False, f"{name} missing calendar roles"
        try:
            check()
            candidates = _verified_candidates(root, now=now)
            sets = [(at, path) for at, path, _ in candidates]
            if not any(path == destination for _, path in sets):
                raise BackupError("new set failed retention verification")
            check()
            if PRUNING_ENABLED:
                if sampled is None:
                    raise BackupError("backup clock unavailable")
                eligible = aged_for_retention(root, candidates, created, sampled)
                prune(root, sets, keep=3, eligible=eligible, check=check, root_fd=root_fd)
                check()
            complete_retention(root)
        except (*LOCAL_ERRORS, KeyboardInterrupt):
            return False, f"{name} verified; retention failed"
        return True, f"{name} verified"


def safe_reason(exc):
    return str(exc) if isinstance(exc, BackupError) else {
        errno.ENOSPC: "low disk space",
        errno.ENOENT: "required input missing",
        errno.EACCES: "file access denied",
    }.get(getattr(exc, "errno", None), "backup operation failed")


def _copy_private(source, destination):
    with _input(source, 0o600) as src, _create(destination) as dst:
        shutil.copyfileobj(src, dst)


def prepare_restore(data, selected, checkpoint, *, now=None):
    """Materialize and durably publish both complete recovery pairs before replacement."""
    selected_manifest = verify_set(selected, now=now)
    with _directory(data), _directory(checkpoint.parent):
        stage = Path(mkdtemp(prefix=".restore-checkpoint-", dir=checkpoint.parent))
        try:
            metadata = {}
            rollback_present = [(data / item).exists() or (data / item).is_symlink()
                                for item in (*PAYLOAD, "miles.db-wal", "miles.db-shm", "miles.db-journal")]
            if any(rollback_present) and not all(rollback_present[:2]):
                raise BackupError("incomplete starting restore pair")
            for choice in ("selected", "rollback"):
                pair = stage / choice
                pair.mkdir(mode=0o700)
                if choice == "rollback" and not any(rollback_present):
                    metadata[choice] = None
                    _sync_dir(pair)
                    continue
                original = selected if choice == "selected" else data
                _copy_private(original / "calendar_roles.json", pair / "calendar_roles.json")
                if choice == "selected":
                    _copy_private(original / "miles.db", pair / "miles.db")
                else:
                    with closing(_db_read(original / "miles.db")) as live:
                        _copy_db(live, pair / "miles.db")
                with _input(pair / "calendar_roles.json", 0o600) as roles:
                    _roles(roles.read())
                with closing(_db_read(pair / "miles.db", snapshot=True)) as conn:
                    _integrity(conn, quick=True)
                metadata[choice] = {name: _file_record(pair / name) for name in PAYLOAD}
                if choice == "selected" and metadata[choice] != selected_manifest["files"]:
                    raise BackupError("selected restore set changed")
                for item in pair.iterdir():
                    with _input(item, 0o600) as stream:
                        os.fsync(stream.fileno())
                _sync_dir(pair)
            with _create(stage / MANIFEST) as stream:
                stream.write(json.dumps(metadata, sort_keys=True).encode())
                stream.flush()
                os.fsync(stream.fileno())
            _sync_dir(stage)
            if checkpoint.exists() or checkpoint.is_symlink():
                raise BackupError("restore checkpoint already exists")
            stage.rename(checkpoint)
            _sync_dir(checkpoint.parent)
        finally:
            if stage.exists():
                shutil.rmtree(stage)


def _replace_restore_file(source, path):
    fd, pending_name = mkstemp(prefix=f".restore-{path.name}-", dir=path.parent)
    pending = Path(pending_name)
    try:
        with os.fdopen(fd, "wb") as dst, _input(source, 0o600) as src:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        pending.replace(path)
        _sync_dir(path.parent)
    finally:
        pending.unlink(missing_ok=True)


def restore_pair(data, checkpoint, choice):
    """Repeat a chosen pair after interruption, with all database writers stopped."""
    if choice not in ("selected", "rollback"):
        raise BackupError("invalid restore choice")
    with _directory(data):
        require_mode(checkpoint, stat.S_ISDIR, 0o700)
        pair = checkpoint / choice
        require_mode(pair, stat.S_ISDIR, 0o700)
        with _input(checkpoint / MANIFEST, 0o600) as stream:
            metadata = _strict_json(stream.read())
        expected = metadata[choice]
        if expected is None:
            if choice != "rollback" or any(pair.iterdir()):
                raise BackupError("restore checkpoint verification failed")
        elif {name: _file_record(pair / name) for name in PAYLOAD} != expected:
            raise BackupError("restore checkpoint verification failed")
        # The durable rollback image already includes committed WAL contents.
        for suffix in ("-wal", "-shm", "-journal"):
            (data / ("miles.db" + suffix)).unlink(missing_ok=True)
        _sync_dir(data)
        if expected is None:
            for name in PAYLOAD:
                (data / name).unlink(missing_ok=True)
            _sync_dir(data)
            return
        for name in PAYLOAD:
            _replace_restore_file(pair / name, data / name)
        if {name: _file_record(data / name) for name in PAYLOAD} != expected:
            raise BackupError("restored pair verification failed")
