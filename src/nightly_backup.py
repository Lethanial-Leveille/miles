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
MAX_CLOCK_STEP = timedelta(hours=48)
MONITORING = ".monitoring-since"
RETENTION_CLOCK = ".retention-clock"
RETENTION_PENDING = ".retention-pending"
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


def pi_root(data, *, create=False):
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
    return data / "backups" / "nightly"


@contextmanager
def _workspace(root, prefix):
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
                shutil.rmtree(work)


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


def _write_marker(root, name, instant):
    with _workspace(root, ".scratch-") as work:
        pending = work / "timestamp"
        with _create(pending) as stream:
            stream.write(instant.astimezone(timezone.utc).isoformat().encode())
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(root / name)
        _sync_dir(root)


def _read_marker(root, name, now):
    with _input(root / name, 0o600) as stream:
        return _utc(stream.read().decode(), now)


def enable_monitoring(root, *, now=None):
    with locked(root) as held:
        if not held:
            raise BackupError("backup already running")
        marker = root / MONITORING
        if not marker.exists() and not marker.is_symlink():
            _write_marker(root, MONITORING, now or datetime.now(timezone.utc))
        else:
            monitoring_since(root, now=now)


def monitoring_since(root, *, now=None):
    return _read_marker(root, MONITORING, now or datetime.now(timezone.utc))


def retention_pending(root):
    marker = root / RETENTION_PENDING
    return marker.exists() or marker.is_symlink()


@contextmanager
def retention_attempt(root, *, now=None):
    _write_marker(root, RETENTION_PENDING, now or datetime.now(timezone.utc))
    yield
    (root / RETENTION_PENDING).unlink()
    _sync_dir(root)


def retention_clock(root, now, prior):
    try:
        previous = _read_marker(root, RETENTION_CLOCK, now)
    except FileNotFoundError:
        previous = prior
    if previous is not None and not timedelta(0) <= now - previous <= MAX_CLOCK_STEP:
        raise BackupError("backup clock discontinuity")
    _write_marker(root, RETENTION_CLOCK, now)

def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(stage, destination):
    if destination.exists() or destination.is_symlink():
        raise BackupError("set already exists")
    for path in stage.iterdir():
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
    _sync_dir(stage)
    stage.rename(destination)
    try:
        _sync_dir(destination.parent)
    except BaseException:
        destination.rename(stage)
        raise


def prune(root, sets, *, keep, before=None):
    for created, path in sets[keep:]:
        if before is not None and created >= before:
            continue
        # Move the whole set out of the verified namespace before removing files.
        with _workspace(root, ".expired-") as trash:
            path.rename(Path(trash) / path.name)


def cleanup_staging(root, prefix):
    for item in root.iterdir():
        if item.name.startswith(prefix) and SET_NAME.fullmatch(item.name[len(prefix):]):
            if item.is_dir() and not item.is_symlink():
                require_mode(item, stat.S_ISDIR, 0o700)
                shutil.rmtree(item)


def create_set(data, root, *, now=None):
    """Return (ok, safe detail). A skipped overlapping run returns (None, detail)."""
    now = now or datetime.now().astimezone()
    name = now.strftime("%Y%m%d-%H%M%S")
    if root == data / "backups" / "nightly":
        pi_root(data, create=True)
    with locked(root) as held:
        if not held:
            return None, "backup already running"
        cleanup_staging(root, ".tmp-")
        reclaim_workspaces(root)
        destination = root / name
        if destination.exists() or destination.is_symlink():
            verify_set(destination, now=now)
            if retention_pending(root):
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
                inspect_set(stage, name=name, now=now)
            publish(stage, destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        if roles is None:
            return False, f"{name} missing calendar roles"
        try:
            with retention_attempt(root, now=created):
                sets = verified_sets(root, now=now)
                if not any(path == destination for _, path in sets):
                    raise BackupError("new set failed retention verification")
                prior = next((at for at, path in sets if path != destination), None)
                retention_clock(root, created, prior)
                prune(root, sets, keep=3, before=created - timedelta(days=14))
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
