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
from tempfile import TemporaryDirectory

CORE_TABLES = (
    "tasks", "task_completions", "memories", "capture_keys", "agent_jobs",
    "conversation_history", "session_messages",
)
SET_NAME = re.compile(r"[0-9]{8}-[0-9]{6}")
REVISION = re.compile(r"[0-9a-f]{40}")
PAYLOAD = ("miles.db", "calendar_roles.json")
MANIFEST = "MANIFEST.json"
MIN_FREE = 1024 ** 3


class BackupError(Exception):
    """An operator safe reason supplied by this module."""


@contextmanager
def locked(root):
    root.mkdir(mode=0o700, exist_ok=True, parents=True)
    require_mode(root, stat.S_ISDIR, 0o700)
    with os.fdopen(os.open(root / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def require_mode(path, kind, mode):
    info = path.lstat()
    if not kind(info.st_mode) or stat.S_IMODE(info.st_mode) != mode or info.st_uid != os.getuid():
        raise BackupError("unsafe permissions or file type")
    return info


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
    with TemporaryDirectory(prefix=".restore-", dir=workspace) as temp:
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


def _roles(raw):
    roles = json.loads(raw)
    if not isinstance(roles, dict) or any(
        not key or value not in ("blocking", "club", "holiday") for key, value in roles.items()
    ):
        raise BackupError("invalid calendar roles")


def _file_record(path):
    info = require_mode(path, stat.S_ISREG, 0o600)
    with path.open("rb") as stream:
        return {"size": info.st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def _time(manifest):
    value = datetime.fromisoformat(manifest["created_at"])
    if value.utcoffset() != timedelta(0):
        raise BackupError("invalid manifest timestamp")
    return value


def _integer(value):
    return type(value) is int and value >= 0


def inspect_set(path, *, name=None, hashes=True):
    """Require a complete, verified manifest and exact expected file inventory."""
    name = path.name if name is None else name
    if not SET_NAME.fullmatch(name):
        raise BackupError("invalid set name")
    datetime.strptime(name, "%Y%m%d-%H%M%S")
    require_mode(path, stat.S_ISDIR, 0o700)
    if {entry.name for entry in path.iterdir()} != {*PAYLOAD, MANIFEST}:
        raise BackupError("incomplete set")
    manifest_file = path / MANIFEST
    require_mode(manifest_file, stat.S_ISREG, 0o600)
    manifest = json.loads(manifest_file.read_bytes())
    if (manifest["name"] != name or manifest["integrity"] != "ok"
            or manifest["calendar_roles"] != "present"
            or not REVISION.fullmatch(manifest["deployed_commit"])
            or not all(_integer(manifest[key]) for key in ("schema_version", "table_count"))):
        raise BackupError("invalid manifest metadata")
    _time(manifest)
    result = manifest["restore_test"]
    if (result["ok"] is not True or result["integrity"] != "ok"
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
        if (not _integer(record["size"]) or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
                or require_mode(item_path, stat.S_ISREG, 0o600).st_size != record["size"]
                or (hashes and _file_record(item_path) != record)):
            raise BackupError("manifest file mismatch")
    return manifest


LOCAL_ERRORS = (BackupError, OSError, sqlite3.Error, ValueError, KeyError, TypeError, AttributeError)


def verify_set(path, *, name=None):
    manifest = inspect_set(path, name=name)
    _roles((path / "calendar_roles.json").read_bytes())
    result = scratch_restore(path / "miles.db", path.parent)
    if result["tables"] != manifest["restore_test"]["tables"]:
        raise BackupError("manifest restore counts mismatch")
    with closing(_db_read(path / "miles.db", snapshot=True)) as conn:
        if _schema(conn) != (manifest["schema_version"], manifest["table_count"]):
            raise BackupError("manifest schema mismatch")
    return manifest


def verified_sets(root, *, hashes=True):
    if not root.exists():
        return []
    require_mode(root, stat.S_ISDIR, 0o700)
    sets = []
    for path in root.iterdir():
        if not SET_NAME.fullmatch(path.name):
            continue
        try:
            manifest = inspect_set(path, hashes=hashes)
            sets.append((_time(manifest), path))
        except LOCAL_ERRORS:
            continue
    return sorted(sets, reverse=True)


def newest_verified(root):
    # Avoid hashing every retained snapshot during each watchdog check.
    for created, path in verified_sets(root, hashes=False):
        try:
            inspect_set(path)
        except LOCAL_ERRORS:
            continue
        return created, path
    return None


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
        with TemporaryDirectory(prefix=".expired-", dir=root) as trash:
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
    with locked(root) as held:
        if not held:
            return None, "backup already running"
        cleanup_staging(root, ".tmp-")
        destination = root / name
        if destination.exists() or destination.is_symlink():
            verify_set(destination)
            return True, f"{name} already verified"
        db_path = data / "miles.db"
        source = db_path.lstat()
        if not stat.S_ISREG(source.st_mode):
            raise BackupError("invalid database input")
        if shutil.disk_usage(root).free < max(MIN_FREE, 5 * source.st_size):
            raise BackupError("low disk space")
        revision = (data / "deployed_commit").read_text().strip()
        if not REVISION.fullmatch(revision):
            raise BackupError("invalid deployed revision")
        stage = root / (".tmp-" + name)
        stage.mkdir(mode=0o700)
        try:
            snapshot = stage / "miles.db"
            with closing(_db_read(db_path)) as live:
                live.execute("BEGIN")
                schema_version, table_count = _schema(live)
                counts = _counts(live)
                _copy_db(live, snapshot)
            with closing(_db_read(snapshot, snapshot=True)) as conn:
                if _schema(conn) != (schema_version, table_count):
                    raise BackupError("source schema mismatch")
            roles_path = data / "calendar_roles.json"
            try:
                require_mode(roles_path, stat.S_ISREG, 0o600)
                roles = roles_path.read_bytes()
            except FileNotFoundError:
                roles = None
            if roles is not None:
                _roles(roles)
                with _create(stage / "calendar_roles.json") as stream:
                    stream.write(roles)
            restore_test = scratch_restore(snapshot, stage)
            restore_test["live_counts_at_backup"] = counts
            files = {path.name: _file_record(path) for path in stage.iterdir()}
            created = now.astimezone(timezone.utc)
            manifest = {
                "name": name, "created_at": created.isoformat(), "files": files,
                "schema_version": schema_version, "table_count": table_count,
                "deployed_commit": revision, "integrity": "ok", "restore_test": restore_test,
                "calendar_roles": "present" if roles is not None else "absent",
            }
            with _create(stage / MANIFEST) as stream:
                stream.write(json.dumps(manifest, sort_keys=True).encode() + b"\n")
            if roles is not None:
                inspect_set(stage, name=name)
            publish(stage, destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        if roles is None:
            return False, f"{name} missing calendar roles"
        try:
            prune(root, verified_sets(root), keep=3, before=created - timedelta(days=14))
        except (*LOCAL_ERRORS, KeyboardInterrupt):
            return True, f"{name} verified; retention deferred"
        return True, f"{name} verified"


def safe_reason(exc):
    return str(exc) if isinstance(exc, BackupError) else {
        errno.ENOSPC: "low disk space",
        errno.ENOENT: "required input missing",
        errno.EACCES: "file access denied",
    }.get(getattr(exc, "errno", None), "backup operation failed")
