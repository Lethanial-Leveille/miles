#!/usr/bin/env python3
"""Create a Pi backup or verify a set without loading app configuration."""

import argparse
import json
import os
import signal
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import nightly_backup as backup  # noqa: E402


def interrupted(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", action="store_true", help="scheduled Pi run with watchdog reporting")
    action.add_argument("--verify", type=Path, metavar="SET")
    action.add_argument("--newest", action="store_true", help="print the newest verified set identity")
    action.add_argument("--enable-monitoring", action="store_true", help="start freshness monitoring at rollout")
    args = parser.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM, interrupted)
    data = Path(__file__).resolve().parents[1] / "data"
    if args.run:
        # Only the explicitly selected scheduled mode can load app code or report.
        now = datetime.now().astimezone()
        try:
            ok, detail = backup.create_set(data, data / "backups" / "nightly", now=now)
        except KeyboardInterrupt:
            ok, detail = False, "backup interrupted"
        except backup.LOCAL_ERRORS as exc:
            ok, detail = False, backup.safe_reason(exc)
        if ok is not None:
            try:
                import agent_watchdog
                agent_watchdog.job_report("backup", now.date().isoformat(), ok, detail)
            except Exception:
                print("backup watchdog report failed", file=sys.stderr)
                return 1
        print(detail)
        return int(ok is False)
    try:
        if args.enable_monitoring:
            backup.enable_monitoring(backup.pi_root(data, create=True))
            print("Backup freshness monitoring enabled.")
        elif args.newest:
            latest = backup.newest_verified(backup.pi_root(data))
            if latest is None:
                raise backup.BackupError("no verified set")
            print(json.dumps({"name": latest[1].name, "manifest_sha256": latest[2]}))
        else:
            manifest = backup.verify_set(args.verify)
            checked = manifest["restore_test"]
            restore = {key: checked[key] for key in sorted(backup.RESTORE_FIELDS)}
            print(json.dumps({"name": manifest["name"], "restore_test": restore}, sort_keys=True))
    except KeyboardInterrupt:
        print("verification interrupted", file=sys.stderr)
        return 1
    except backup.LOCAL_ERRORS as exc:
        print(backup.safe_reason(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
