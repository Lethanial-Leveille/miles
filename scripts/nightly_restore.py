#!/usr/bin/env python3
"""Prepare or replay a recoverable offline database and calendar roles restore."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import nightly_backup as backup  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writers-stopped", action="store_true", required=True,
                        help="confirm that all live writers are stopped and will stay stopped")
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path, metavar="VERIFIED_SET")
    action.add_argument("--apply", choices=("selected", "rollback"))
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.prepare:
            backup.prepare_restore(args.data, args.prepare, args.checkpoint)
        else:
            backup.restore_pair(args.data, args.checkpoint, args.apply)
    except KeyboardInterrupt:
        print("Restore interrupted. Keep writers stopped and check the checkpoint.", file=sys.stderr)
        return 1
    except backup.LOCAL_ERRORS as exc:
        print(backup.safe_reason(exc), file=sys.stderr)
        return 1
    print("Restore checkpoint verified." if args.prepare else "Restored pair verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
