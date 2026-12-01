#!/usr/bin/env python3
"""Seed his tracks, books and reading memories once, or pause and resume
them around a rollback (see src/tracks_seed.py).

    python3 scripts/seed_tracks.py --file seed.json --dry-run   prints the report, writes nothing
    python3 scripts/seed_tracks.py --file seed.json             runs once; a second run writes nothing
    python3 scripts/seed_tracks.py --file seed_v2.json --key tracks_v2   seed v2 (src/seed_v2.py), same safety
    python3 scripts/seed_tracks.py --pause                      before redeploying old code
    python3 scripts/seed_tracks.py --resume                     unarchives exactly what --pause archived

The seed file is private. Only titles are printed, never memory text.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

import tracks_seed  # noqa: E402

if __name__ == "__main__":
    sys.exit(tracks_seed.main())
