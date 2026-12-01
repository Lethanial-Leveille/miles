#!/usr/bin/env python3
"""Coach his last workouts: suggestions as cards in Nova, nothing written to Hevy.

Run by miles-hevy.timer every 15 minutes; the work and the reasons are in
src/hevy_progress.py and src/hevy_coach.py. Safe to run by hand: a workout is
only ever looked at once, and nothing reaches Hevy without his approval.

    python3 scripts/hevy_progress.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

import hevy_progress  # noqa: E402
from database import init_db  # noqa: E402

init_db()
for line in hevy_progress.run():
    print(line, flush=True)
