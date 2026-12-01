"""The miles-hevy timer's work: coach each new workout, write nothing to Hevy.

From Oct 1 2026 this raised the weight in his routines by itself when a
session earned it, and put a raise back when his phone's stale copy undid it.
On Nov 30 2026 he turned that off (piece C of
docs/work/pause-schedules-coach-contract.md, "Auto raise off"): the timer now
makes suggestions only, as cards in Nova, and nothing changes in Hevy until he
approves one. hevy_coach.py does the coaching and hevy_cards.py applies an
approved card.

Run by scripts/hevy_progress.py every 15 minutes. Each workout is looked at
once: hevy_progressions records it.
"""

import hevy_coach


def run(now=None):
    """One timer run. Returns a line per card made (and per waiting approved
    card applied), for the log. Never calls Hevy's PUT itself."""
    return hevy_coach.tick(now)
