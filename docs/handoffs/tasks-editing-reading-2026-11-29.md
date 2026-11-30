# Handoff: task editing and tracks, Nov 29 2026

Branch `feature/tasks-editing-reading` in the backend (rebased on main
`44d3704`, tutoring follow ups live, schema 51) and in Nova (rebased on Nova
main `f02b766`). Contract: `docs/work/tasks-editing-reading-contract.md`.
Nothing is pushed, merged or deployed. Deploy waits for the owner's OK.

## Order with SEC5 (owner decision, one time exception)

This branch deploys **before** SEC5. Its migrations are 052
(`task_weekdays_and_changes`) and 053 (`tracks`).

SEC5 (`infra/sec5-tokens`) must, before it deploys:

1. Rebase onto main after this branch is merged.
2. Renumber `_migration_052_auth_sessions` to `_migration_054_auth_sessions`
   and register it as `(54, ...)` after `(53, _migration_053_tracks)`. If it
   kept 052, a Pi already at 053 would never run it, because the runner only
   applies versions above the recorded one.
3. In `src/tests/test_task_skips.py`, add `"auth_sessions"` to the expected
   set of new tables in `test_048_at_47_keeps_every_seeded_row_and_adds_only_the_table`,
   which on this branch reads `{"task_skips", "task_changes", "request_keys",
   "tracks", "books", "book_categories", "book_chapters", "bible_order",
   "track_log", "seed_runs"}`.
4. Check any other test that pins the last migration number. For example,
   `test_task_editing.py` and `test_tracks.py` assert `[52, 53]` and `(53, ...)`
   as the newest entries, so they need 54 added after them.

## How the rebase onto 44d3704 was resolved

- `src/database.py` `add_task`: main added `conn=` (join the caller's
  transaction). This branch added `weekdays=` and `log=` and writes a change
  row. Both are kept: with `conn` the insert and its change row join the
  caller's transaction and are not committed here.
- `scripts/tests/test_acceptance.py`: the scenario file set holds both
  `followups.toml` (main) and `tracks.toml` (this branch).
- `src/tests/test_followups_approvals.py`: the follow ups test pinned schema
  51. It now checks that the schema is the latest migration and that no
  migration is named for follow ups, which keeps its meaning.

## Real model scenario runs

The harness empties tables in its database copy before the instance starts,
and only the instance migrates. On a migration branch, point `--live-db` at a
copy of the live database that has already been migrated with this branch's
`database.init_db()`. Run from a scratch clone on the Pi, never from
`~/miles`. The owner capped real model runs on this branch: see the deploy
plan.

## Seed

`scripts/seed_tracks.py --file <private seed>` runs once after the
migrations. The seed file is private, lives in the private repo, is copied to
the Pi with mode 600 for the run, and is deleted after. A second run writes
nothing. `--pause` and `--resume` are the rollback step for the seeded and
weekday tasks.
