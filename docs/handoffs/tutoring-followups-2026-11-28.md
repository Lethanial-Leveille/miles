# Tutoring follow ups handoff, 2026-11-28

Nothing here is merged, pushed or deployed. Schema stays 50, no migration.

## Branch heads (`feature/tutoring-phase4`, all three repos)

| Repo | Worktree | Branch HEAD | main at time of writing |
|------|----------|-------------|-------------------------|
| Backend (MILES) | `MILES-dev/worktrees/tutoring-phase4` | `9ce5746` | origin/main `2c2cfc4` |
| Mac (miles-evallo-mac) | `MILES-dev/worktrees/mac-tutoring-phase4` | `4db9a7e` | main `f6f78c0` (branch is 1 behind) |
| Nova (iOS) | `MILES-dev/worktrees/nova-tutoring-phase4` | `f02b766` | main `2ea6183` (branch is 0 behind) |

## Deploy plan

`docs/TUTORING_PHASE4_DEPLOY_PLAN.md` on the backend branch. The contract is `docs/TUTORING_PHASE4_CONTRACT.md` (revision 2) in the same place. Each stage that touches the Pi, launchd or the phone needs a separate go ahead.

## Main is free, one rebase needed

Main is free at `2c2cfc4` (bug batch A merged, nothing else holding it). The backend branch is 14 commits ahead of and 16 behind `origin/main`, so it needs one rebase onto `2c2cfc4` before deploy. Local `main` in the backend checkout is stale at `94ff9cf`; use `origin/main`. Rebase only when told to go, and re-run the suites and `acceptance/scenarios/followups.toml` after.

## Stage 3 needs the phone plugged in

Stage 3 (merge the Nova branch, build Debug from Xcode to the phone) and stage 4 (the push tap test, reading logs in Console.app) both need the phone connected to this Mac. Plug it in before starting either.

## Not yet verified

- The chat `Canceled` refusal scenario (`followup-canceled-from-chat-is-refused`) needs the real model and has never been run.
- Real Evallo Cancel confirm has never been run live.
- The push tap fix is untested on a phone.
