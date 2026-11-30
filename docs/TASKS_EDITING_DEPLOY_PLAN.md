# Task editing and tracks: deploy plan (draft, nothing run)

Every stage that touches GitHub, the Pi or the phone needs the owner's go
ahead. Do not start until his 7 PM tutoring push test is finished.

## What ships

| Repo | Branch | Head | Checks |
|---|---|---|---|
| Backend | `feature/tasks-editing-reading` | `32f5db7` on main `68fa5f3` | 3607 passed, harness 175 passed |
| Nova | `feature/tasks-editing-reading` | `bdf386e` on Nova main `f02b766` | both swiftc check sets pass, iOS build succeeds |
| Mac | none | none | none |

Migrations 052 (`task_weekdays_and_changes`) and 053 (`tracks`) are both
additive. The Pi is at `44d3704` with schema 51. SEC5 deploys after this,
with its migration renumbered to 054 (see
`docs/handoffs/tasks-editing-reading-2026-11-29.md`).

Rehearsed on a fresh copy of the live database (Nov 29, after the last fix):
- schema 51 → 53, task count unchanged, integrity ok;
- the seed adds everything once and nothing on a second run;
- `--pause` and `--resume` restore every task they touched.

## Reviews

- Codex (Astra High) review loop: 10 Blockers, 13 Should fix. Six Blockers
  survived its verification, plus one a fix introduced.
- An Opus fix round followed, with a fresh Claude verification of only those
  fixes (owner's decision): all resolved or reduced to a residual that is not
  a Blocker. No new Blocker.
- Accepted and recorded in `docs/KNOWN_LIMITS.md`: F8 residual, F17
  residual, F11, F14, F16, N2, N3.

## Stage 0: before (no production change)

1. Owner confirms the 7 PM push test is done.
2. Optional, needs his OK: one real model run on the final code, the same
   selection as step 3 (text, no retries, 21 cases, about 65 calls, about
   $0.45, `--max-cost 1`). It runs from the scratch clone on the Pi against a
   migrated copy of the live database. The code changed after step 3 (two
   fix rounds), so this is the only real model check of it before it is live.

## Stage 1: backup (Pi, read only for the live data)

1. `sqlite3` backup API copy of `~/miles/data/miles.db` to
   `~/miles/data/backups/miles-before-tasks-editing-<ts>.db`.
2. Copy it to the Mac's private backup folder and compare sha256 prefixes.
3. Record the file name and hash here.

## Stage 2: merge and push (needs his OK)

1. Squash merge the backend branch into `main` as one commit, with a neutral
   message and no attribution line. The branch history has three lines that
   name a private location, removed in its last commit; a squash keeps them
   out of the public history.
2. Before pushing, scan the commit (added lines, message, file paths) for
   names, emails, ids, tokens and the private seed contents. The repo is public.
3. `git push origin main`.

## Stage 3: Pi deploy (he runs it, sudo)

1. `cd ~/miles && ./scripts/deploy.sh` (press q at the git log pager).
   The services migrate the database at start.
2. Check:
   - the journal shows "Applied migration 52" and "Applied migration 53";
   - the schema is 53;
   - both services are active.
3. Mac Evallo push: `launchctl kickstart -k gui/$(id -u)/com.lethanial.miles-evallo-sessions`,
   then check `logs/evallo_sessions.log`.

## Stage 4: seed (Pi)

1. Copy the private seed file to `/tmp` on the Pi, mode 600.
2. `cd ~/miles && python3 scripts/seed_tracks.py --file /tmp/<seed> --dry-run`,
   then the same without `--dry-run`.
3. Run it once more and expect "Already seeded".
4. Delete the file.
5. Read only check of today's list (titles only).

## Stage 5: real model check after the deploy (needs his OK)

The deploy carries a migration, so per AGENTS.md this is the same selection
as stage 0: about 65 calls, about $0.45. It uses a copy of the live
database, never the live one.

## Stage 6: phone (needs his OK; phone unlocked, on the Mac's network)

1. Build the Nova branch as Debug and install it with `xcrun devicectl device install app`.
   Not TestFlight: the TestFlight build is old.
2. He opens Nova once, so the build registers for push.
3. After his checks pass, merge the Nova branch into Nova main and push.

## His checks (voice and phone only)

- By voice:
  - "what's on my list";
  - "add a test task every Sunday", then "undo that";
  - "rename test task to practice task", then "remove practice task";
  - "what chapter am I on".
- How the replies sound: no silence, nothing false.
- On the phone, Tasks tab:
  - tap a title to edit it;
  - swipe right to complete and use Undo on the toast;
  - swipe left to delete;
  - the repeat badge on a weekly row;
  - the link buttons open YouTube and Apple Podcasts;
  - a track row has no delete.
- Reading tracks:
  - Proverbs shows today's day of the month;
  - the Bible task reads Acts 1;
  - the main book task reads chapter 1.

## Rollback

- **Backend**, in this order:
  1. `python3 scripts/seed_tracks.py --pause`, so old code does not show
     weekly and track tasks every day.
  2. `cd ~/miles && git reset --hard 44d3704`, then
     `sudo systemctl restart miles-voice miles-server`. Do not use
     `deploy.sh`, which would pull main again.
  3. Push a revert of the squash commit to `main`, so a later deploy does not
     bring it back.

  The schema stays at 053. It is additive and old code ignores it.
- **Data:** restore the stage 1 backup only for real data damage. It loses
  every write made after the backup.
- **Phone:** reinstall Nova `f02b766` with `devicectl`.
- **Undo the seed alone:** `--pause` hides it. Removing it entirely means
  restoring the backup.

## Cleanup after

Remove `~/accept-tasks-editing` and any `/tmp` database copies on the Pi, and
the bundles in the session scratchpad.
