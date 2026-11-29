# Tutoring session follow ups: deploy and install plan (draft, nothing run)

Nothing here has been run. Every step that touches the Pi, the Mac's launchd jobs or the phone needs Lethanial's go ahead first, one stage at a time. The other terminal owns main and deploys, so the merges are coordinated with it, not done from this branch.

## What is being shipped

| Repo | Branch | HEAD | Tests |
|---|---|---|---|
| backend | `feature/tutoring-phase4` | `f771dfe` | 3062 passed, 6 skipped; harness unit tests 89 (1 skipped) |
| miles-evallo-mac | `feature/tutoring-phase4` | `4db9a7e` | 583 passed, 1 failed: `test_no_file_in_the_repo_advises_copying_the_login_or_token` also fails on Mac main since the backup pull merge (scp/rsync in its files), not from this phase. `test_evallo_tools.py` needs the Pi source on the path and passes that way (6 passed) |
| Nova | `feature/tutoring-phase4` | `f02b766` | route and decode checks pass, `xcodebuild` for the simulator succeeds |

No migration. Schema stays 50. No database restore is ever needed for rollback.

Before any push to a remote: the backend repo is public. The added lines of all three branches were scanned for real names, emails, tutor ids, tokens and 24 character ids: only the obvious fakes (Alex, Jordan, `primary.fake@example.com`, `0123...`) were found. Run the scan once more on the exact commits right before pushing.

## Review state, stated plainly

- Backend: Codex review loop ran (round 1 and verify). Three Blockers survived round two; I fixed them with tests (`c6f436d`) and added the claim limit (`0ac1156`). Those two commits were **not re reviewed**. A re review needs your approval.
- Mac and Nova: Claude reviewer loops (not Codex, to stay inside the one Codex review per phase). Mac's one Blocker (Canceled reachable from the chat tool) is fixed and tested (`81427fa`); Nova's loop fixer broke Skip and I corrected it (`2158cc3`). Both are not re reviewed.
- A focused Codex verification round ran on the post loop fixes and found six Blockers (an approval expiring while a dialog loads, the dialog button scoping, a wrong push title for an unconfirmed Cancel, a Yes that lost to a Skip worded as success, the waiting alert not re reading status, and a refusal age counted from the wrong moment). All six are fixed with tests in these commits. These latest fixes are **not re reviewed**.
- Open, accepted, written down: R1 (a few second window where a tap can overwrite your own mark), E1 (first name in approvals), and the notes in each repo's `docs/KNOWN_LIMITS.md`.
- Not tested live: the real Cancel confirm and the dialog button scoping. No session of yours was still Scheduled on Nov 28, so the dry run could not run. The first real Canceled tap is the first live run. It is verified by reading `CANCEL` back, and an unexpected dialog stops without pressing Cancel. **Suggestion: make your first live tap a Completed one.**
- Not tested on a phone: the push tap fix. See stage 4.

## Order and why

Pi first (the routes must exist), then the phone build (so a push can be answered), then the Mac code, and the new Mac job last (it is what creates pushes). Do not reverse stages 3 to 5: a push with no matching Nova build, or a tap with no Mac claim code, is the failure this order avoids.

### Stage 0: before anything

1. Confirm with the other terminal that its Tasks fix is deployed and main is quiet. Branch is rebased or merged on the new main, suites rerun.
2. Fresh Pi backup: `~/miles/data/backups/miles-before-tutoring-followups-<YYYYMMDD-HHMMSS>.db`, copy to `~/miles-backups-private/` on the Mac, compare sha256 prefixes.
3. Rehearse on a copy as for the last deploy (git archive to a temp dir, copy of the backup, `HOME` redirected, `MILES_DB_PATH` set, call `database.init_db()` and confirm it reports version 50, and run the new tests there).
4. Record the Pi's current commit (`aa62372` at the last deploy) for rollback.
5. Harness, before: on the Pi, against the currently deployed commit, `scripts/accept --commit <deployed sha> --scenarios acceptance/scenarios/tasks.toml` and the same with `--scenarios acceptance/scenarios/followups.toml`. Run followups.toml from the new branch's checkout (the scenario file and runner are new), with `--commit` set to the deployed sha. Expected before the deploy: the four route scenarios fail (the routes and kinds do not exist yet) and `followup-canceled-from-chat-is-refused` may fail too (the old tool still stages Canceled). Record the results as the baseline; this is not a blocker.

### Stage 1: Pi (needs your go ahead)

1. Merge `feature/tutoring-phase4` into main (the other terminal), push after your OK.
2. On the Pi: `cd ~/miles && ./scripts/deploy.sh` (you run sudo). Follow the permanent Evallo restart procedure in `docs/ROADMAP.md`.
3. Immediately kick the Mac's sessions push so the filter turns on (follow ups are refused while it is off): `launchctl kickstart -k gui/$(id -u)/com.lethanial.miles-evallo-sessions`, then check `logs/evallo_sessions.log`.
4. Verify read only over SSH: service up, journal clean, `/approvals/...` routes answer 401 without a login, `evallo_filter` outcome is `active`, schema 50.
5. Harness, after: `scripts/accept --commit f771dfe-or-the-merge-sha --scenarios acceptance/scenarios/tasks.toml` (nothing may regress against the baseline) and `--scenarios acceptance/scenarios/followups.toml`. All five scenarios must pass, including `followup-canceled-from-chat-is-refused`, which is the only one that uses the model and has never been run. The harness uses a copy of the live database, stubs every push and sends nothing to Evallo or the phone. If the chat scenario fails, stop and tell Lethanial before stage 2.

Rollback: on the Pi, `cd ~/miles && git reset --hard <recorded commit> && sudo systemctl restart miles-voice miles-server`, then the Mac sessions push (step 3). Not `./scripts/deploy.sh`: it runs `git pull --ff-only origin main` and would bring the new commit straight back. For a lasting rollback, revert on main and push first, then run `./scripts/deploy.sh`. Keep the database. Old code ignores the new approval kinds.

### Stage 2: Mac code (needs your go ahead)

1. Merge `feature/tutoring-phase4` into the Mac repo's main. Launchd runs the repo path, so the existing 30 second poll runs the new claim code on its next tick. No job is loaded or unloaded in this stage.
2. Read only check: `.venv-evallo/bin/python scripts/session_followups.py plan` (dry, prints candidates by first name). Today it should list none.

Rollback: `git revert` the merge. The poll goes back to texts only.

### Stage 3: phone build (needs your go ahead)

1. Merge the Nova branch, build Debug from Xcode to your phone (Debug uses the sandbox APNs host, as for the current build).
2. Open the app, log in, confirm Settings still sends a test push.

Rollback: install the previous build. It ignores the new pushes' buttons and the Pi routes stay harmless.

### Stage 4: the push tap bug, on the phone (you run it, I read the logs)

The fix was built from code reading; the phone has not been tested. With the new build:
1. Connect the phone to the Mac, open Console.app, select the phone, filter by the app's bundle id and category `push`.
2. Trigger an approval push (the 7 PM reminder draft does it nightly, or the first real follow up). Test each: app in the foreground, app in the background, app swiped away (cold launch), phone locked, and a lock screen button.
3. For each, the log should show received, route chosen, stored, consumed, presented. Send me the `push` lines (they hold no message text). If the request does not open, the line where it stops names the hop.

### Stage 5: load the follow up job (needs your go ahead, last)

1. Run `scripts/session_followups_load_job.sh` in the Mac repo. It mirrors `scripts/evallo_load_job.sh`: it refuses without a tutor pin, copies `launchd/com.lethanial.miles-session-followups.plist` to `~/Library/LaunchAgents` (mode 644), boots out an older loaded copy, and bootstraps the installed file. It has only been tested with a fake launchctl and a temp HOME, never against the real system.
2. Watch `logs/` for the first run, then the next session of yours that ends and is still Scheduled.

Rollback: `scripts/session_followups_unload_job.sh` (boots the job out and removes the installed plist).

## First real session checklist

- Push arrives 15 to 20 minutes after the end; the card shows first name, times, Completed, Canceled (emails family), Skip.
- Tap Completed. Nova opens that request and shows the result. Within about a minute the Mac notes "Marked ... Completed in Evallo", and Evallo shows it.
- If the Mac is asleep: one "waiting" push after 5 minutes; the tap expires 2 hours after the push.
- If you already marked it in Evallo: no push.

## What I need from you

1. Go or no go per stage, in order, starting with stage 0.
2. Whether to spend a re review on the unreviewed fixes (needs your approval for Codex).
3. The load and unload scripts for the new plist now exist (stage 5); they are unreviewed and need your go ahead to run.
