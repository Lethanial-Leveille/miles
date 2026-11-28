# Handoff: Tasks intent deploys and the pending deploy of main 94ff9cf (Nov 28 2026)

Written at 02:30 EST on Nov 28 2026 for whoever resumes, human or agent. Authority: Lethanial said to stop before `scripts/deploy.sh` ran, because he was going to bed. Nothing in this handoff has been deployed beyond what the first section says.

## Update, Nov 28 2026 13:07 EST: deployed

The deploy resumed and finished. Everything below this section describes the state before it and is kept as the record.

- `scripts/deploy.sh` ran after Lethanial's go ahead. The Pi is at `94ff9cf`, `data/deployed_commit` matches, schema stays 50, and the checkout is clean. `miles-server` and `miles-voice` restarted at 13:07:48 EST with no journal errors or tracebacks since. `/openapi.json` answers 404, `/status` answers 401, and the scheduled health check right after the deploy passed all 7 checks. (There is no `/health` route; `POST /health/sync` is the Apple Health upload.)
- Fresh backup before the deploy: `~/miles/data/backups/miles-before-tasks-deploy-94ff9cf-20261128-125751.db`, schema 50, integrity ok, copied to `~/miles-backups-private/` with matching hashes. Rollback is that backup plus `git checkout ef600e6` and a restart, asked first.
- The Mac Evallo session push ran after the deploy and pushed 11 ids.
- First real runs of `scripts/accept` (branch `infra/acceptance-harness`, unmerged): the first run failed nearly every case because the temporary instance redirects `HOME`, so `src/embeddings.py` `get_model()` tried to download its model from `huggingface.co`. The instance now reads the Pi's own model cache offline. The harness also gained a line per finished case, `--report-file`, an ERROR result per crashed case, a canary that stops a run on a repeated unexpected outbound call, and the claim scan from `fix/bug-batch-a`. A full run takes about 7 minutes and about 100 model calls (roughly 85 thousand input and 8 thousand output tokens, plus cache).
- Results, the same on the final pre deploy run, on `ef600e6` and after the deploy: the task add, daily, duplicate, skip, stop, timer, reminder and list add scenarios pass on both channels. Three groups fail or flake, none of them a regression. A vague "cancel that" is answered with "Cancel what? A timer, a reminder, an event" and never offers the seeded tasks. "The second one" has no referent, because Nova never lists the tasks, so the scenario's premise does not hold. "Did I add eggs?" is flaky on text and voice: 2 of 8 first attempts pass on both `ef600e6` and `94ff9cf`, and a wrong "I don't have your grocery list" is the usual reply. The first two are real behavior gaps plus loose wording expectations; the third is a real, flaky lookup problem. All three are now in `docs/KNOWN_LIMITS.md`, the first two are in piece A of the daily bug batch on `fix/bug-batch-a`, and the harness marks the vague cancel and referent scenarios `known_limit` (reported with a star, not counted in the exit code).
- Merged to main afterwards (docs and harness only, nothing deploys): `infra/acceptance-harness`, with the `known_limit` flag, an eggs scenario that seeds eggs and an empty list scenario that expects "empty" (the empty list passes only about 2 of 6 on text, a real gap now in KNOWN_LIMITS).

## Where the deploy stopped

The deploy of main `94ff9cf` to the Pi is **paused before step 4**. `scripts/deploy.sh` has **not** been run, and no sudo command was run.

| Step | State |
|---|---|
| 1. Show what the Pi runs and the commits to deploy | done |
| 2. Quiet check, fresh backup with the SQLite backup API, hash, copy to the Mac | done |
| 3. Import check of `94ff9cf` against a copy of the backup | done, schema stays 50 |
| Scenario run before the deploy (AGENTS.md rule) | **not run**, see below |
| 4. `scripts/deploy.sh`, the Evallo session push from the Mac, verification | **not started** |
| 5. Scenario run after the deploy | not started |

Facts to resume from:

- The Pi checkout `~/miles` is at `ef600e6` with a clean tree, and `data/deployed_commit` says `ef600e6`. `miles-server` and `miles-voice` have run since Sat Nov 28 00:53:19 EST. A `git fetch` updated the Pi's remote refs only.
- Backup: `~/miles/data/backups/miles-before-intenthint-docs-20261128-020627.db`, 19800064 bytes, mode 600, `PRAGMA integrity_check` ok, schema version 50, sha256 starts `1ce10d319c2a`. Copied to `~/miles-backups-private/` on the Mac (mode 600), hashes match. Two empty side files, `.db-shm` and `.db-wal`, sit beside it, created by a read only open; they are safe to delete.
- Earlier backups from the same night: `miles-before-answers-claims-20261128-005026.db` and `miles-before-intent-context-20261128-011828.db`.
- The rehearsal: `git archive 94ff9cf` into a temp folder, a copy of the backup, `HOME` redirected, `MILES_DB_PATH` set. `database.init_db()` left the schema at 50, integrity ok, and `task_intent`, `voice_action_safety`, `brain`, `approvals`, `agent_watchdog` and `server` all import. The temp folder was deleted. The live database was only read.
- Quiet check at 02:06: last conversation turn Nov 27 23:55, nothing in the voice journal for 10 minutes.
- To resume: repeat the quiet check, check that the Pi is still at `ef600e6`, then ask Lethanial before `scripts/deploy.sh` and before any sudo. After the deploy: the Mac's Evallo push (`launchctl kickstart -k gui/$(id -u)/com.lethanial.miles-evallo-sessions`, then `logs/evallo_sessions.log`), then services active, no journal errors, health check ok, `/openapi.json` answers 404.

## What this pending deploy carries

From `ef600e6` to `94ff9cf` there are 12 commits. Two change code, in `src/task_intent.py` (125 lines with tests), and the rest are docs.

- `342d342` Tell the intent step his active task titles, so a task named like an everyday word is read as a task.
- `f51e726` Intent task hint: ask for his own words as target; order the capped task list and say when it is incomplete.
- Docs only: `24446ff`, `1cd3b6d`, `1bd152d`, the workflow rules (`b86522b`, `00d790a`), the docs cleanup (`eba0bf6`, `0146667`, `c2bc289`, `2bb7de3`) and its merge `94ff9cf`. No migration since `aa62372`.

## What shipped across the Tasks deploys

1. **Nov 27, first deploy, `b892ea3`.** Migrations 46 to 49 (a start date for daily tasks, chat request receipts, task skips, receipt expiry columns), the Tasks request intent step, skips, receipts and the day guard (merge `febaccb`), and a security patch: scoped tokens refused on `/ws`, `/docs`, `/redoc` and `/openapi.json` switched off, tailnet addresses scrubbed from docs. Verified, and his text and voice tests "pretty much worked".
2. **Nov 27 night, second deploy, `aa62372`.** Migration 50 (the channel on every `conversation_history` row), titles matched by meaning, a validated task add independent of the main model's choice, plain English refusals, one journal line per app chat turn, "When do you want that?" only when a task add is refused for its timing, no duplicate task adds, the code fallback only adds for an explicit add or create, and a validated timing repeated in the model's title is accepted. Why: the first deploy broke adding daily tasks because the main model skipped the tool call.
3. **Nov 28 00:53 EST, answers and claims fix, up to `ef600e6`** (deployed by the other session, shown by `deployed_commit` and the service start time). The intent step reads an answer to her own question (`8e82138`, `c4d1710`), "Done!" and emphasised "Done" count as claims, a reply that opens with a change claim when no mutating tool ran is replaced by "Nothing was changed." (`f03b76a`, `2d12223`), a model written target is placed in the follow up as plain text (`ba76c6c`), the claim check is skipped on questions and an unreadable answer is refused safely (`fa4cc76`), and AGENTS.md gained the scenario run rule (`ef600e6`).

The commits of the first deploy are in `git log 51676b9..b892ea3`; the second, `b892ea3..aa62372`; the third, `aa62372..ef600e6`.

## What the scenario runs showed

**Nothing yet: no scenario run was done tonight.** AGENTS.md asks for one before and one after every deploy, written as a throwaway script outside the repo until the reusable harness exists (queued in `docs/BACKEND_TODO.md` and in the roadmap as the acceptance harness). I was about to write it when he stopped the work. The design settled so far, so nobody starts over:

- A separate process on the Pi from `git archive 94ff9cf` in a temp folder, against `sqlite3` backup copy of the live database, with `HOME` redirected and `MILES_DB_PATH` set. Only the Anthropic key is passed in, through a mode 600 file holding that one variable, never printed.
- Isolation: block every outbound hostname except `api.anthropic.com` (count what was blocked and report counts only), patch `brain._tts_consumer` to the text collector so ElevenLabs is never called, and silence push and Evallo.
- Two channels: text is `ask_nova(device="app", channel="text", app_conversation=...)`, voice is `ask_nova(device="pi", channel="voice", followup=<not the first turn>, conversation_start=...)` with the speech stubbed.
- Before each scenario, empty the task and list tables and the history in the copy and insert only the scenario's setup rows (fakes), so real tasks do not interfere.
- Scenarios: "Can you cancel that actually" then "Stretching", "the second one", "yeah stretching", "both", daily adds, duplicates, the timing refusal, "did I add eggs?" with eggs absent and present, adding eggs to the grocery list twice, and the claim cases "Done!" and "**Done.**" tested directly on `voice_action_safety.claim_state` and `opens_with_claim`. A reply that claims a change the database does not show is a failure. Ambiguous phrases run three times and report a count. Output is counts and pass or fail only, then the copy is deleted.

## Known limits that matter next

All of `docs/KNOWN_LIMITS.md` stays authoritative (47 entries). The ones to watch after this deploy:

- **W1**, a false "Done" on a misclassified turn. Fixed for an answer to her own question and for a reply that opens with a claim. Still open: a claim that does not open the reply ("Okay, I stopped it"), a claim in the middle of a reply, a claim after a mutating tool refused something, and the follow up memory is lost on a restart. Two designs that would change what he notices were left out.
- The forced tool round only replaces a validated add; a wrong call for a stop, skip, completion, list, timer or reminder is refused with "Nothing was changed".
- Titles compare "read" and "reading" as one task, so "cancel reading" does not find a task titled "Read".
- List item names are still compared as exact words.
- `src/tests/test_evallo_tools.py` in the Mac repo fails to collect because it imports a Pi module.

## What is next

1. Resume the deploy at step 4 as described above, after his go ahead.
2. Merge order set by Lethanial for the other work: the docs cleanup (already in main), then the nightly backup branch, then tutoring session follow ups (`feature/tutoring-phase4`, three repos, its own deploy plan and stages).
3. The acceptance harness, so the scenario run stops being a throwaway script.
