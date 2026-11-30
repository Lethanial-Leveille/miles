# Shared engineering instructions

This file is the shared engineering authority for Claude and Codex. [CLAUDE.md](CLAUDE.md) covers Claude coordination under these rules. Owner instructions, approved contracts and phase gates continue to apply.

## Start with the assignment

Check the task's scope, authorization, environment, branch, HEAD and working tree before editing. Use the [repo map](docs/REPO_MAP.md) to open only the relevant contract, implementation and tests. The area in a branch name (`infra/`, `feature/tasks-...`, and so on) tells you which section of [docs/REPO_MAP.md](docs/REPO_MAP.md) to read first, and you read it before touching code. Use [isolated development commands](docs/DEVELOPMENT.md) and the [session workflow](docs/SESSION_START.md) as needed. Source and tests describe current behavior. An approved contract governs intended behavior. Surface any relevant conflict before acting and correct stale descriptive docs within scope.

## Tiers

Pick the highest tier that applies and reassess if the scope changes.

| Tier | When it applies | What to do |
|---|---|---|
| Small | A UI fix or a clear bug | Add a test. Run the tests and the harness scenarios of the touched feature. Review your own change: no reviewer and no loop. |
| Medium | A new tool, screen or job | Write a five line plan. Run the tests, get one review round (Claude by default), then the harness. A verification round only if a Blocker came up. |
| Large | Migrations, texting people, changing Evallo, money, auth or secrets | Write a short contract and get Lethanial's approval, after a read only probe of real data where an outside system is involved. Get a review and its verification round (Codex by default), then the harness run on the approved explicit list (15 to 18 cases, see the budgets below). |

## The loop

1. Build with tests.
2. The reviewer rates each finding Blocker, Should fix or Note.
3. Fix every Blocker and every Should fix that has one obvious answer.
4. The same reviewer verifies only those fixes. Then stop. Large always has this round. Medium has it only when a Blocker came up, and `scripts/loop` skips it otherwise and says so in its report. Small does not use the loop.

Run it with `scripts/loop --tier medium|large` (see `scripts/loop --help`). It does steps 2 to 4 and prints the final report.

- Two review rounds at most. Anything still open goes in [docs/KNOWN_LIMITS.md](docs/KNOWN_LIMITS.md), unless it is a Blocker.
- **Reviewer.** `--reviewer claude` is a fresh Opus session that did not write the code: a new headless session with read only tools, started in a scratch copy. `--reviewer codex` is Codex on Astra High, read only. Without `--reviewer`, the tier picks: Claude for Small and Medium, Codex for Large. With neither flag the loop stops and asks. Opus is approved without asking for Large tier builds, for planning and contracts, and as the reviewer. Small and Medium builds stay on Sonnet. Any other Opus use still needs his approval.
- Either reviewer reads only the diff, the files it touches and the contract, never the whole repo. Neither deploys or touches production. The fixer is a separate Sonnet session, so the reviewer never reviews its own work.
- Before a Codex run, check usage with `python3 ~/.codex/usage.py` (the loop does this) and tell Lethanial if it is over its threshold. The Claude reviewer has no usage check.

## Workflow rules

Added by Lethanial on Nov 28 2026. They apply on top of the tiers and the loop.

1. **Who builds.** Large tier builds use Opus as the builder, and the contract for the hardest designs is written by Fable. Small and Medium builds use Sonnet. The fixer in `scripts/loop` stays a separate Sonnet session, and the reviewer never reviews its own work.
2. **Probe before the contract.** Anything that touches an outside system (Evallo, Google, iMessage, Cloudflare) runs a read only probe of real data before the contract is written, and the contract records what the probe found. No guessed data shapes. A builder works from the recorded shapes, not from assumptions.
3. **One repo per phase where possible.** Prefer phases that touch one repo. Work that spans the backend, the Mac and Nova is split into separately shippable pieces wherever it can be, each with its own contract section, tests and rollback.
4. **Review finds design flaws, the harness proves behavior.** The reviewer's job is design flaws. The acceptance harness's job is proving behavior. After the single verification round, the remaining non Blocker findings go to [docs/KNOWN_LIMITS.md](docs/KNOWN_LIMITS.md), and the safeguards are approvals, expiry, backups and rollback, not more review rounds.

## What counts as a Blocker

A finding is a Blocker only if it can realistically happen in his real life and would do one of these:

- lose data
- contact a real person wrongly
- change Evallo wrongly
- spend money
- say something false

Everything else is Should fix or Note.

## When to ask Lethanial

Ask only when:

- two valid fixes change behavior he would notice
- the scope grows past the plan
- a Blocker survives round two

Otherwise decide, record the reason and keep going.

## Limits

- At most two feature branches are open at once.
- Do not add new workflow documents unless he asks.
- The final report has five parts: built, found, fixed, deferred, questions for him.

## Real model scenario run, before and after every deploy

Every deploy plan includes an automated run of the real model scenarios, once before the deploy (on the new code) and once after it (a 3 case smoke). The agent runs it, not the owner. It starts a temporary second instance of the code on the Pi against a fresh copy of the live database, sends the scenario list through the text path (the voice path only when the change touches it), and reports pass or fail per scenario. The text is injected where speech recognition hands off, with ElevenLabs stubbed, so it uses Claude but not speech output. A reply that claims a change the database does not show is a failure. Then it deletes the copy and stops the instance. The live database, the live services and the live checkout are never touched (the smoke only reads the live checkout's git state and the live schema version).

The owner's own test list contains only subjective or hardware checks: how the voice sounds and feels, the mic, the speaker, the phone. Never ask him to type scenario phrases by hand. The reusable harness is `scripts/accept` (see [docs/BACKEND_TODO.md](docs/BACKEND_TODO.md#real-model-scenario-harness-built-nov-28-2026-first-pi-run-awaiting-approval)); its scenarios live in `acceptance/scenarios/`. Add a scenario there whenever a fix changes what Nova says or does to the task tables.

**Budgets.** Every model call the instance makes goes through a local metering proxy that holds the harness key (`~/.config/miles/accept.key`) and refuses any call whose worst case would pass the amount approved for the run (its plan's estimate), the phase's remaining budget less the smoke hold, or the weekly cap. A call that comes back without usage is charged its worst case. A run that stops on its approved amount exits 3 and lists the cases that did not run. Only the run's own instance can use the proxy: each run has a random key the proxy checks. One plan approves one run: a second `--run-plan` with the same hash is refused ("That plan was already run; make a new plan"). A phase's budget comes from the tier of its approved contract (`--contract docs/work/<file>.md`): Small $0.30, Medium $0.30, Large $0.50, fixed, never raised on the command line. On top of that sits a $2.00 weekly cap across all phases in any rolling 7 days. Prices are list prices (`acceptance/prices.toml`); a model with no price is refused. Spending is kept in a locked ledger (`--ledger-init` once, `--ledger` to read it). Each phase also holds back the smoke's estimate, so pre-deploy runs cannot use up what the smoke needs.

**Approval.** A run is always bound to a plan: `scripts/accept --plan --contract <file> --commit <sha> --only <ids>` (or `--cases FILE`) calls no model and prints a plan hash, the cases, the estimate and what remains. The owner approves the plan by its hash and estimate, and the agent then runs `scripts/accept --run-plan <hash>`, which refuses if the commit, the cases, a scenario file or the contract changed. Never run without an approved plan.

**Channel and reruns.** Text by default. Use `--channel voice` or `both` only when the change touches the voice path (under `both` each case counts twice toward the size rule). No reruns unless `--rerun-failures` is given, and the proxy cap still applies.

**The list.** Explicit, never "everything": 10 to 12 cases for Small and Medium, 15 to 18 for Large, unknown ids, duplicates and known limit ids refused, and `--size-ok` allows an exception. Every list includes the 3 smoke cases in `acceptance/smoke.txt` (one task add, one list read, one track check), so the smoke can be compared with the run before it. `core.toml` remains the pool the regression cases come from.

- **During the work:** run the touched feature's scenarios with a small explicit plan, and add a scenario to that feature's file with every fix that changes what Nova says or does.
- **Before a deploy:** plan and run the explicit list (touched feature's scenarios plus the 3 smoke cases, plus the regression cases the change could affect) on the new code. There is no full suite run before a Large deploy: the budget decides how much runs.
- **After a deploy:** `scripts/accept --plan --smoke --contract <file> --commit <sha>`, then the approved `--run-plan`. It is allowed only when the live checkout `~/miles` is clean and its tree equals the tree of a commit with a passed run in the same phase (for a batched deploy, the merged run's phase), and the live schema equals that commit's newest migration. Otherwise the approved full list runs again. An identical tree gets the smoke, with or without a migration. The smoke is compared with the same 3 cases from the run before.
- **A run on old code for comparison (a baseline):** use `--baseline`, so only the new or changed scenarios run. It is refused when the old code's newest migration is below the live schema ("Old code can't run on the newer schema.").
- **Reports** end every run: the plan hash, "this run: $X at list prices" with calls and tokens per model (and a note when calls without usage were charged their worst case), the phase's spend and what is left (with the smoke hold), and the week's total. Exit codes: 0 every case ran and passed, 1 it finished with failures, 2 refused and nothing started, 3 stopped mid-run (budget, cap, unknown model, crash cleanup) with the cases that did not run listed. A stopped run is never a passed run.
- **Isolation.** The instance starts with an empty environment plus a short allowlist (`acceptance/instance_allowlist.py`) and a dummy key, so no real key or `.env` setting reaches it, and the copy migration runs in a child process on the copy only. `--env-file` no longer exists.
- A scenario enters `core.toml` only when it guards something every deploy must keep and has passed every run for a week. A recorded gap (`known_limit`) never goes in it.

## Deploys and roles

- **Batch the small ones.** Small and Medium fixes wait and ship together, at most one deploy a day, unless something is urgent: production is broken, or he says so. A Large change deploys on its own, with its own plan. Every deploy keeps the rules above: a fresh backup, a rollback, the harness runs, and his approval before `scripts/deploy.sh`. Before a batched deploy, one approved run on the merged tree: `scripts/accept --plan --merged --contract <file> --contract <file> --commit <merged sha> ...`. The phase is the largest tier among those contracts and the ledger records which phases it covers. After the deploy, the smoke uses the same `--merged` and `--contract` list.
- **One release terminal owns `main`.** It merges, writes the deploy plan, runs the harness before and after, and deploys once he approves. **Feature terminals** build on their own branches in their own worktrees, keep the tests green and hand the branch over with a short handoff note ([handoff workflow](docs/SESSION_START.md)). They never push to `main`, merge or deploy.

## Reviewer selection (until Dec 27 2026)

Default to the Claude reviewer for all tiers. Use Codex only when the tier is Large and its 5-hour window is at or below 80 percent. If the Codex window is above 80 percent on a Large task, use the Claude reviewer and do not stop to wait for the reset. Added Nov 27 2026, expires Dec 27 2026 — revert to the normal Codex / Claude split after that date.

## Switching agents

Either agent can pick up an approved assignment. Use the [continuation procedure](docs/SESSION_START.md) and the existing contract, branch, handoff and test evidence. Keep one active writer per worktree. A change of agent carries forward all approved scope, holds and permission limits.

## Choose the environment

- Prefer a supported cloud session for portable backend work, research, planning and synthetic tests when the correct revision and isolated tooling are available.
- Prefer Mac CLI for Xcode, unpublished local work and authorized private offline diagnostics. For private diagnostics, have the owner run local scripts on approved data outside the repository and cloud sync. Give the agent only owner reviewed, sanitized results.
- Live Pi diagnostics and production deployment each require separate owner authorization. Diagnostic authority is bounded by the approved time, actions and resources. Use existing observations where possible. Service, hardware, gain or configuration changes and acquisition of occupied devices require explicit authority.
- If the current environment is unsuitable, explain the specific limitation, recommend the appropriate environment and complete any safe independent work before handing off.

## Production and scope

- The Pi services, Cloudflare tunnel and `~/miles/data/miles.db` are production. Keep ordinary work isolated. Do not touch running services, live data, or production settings without explicit owner authority and role permission. The tunnel is dashboard managed. Leave `~/.cloudflared/config.yml` alone.
- Before any deployment or migration against real data, warn the owner, take a fresh backup at `~/miles/data/backups/miles-before-<what>-<YYYYMMDD-HHMMSS>.db` and prepare rollback. Never restart the voice service during a conversation. Follow the [permanent Evallo restart procedure](docs/ROADMAP.md#evallo-rules-permanent) in every deploy plan that restarts the Pi.
- After a deploy that restarts `miles-server`, wait for `Embedding model ready.` in its journal, then send one throwaway app question (a plain one, such as the weather) before he uses the app, so a failed or unfinished warm-up costs that turn and not his. See [Deploy step: the server warms its embedding model](docs/INFRASTRUCTURE.md#deploy-step-the-server-warms-its-embedding-model).
- When a deploy changes `src/nightly_backup.py`, refresh the Mac's pinned verifier in the same deploy plan, before the next 04:40 pull: copy the deployed file to `~/.config/miles-evallo/nightly_backup.py` (mode 600), set `sha256` in `~/.config/miles-evallo/backup_verifier.json` to its hash, then run one manual pull with the launch agent's interpreter, `~/PersonalProjects/miles-evallo-mac/.venv-evallo/bin/python -I scripts/backup_pull.py` (not the system `python3`, which has no `httpx`), and expect `<name> verified` or `already verified`. A stale pin makes the pull fail with "pull configuration invalid". See [Deploy step: the Mac's nightly backup verifier pin](docs/INFRASTRUCTURE.md#deploy-step-the-macs-nightly-backup-verifier-pin).
- Codex never deploys, accesses production or starts another Codex run. Push only with explicit authority. Use normal Git hooks and guards. Report a guard failure and follow the authorized workflow.
- The owner grants standing authorization for routine local Git branch creation, staging and commits within approved development assignments. Check the branch and working tree, and stage only intended paths. If the sandbox blocks an authorized operation, request approval for that exact Git command. Keep Git hooks and guards active. This authorization is limited to the approved development branch and excludes pushes, changes to `main`, history rewrites, and broader filesystem or network access.
- Work on the authorized branch or worktree. Keep changes within scope. Nova is a separate repository and requires separate scope. Follow the [approved roadmap](docs/ROADMAP.md) and amendments one phase at a time, with a real use checkpoint between phases. Complete the roadmap security audit before the errand worker uses any real account or runs unattended. Leave the owner's resume untouched.

## Secrets and private data

- Never print, echo, log or display secrets in command output, logs, replies, files or Git. This includes tokens, API keys, passwords, JWTs, cookies, private keys, environment values, Keychain items and browser session state. Debug with names of headers or keys, booleans, counts, lengths or short hashes. Never write probes that print values or circumvent a secret guard.
- Pass secrets through stdin, a pipe or a mode 600 file. Keep secrets out of arguments and shell history. Where a Pi key file is explicitly authorized, use `~/.miles-keys/` and report only its path and key ID. If a secret is exposed, immediately identify the destination without repeating the value and recommend rotation.
- This repository is public. Never commit secrets, real people’s names, emails, calendar or tutor IDs, private datasets, real databases, recordings, voiceprints, enrollment data, model weights, wake models, compiled Whisper binaries, build artifacts, tunnel credentials or Google and Oura OAuth files. Use obvious fakes such as Alex, Jordan and `primary.fake@example.com`. Keep real mappings, credentials, raw diagnostic evidence and browser state out of Git, agent handoffs and automatic export.
- Real calendar roles live in untracked, mode 600 `data/calendar_roles.json`, selected through `MILES_CALENDAR_ROLES_FILE` in `src/config.py`. Tests select a missing file to avoid real identifiers. Check `git status` before staging and stage specific paths. Before an authorized push, check visibility and scan added lines, messages, paths and branch names for private identifiers and credentials. Report the scan in the deploy plan when applicable.

## UF and Evallo

- Never store, type or ask for the owner's UF password or bypass Duo or MFA. A 401, `invalid_grant` or a redirect to UF login or Duo stops the job immediately without retries. Mark it as needing login and let the owner log in.
- Keep Evallo two way sync on. Never delete, move or edit an event with `evalloEvent`, `evalloSessionId` or `orgId` through any code, script or agent. The calendar write boundary must refuse it before calling Google and have a regression test.
- Use the Mac verified session set and the [permanent Evallo rules](docs/ROADMAP.md#evallo-rules-permanent) for ownership, stale and out of window fallback, and availability flags. Keep the last verified set when stale. The fallback requires the owner's full name in the tutor position. A first name alone is insufficient. Keep unresolved availability conservative and respect the rules for transparent or declined events.
- The Evallo token stays on the Mac. Only verified session IDs and their date range go to the Pi. The one exception is session follow ups (E1): the approval payload and push text also carry the student's first name and the session start and end, because the phone must say whose session. No last name, email, family details, tutor id or token. The existing temporary mode 600 `~/miles/data/evallo_state.json` on the Pi supports `set_session_status`, the nightly canary and the morning login check. Never print it, copy it again or add readers. See the [retirement plan](docs/ROADMAP.md#login-failsafe-and-the-evallo-token).

## Shared contracts and verification

The backend owns shared API contracts. Obtain owner approval for changes and check the relevant roadmap amendments. Keep Nova copies paired with the intended backend revision using the [contract sync instructions](docs/REPO_MAP.md#shared-api-contracts).

Explain the purpose of code changes and new concepts briefly before building. Keep changes small and logical, favor flat Python, explain the reasons behind code decisions in comments, and keep refactoring within scope. Avoid introducing APScheduler without revisiting the decision. For feature behavior that needs human or hardware validation, use [the testing ladder](docs/TESTING.md) for examples, scripted checks and owner validation. Spell numbers as words in Nova's spoken responses. Use the owner's preferred name by default and reserve the nickname for rare moments of genuine success. Use hyphen free owner facing prose.

Keep relevant topic docs in sync with affected behavior. Update the public README in the same commit when a feature, stack, hardware, endpoint or headline measurement changes.
