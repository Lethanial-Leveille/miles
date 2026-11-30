# Harness budgets: contract (revision 2, draft)

Medium tier. Branch `infra/harness-budget`, off main `aaea6d2`. It touches
`scripts/accept`, `acceptance/`, `AGENTS.md` and `docs/BACKEND_TODO.md` only.
No migration and no app code.

Revision 2 answers the Claude review of revision 1: 9 Blockers, 12 Should
fix and 7 Notes. Answers are marked [R].

## Plan (five lines)

1. Put every model call the test instance makes through a local metering
   proxy. The proxy holds the harness key and enforces the budget on each
   call.
2. Keep budgets in a locked SQLite ledger, with phases taken from approved
   contracts and a weekly cap on top.
3. Bind each run to a plan file whose hash the owner approves. The defaults
   are text only, no reruns, and an explicit list.
4. Run the 3-case post-deploy smoke only when the live checkout matches what
   was tested.
5. Isolate the instance and the copy migration from live keys, settings and
   data. Rewrite AGENTS.md and test every rule offline.

## The metering proxy [R]

- **What it is.** `acceptance/meter.py` is a small HTTP proxy on 127.0.0.1,
  started by the harness for each run and stopped with it.
- **How calls reach it.** The instance gets `ANTHROPIC_BASE_URL` pointing at
  the proxy and a per-run random `ANTHROPIC_API_KEY` (`sk-ant-harness-<64 hex>`,
  never printed); the proxy answers 401 to any other key (review F16). The
  proxy strips the incoming key and adds the harness key, read from
  `~/.config/miles/accept.key`. So the instance never has a real key, and
  every call it makes is metered, whatever part of the app makes it:
  classifiers, background jobs, retries.
- **Before forwarding a call:**
  - The proxy reads `model` and `max_tokens` from the request.
  - If the model has no price in `acceptance/prices.toml`, it refuses with
    HTTP 400, writes nothing upstream, and the run stops.
  - It computes the worst case: the input tokens counted by length (bytes ÷
    3, rounded up) at the input price, plus `max_tokens` at the output price.
  - If spent plus that worst case would pass the cap, it refuses with HTTP
    400 and the run stops with `budget`.
- **After the response,** it adds the real cost from `usage`: input, output,
  cache read and cache write, each at its price. For streams it reads the
  final `message_delta` usage. A response without usage (an error, timeout,
  interrupted stream, 429 or 529) is charged its worst case, and the run's
  report is marked "includes worst case charges for N calls without usage".
- **Retries.** The SDK in the instance is set to `max_retries=0` by an env
  variable the app already respects. If it doesn't, each retry still passes
  through the proxy and is counted.
- **Money** is integer microdollars everywhere. Prices are list prices, and
  reports say "at list prices".

## The ledger [R]

- **Where.** `~/.local/state/miles/accept-ledger.db`, SQLite, with the file
  at mode 600 and the folder at 700.
- **Locking and writes.** Every write is one `BEGIN IMMEDIATE` transaction,
  so two runs can't both spend the same remainder.
- **Setup.** `--ledger-init` creates it once. A missing, unreadable or
  locked ledger, or one with a bad schema, means the run is refused. A
  missing ledger is never treated as an empty one.
- **Tables:**
  - `phases (name, contract_path, contract_sha, tier, budget_micro,
    created_at)`;
  - `runs (id, phase, plan_hash, commit, tree, channel, started_at,
    ended_at, state CHECK IN ('open','finished','stopped','crashed'),
    estimate_micro, spent_micro, cases_total, cases_run, passed INTEGER)`;
  - `calls (run_id, at, model, cost_micro, had_usage)`.
- **During a run.** A run's row is written before the proxy starts, with
  `state='open'`. Every call is added as it happens.
- **Crashed runs.** An open row whose process is gone (the PID is recorded)
  becomes `crashed` and counts as the larger of its estimate and what it
  spent.
- **Remaining** for a phase is its budget minus the sum of what every run in
  that phase counts.

## Phases come from approved contracts [R]

- **Naming the phase.** A run names its phase with `--contract
  docs/work/<file>.md`, a path in the tested commit.
- **The tier** is read from that file's first 10 lines: "Small tier",
  "Medium tier" or "Large tier". It must be exactly one of these, or the run
  is refused.
- **The phase name** is the contract's file name.
- **The budget is fixed by tier:**

  | Tier | Budget per phase |
  |---|---|
  | Small | $0.30 |
  | Medium | $0.30 |
  | Large | $0.50 |

  The command line can't raise it.
- **The first run** of a phase records the contract path and the file's sha.
  Later runs with a different tier for the same phase name are refused.
- **The weekly cap.** $2.00 across all phases in any rolling 7 days. A run
  that would pass it is refused. The console spend limit on the harness key's
  workspace is the last backstop, and it's set by the owner.

## Plans and approval [R]

- **Writing a plan.** `--plan` takes `--contract`, `--commit`, `--channel`
  and the case list. It calls no model, copies no database and starts nothing.
- **What it prints:**
  - the case ids;
  - turns per case;
  - the estimate per case and in total;
  - what remains in the phase and in the week;
  - the amount held back for the smoke.
- **The plan file** is written to `~/.local/state/miles/plans/<hash>.json`,
  and the plan's short sha256 hash is printed.
- **Running it.** `--run-plan <hash>` runs exactly that plan. It's refused if
  the file is missing, or if anything changed: the commit, the channel, the
  cases, the scenario file contents (by hash), or the contract sha. The owner
  approves a plan by its hash and estimate. The report shows that hash.
- **The estimate, per case.** Turns times calls per turn, times cost per
  call:
  - Calls per turn are 2.3 for text and 3.2 for voice. These are the Nov 29
    2026 rates (2.03 overall) rounded up.
  - Cost per call is the 90th percentile of finished runs' costs, per model,
    over the last 30 finished runs across all phases. With fewer than 10
    runs, $0.0075.
  - A rerun-eligible case is counted twice.
  - The total is rounded up to the cent.
- **Refusals.** A plan whose estimate is more than what remains, after
  holding back the smoke amount, is refused at `--plan` and again at run time.

## Defaults and the case list [R]

- **Channel.** `--channel` defaults to `text`. `voice` or `both` must be
  given explicitly. Under `both`, each case counts twice toward the size
  rule.
- **Reruns.** None, unless `--rerun-failures` is given. It allows at most
  one rerun per failed case, and the proxy cap still applies.
- **The list.** `--only` or `--cases FILE`, but not both.
  - Unknown ids, duplicate ids, and known-limit ids are refused (a
    known-limit id is allowed only with `--include-known-limits`).
  - The size is 10 to 12 cases for Small and Medium, and 15 to 18 for Large,
    with the 3 smoke cases included. Outside that range the run asks for
    `--size-ok`.
- **The smoke cases.** Every pre-deploy list must contain the 3 smoke cases,
  so the smoke can be compared before and after.
- **Unchanged.** `--baseline` stays as it is. On old code whose newest
  migration is below the live schema, it's refused: "Old code can't run on the
  newer schema."

## The post-deploy smoke [R]

- **The cases.** `acceptance/smoke.txt` names exactly 3 ids: one task add,
  one list read, one track check. Any other count is refused. These 3 are
  exempt from the size rule.
- **The checks.** `--smoke` reads the live checkout `~/miles` read only:
  - `HEAD`, which must be clean (`git status --porcelain` empty);
  - its tree;
  - the live database's schema version.

  It's allowed only when that tree equals the tree of a commit with a
  **passed** run in the same phase, and the live schema equals that commit's
  newest migration. A passed run is `finished`, not stopped, with every case
  run and every case passed.
- **Refusals.** Otherwise it's refused: "The deployed code differs from what
  was tested. Run an approved full list instead." The smoke runs through a
  plan and an approval like any run.
- **The held-back amount.** Each phase holds back the smoke's estimate, so
  pre-deploy runs can't use up what the smoke needs. That amount is released
  once the smoke has run.
- **Migrations.** This replaces "a deploy with a migration reruns the full
  selection". The owner's rule: an identical tree gets the smoke, migration
  or not. The schema check above covers a migration that failed to apply.

## Isolating the instance and the copy [R]

- **The instance's environment.** It starts with an empty environment plus
  an allowlist in `acceptance/instance_allowlist.py`:
  - `PATH`, `LANG`, `TZ`, `PYTHONUSERBASE`;
  - `MILES_DB_PATH` (the copy);
  - the existing stub switches;
  - `ANTHROPIC_BASE_URL`, the proxy;
  - the dummy key.

  `HOME` and the working directory are inside the run's temp folder, so no
  `.env` can be found by searching parent folders.
- **No env file.** `--env-file` is removed. The instance gets no setting
  from `~/miles/.env`.
- **Settings it needs.** Any setting the instance needs that isn't on the
  allowlist is added to the allowlist in code, by name, with a fake or stub
  value. Real ElevenLabs, calendar, messaging and push credentials never reach
  it: the existing stubs replace them, and a test fails if any env name
  matching `KEY|TOKEN|SECRET|PASSWORD` reaches the instance with a non-dummy
  value.
- **Migrating the copy.** When the tested commit's newest migration is above
  the copy's schema:
  - the copy is migrated by a child process running that commit's
    `database.init_db()`, with the same empty, allowlisted environment and
    `MILES_DB_PATH` set to the copy;
  - before calling it, the harness checks that the copy's real path is inside
    the run's temp folder and is not the live file's real path;
  - after it, the copy's schema must equal the commit's newest migration;
  - otherwise the run is refused, and the copy is deleted.

  The live database is opened only with `mode=ro`, once, for the copy.

## Exit codes [R]

| Code | Meaning |
|---|---|
| 0 | Every case ran and passed |
| 1 | It finished with failures |
| 2 | Refused, nothing started |
| 3 | Stopped mid-run (budget, cap, unknown model or crash cleanup), with the cases that didn't run listed |

A stopped run is never a passed run.

## Owner decisions after review (Nov 29 2026)

- **One run per approval.** A plan is consumed when its run starts, and a
  crashed start counts. Running it again needs a new plan and a new approval.
- **The run cap is the approved estimate.** The proxy refuses any call whose
  worst case would pass the amount he approved for that run. A full run is
  also never above the phase's remaining budget minus the smoke hold. A run
  stopped on its approved amount exits 3 and lists the cases it didn't run.
- **Batched deploys.** `--plan --merged` with several `--contract` makes one
  run on the merged tree, in the largest tier among them. The post-deploy
  smoke is allowed against that run, as long as it passed.

## Reports

Every run ends with:
- the plan hash;
- "this run: $X at list prices", plus calls and tokens per model, and the
  worst-case note when any call had no usage;
- "phase <name>: $Y of $B spent, $R left (smoke hold $H)";
- "week: $W of $2.00".

`--ledger` prints every phase and week total, and calls no model.

## Refusals

All exit 2, and each prints its reason:
- no contract, an unreadable contract, or a tier that can't be read;
- a tier mismatch;
- a ledger that's missing, unreadable, locked or has a bad schema;
- no list, both list options given, unknown or duplicate ids, or a
  known-limit id;
- a size outside the range without `--size-ok`;
- an estimate over the phase or the week;
- a plan hash that's missing or changed;
- a key file that's missing, empty, not mode 600, a symlink, not owned by
  the user, or in a folder that's not 700, or without the `sk-ant-` prefix;
- a model with no price;
- a copy migration that fails or a path check that fails;
- `git` failures;
- a missing `smoke.txt`, or one without exactly 3 ids;
- a smoke whose tree or schema differs, or whose checkout isn't clean;
- a baseline that doesn't fit the schema.

## AGENTS.md and BACKEND_TODO.md

The section "Real model scenario run, before and after every deploy" is
rewritten to say:
- **Budgets:** per phase, from the contract's tier, plus the weekly cap.
- **Approval:** the owner approves a plan by its hash and estimate.
- **Channel:** text by default, voice only when the change touches the voice
  path.
- **Runs:** no reruns, the list sizes, and the 3 smoke cases in every list.
- **After a deploy:** the 3-case smoke when the live checkout is clean and
  matches a passed run. Otherwise the approved full list again.
- **Reports:** after every run.

Changed in the same rewrite:
- **"Every change keeps core passing"** becomes "every list includes the 3
  smoke cases". `core.toml` remains the pool they come from.
- **The full-suite run before a Large deploy** is removed.

`docs/BACKEND_TODO.md`'s harness commands are updated to match.

## Tests

All offline. Network sockets fail in the test process, so a stray call
breaks a test instead of spending money.

- **Proxy:**
  - a call over the cap is refused before forwarding;
  - an unknown model is refused;
  - streaming usage is counted;
  - an error with no usage is charged the worst case and noted;
  - the dummy key is replaced and never forwarded;
  - retries are counted.
- **Ledger:**
  - init once, and a missing ledger refuses;
  - a concurrent second run sees the first's reservation;
  - a crashed run counts the larger of estimate and spent;
  - microdollar sums.
- **Phases:**
  - the tier comes from the contract;
  - a mismatch refuses;
  - the weekly cap.
- **Plans:**
  - the hash changes when any part changes;
  - a changed plan refuses;
  - `--plan` starts nothing.
- **Estimate:**
  - the defaults;
  - the percentile after 10 runs;
  - a rerun doubles;
  - the smoke hold.
- **List:** unknown, duplicate and known-limit ids, sizes, and `both`
  counting twice.
- **Smoke:**
  - same tree, clean and schema equal: allowed;
  - a dirty checkout, a different tree, a different schema, or no passed run:
    refused.
- **Isolation:**
  - the instance env is only the allowlist;
  - a secret-looking name with a real value fails the test;
  - HOME is temp;
  - the copy path check;
  - the migration happens in a child.
- **Key:** the key value never appears in stdout, stderr, logs, the
  ledger, reports, plan files or the temp folder, with HTTP debug logging
  forced on.
- **Exit codes:** 0, 1, 2 and 3 as defined.

**The branch's own real-model check.** One approved plan of 10 text cases,
including the 3 smoke cases, in phase `harness-budget-contract` (Medium,
$0.30). After merge, a smoke run once the Pi is at a tree identical to the
passed run's.
