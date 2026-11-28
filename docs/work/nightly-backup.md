# Nightly backup handoff

November 27, 2026. Contract consolidation only. The backend branch `feature/nightly-backup` was cut directly from canonical `main` at `51676b912eac708d03024d02942ba05364ba89e6`. This handoff and the [consolidated contract](../NIGHTLY_BACKUP_CONTRACT.md) are the only deliverables. Cloud development remains on hold. The development environment, engineering workflow and latency branches remain separate.

## Recovered decisions

- The owner approved the November 26 local backup plan and added a scratch restore record for every set, a documented manual restore procedure and retention of the newest seven verified Mac copies. The Pi keeps fourteen days with a floor of three verified sets. The original 03:30 Pi and 04:40 Mac times, Mac catch up on wake, private host configuration and preservation of manual backups carry forward.
- The recorded November 26 Evallo outcome says the Pi deployed `51676b9`, migration 045 ran once, the Mac push was accepted, the filter was active and the comparison passed. It also records a successful scheduled Mac push. This satisfies the historical deployment checkpoint in the [roadmap](../ROADMAP.md#nightly-backup-approved-nov-26-2026-next-item-right-after-the-evallo-deploy-is-verified-before-the-tasks-follow-ups). Verification was recovered from the existing record. No production checks were repeated.
- The existing plan's optional Hevy and seed file recommendation conflicts with its own set definition and with the roadmap. The roadmap and current scope keep the set to the database and roles. Missing roles remains a reported salvage case. The newest complete verified set is the only transfer candidate, and failed or incomplete runs cannot prune. No separate completed backup contract review was found in the recovered records. Prior Evallo and Tasks findings belong to their own phases.

## Resume point

Show the contract before building. Observe the previously recorded November 27 20:00 Eastern build hold and applicable contract gate. Use a synthetic WAL database and synthetic calendar roles and follow the approved Pi first and Mac second sequence. Confirm FileVault and the systemd installation operator before rollout. Resolve the database push routing identifier question before implementing the snapshot contract. No timers, production access, publication or restore is authorized by this handoff.

## Local implementation checkpoint

The owner approved `f4e4fab`, permitted existing Apple push routing identifiers
inside the confidential full SQLite snapshot, and lifted the build hold for
local development and synthetic testing of this feature. The resume point
above is historical. External authentication credentials, signing keys and
login state stay outside the set.

The Pi work is on `feature/nightly-backup` after `f4e4fab`, from canonical
base `51676b9`. The Mac work is on `feature/backup-pull` in the
`miles-evallo-mac` repository at `32d2795`, based on `8871e67`. The Mac
pins the reviewed backend `src/nightly_backup.py` by SHA-256. This pairing's
verifier hash is `25554acdbc79a3c1f794194b4afc2cbf623a068516b55887871298350e57d320`.
The Mac pull, schedule and setup notes are in that repository's
`docs/NIGHTLY_BACKUP_PULL.md`. The backend
[operator runbook](../INFRASTRUCTURE.md#restore-from-a-nightly-backup) documents
manual restore and rollback.

The Pi verifies a consistent WAL snapshot and a scratch restore before atomic
publication. Missing roles can produce a reported salvage set. Salvage sets
remain available for manual review and do not enter the transfer or verified
retention inventory. The watchdog checks freshness after the first Pi backup
report. The Mac job verifies a transferred set again and prunes only after
publication. Scratch verification imports no application code and opens no
network connections. Watchdog reporting is separate from verification.

### Verification on macOS

- Backend Python 3.13 with a throwaway home and the existing test environment.
  `python -m pytest -q scripts/tests/test_nightly_backup.py src/tests/test_agent_watchdog.py`
  passed all 43 tests.
- Mac Python 3.14 with `MILES_TEST_BACKUP_VERIFIER` set to the paired
  backend source file. `python3 -m pytest -q scripts/tests/test_backup_pull.py`
  passed all 9 tests. The suite used synthetic data, an offline transport,
  and the installed rsync with a local source. Plist lint and shell syntax checks passed.
- The synthetic scratch rehearsal restored the database and roles, compared
  integrity, schema and core table counts, and ran with socket and subprocess
  operations blocked. The automated CLI test also checked that app and push
  configuration were never imported.

## Independent implementation review, November 27, 2026

**Hold phase acceptance and rollout.** Reviewed the Pi diff `f4e4fab..c6060a2` and Mac diff `8871e67..32d2795` together against the approved contract, the recorded routing identifier decision and the nightly backup roadmap amendment. Locations below refer to those exact revisions. The SHA-256 of the reviewed verifier matches the pairing recorded above.

### High severity confirmed defects

1. **Retention can delete a good restore point while counting unusable sets toward the floor.** Pi `src/nightly_backup.py:200` inventories with `inspect_set`. Only `verify_set` at line 179 checks roles and independently compares schema and row counts. Pi pruning at line 322, Mac pruning at `scripts/backup_pull.py:106`, and Pi selection at `src/nightly_backup.py:211` trust the weaker check. In a synthetic run, changing just the recorded schema version in two recent manifests left payload hashes valid. The Pi selected a rejected set as newest. After the next publication it pruned an older good set, counted three retained sets, and only one of the three passed the documented restore command. On the Mac the same inventory decides which seven survive. Require equivalent verification for candidates that authorize deletion or establish freshness or transfer eligibility. Skip rejected candidates in newest selection, preserve ambiguous entries, and defer deletion if the verified floor cannot be established. Regress this on both hosts with a manifest mismatch and intact payload hashes.

2. **The first failed or missing Pi invocation can leave both freshness alarms disabled indefinitely.** Pi `src/agent_watchdog.py:213` returns immediately without a Pi job report. A missing timer, an interpreter failure, or an initial failure to write that report produces exactly this state. The first snapshot also predates its own report (`scripts/nightly_backup.py:34` and line 42), so restoring it can reintroduce the blind spot. An empty synthetic job history yielded no freshness alert even with the check clock advanced by one hundred days. Establish the monitoring start at explicit backup enablement, independently of either job reporting. Test zero reports across both deadlines, daily deduplication and subsequent recovery. The existing test at `src/tests/test_agent_watchdog.py:321` seeds reports before checking.

3. **A bad manifest time can hide stale backups or prematurely expire good ones.** Pi `src/nightly_backup.py:128` accepts any UTC timestamp. Line 144 checks the directory date separately and line 201 sorts by the unchecked manifest time. The review changed only `created_at` in a synthetic set to 2099. Full verification passed and newest selection returned the future time. Pi `src/agent_watchdog.py:230` treats the resulting negative age as fresh. Mac can keep selecting the same obsolete set. Moving a recent set's timestamp backward can instead make it eligible for early deletion. Validate the name and manifest instant against the producer's local time, account for its UTC offset, and reject implausible future instants before selection, freshness checks or pruning. Guard age based deletion against a forward clock jump at creation and test both directions with a fake clock.

4. **The restore procedure leaves a running backup writer able to cross database replacement.** Pi `docs/INFRASTRUCTURE.md:578` pauses the timer and stops the server and voice services. Pausing a systemd timer leaves an already started oneshot running. After creation, `scripts/nightly_backup.py:42` opens the watchdog reporting path, which writes to the configured database at `src/agent_watchdog.py:160`. It can do so while the operator has moved the old database or its WAL aside. The runbook at `docs/INFRASTRUCTURE.md:585` also promotes the database and roles with separate renames, without a recovery checkpoint between them. Require the active backup service to finish or stop, confirm all database writers are quiescent, and keep services stopped across an interrupted replacement until both files match the chosen set or the preserved rollback pair. Rehearse interruption between the two renames and verify the restored and rollback pairs, including a committed WAL row.

### Medium severity confirmed defects

5. **The Mac uses the directory name as proof that it already holds the selected Pi payload.** Mac `scripts/backup_pull.py:70` receives only a name, and line 94 verifies only the local set. In a synthetic test two independently valid Pi sets had the same local timestamp and different database hashes. The second pull reported success while the Mac retained the first database. A rebuilt Pi or clock reset can reuse a name. Return a verified manifest digest with the selection, compare it for existing copies and incoming transfers, and report an identity conflict while preserving both recovery paths.

6. **The verifier can publish unapproved manifest data in its output.** Pi `src/nightly_backup.py:157` checks required restore fields but accepts extra fields. The CLI at `scripts/nightly_backup.py:56` serializes that entire input object. A benign unrecognized field survived full verification and appeared in CLI output in an offline probe. The Mac also accepts and stores this manifest at `scripts/backup_pull.py:100`. Enforce an exact manifest schema, including nested records, reject ambiguous duplicate JSON keys, and build CLI output solely from approved fields and computed results. Add an output regression with a harmless sentinel.

7. **An ancestor symlink can redirect Pi publication and pruning.** Pi `scripts/nightly_backup.py:34` constructs the path through `data/backups`. At `src/nightly_backup.py:34` directory creation follows intermediate links and only the final directory gets the mode and type check. A linked backups parent leading to another private nightly tree passes the leaf check, and line 322 can prune that tree. The revision marker at line 276 also follows a link, and roles are checked and reopened by path at lines 293 and 294. Anchor traversal to the trusted data directory, refuse intermediate links, and read validated regular inputs from the same opened descriptor. Test an intermediate link, a linked marker and leaf substitution with synthetic files. Leaf mode checks already reject a stationary symlink at a payload path.

8. **Interrupted cleanup can strand full databases and retention errors are reported as success.** Pi `src/nightly_backup.py:182` creates verification scratch next to the set, and line 246 moves an expired set into a random trash directory. A hard kill can leave either full database under the nightly root. Cleanup at line 250 recognizes only the timestamped prefix passed by the caller. Mac `scripts/backup_pull.py:88` likewise reclaims only incoming stages. Repeated interruptions consume space needed for future backups. Pi `src/nightly_backup.py:323` and Mac `scripts/backup_pull.py:107` return success on a pruning error, closing the failure alert even if retention keeps failing. Give scratch and trash safe ownership and lifecycle rules that distinguish active verifications from abandoned work. Report publication and retention outcomes separately so persistent cleanup failure reaches the watchdog. Exercise process death after scratch creation and after the trash rename, followed by a new invocation.

9. **A healthy run on the next day leaves earlier failure alerts open.** Pi `src/agent_watchdog.py:169` resolves only the successful report's day. A Monday failure followed by a successful Tuesday pull remains in the open list at line 346. Consecutive failing days can leave multiple obsolete alerts even after recovery. On verified success resolve outstanding failure alerts for that backup job across days while preserving the daily push deduplication history. Extend the same day recovery test at `src/tests/test_agent_watchdog.py:304` across midnight.

10. **The Pi space guard can underestimate an active WAL database.** Pi `src/nightly_backup.py:271` and line 274 use the size of the main file before opening the read transaction. A database with a small checkpointed file and substantial committed growth in the WAL can pass the 1 GiB guard even when its current logical image exceeds the available space for the snapshot and scratch restore. Writes then compete with the live database for its last free blocks. Derive the logical size from page count and page size in the pinned source view, retain the contractual reserve, and test the guard with committed, uncheckpointed growth and synthetic free space. The existing low space test at `scripts/tests/test_nightly_backup.py:213` changes the constant.

### Verified behavior and remaining evidence

The independent run passed all twelve Pi backup tests and all nine Mac pull tests, plus plist lint and loader shell syntax. Pi `scripts/tests/test_nightly_backup.py:43` and line 72 exercise a committed writer after the read view is pinned and uncheckpointed WAL data. The single read transaction at `src/nightly_backup.py:284` feeds the SQLite backup API. The test confirms the earlier row view, the additional synthetic push table and the absence of sidecars. The producer selects the full database and roles explicitly. The ordinary generated manifest contains provenance, hashes, counts and outcomes. External OAuth files documented at `docs/INFRASTRUCTURE.md:376`, environment files, signing keys, login state and unrelated files have no payload collection path. The full snapshot preserves all existing database contents, including approved routing identifiers. This is a source and synthetic payload assessment. The contents of any real database were outside review scope.

Scratch restore at Pi `src/nightly_backup.py:96` copies into a private temporary SQLite file, compares integrity, schema and exact core counts, and closes it before removal. It runs no application queues, triggers no application startup and uses no provider client. The independent CLI test at `scripts/tests/test_nightly_backup.py:83` passed with socket and subprocess calls blocked and application configuration and push imports checked. Mac verification executes the hash checked verifier bytes and calls the same restore routine before publication. Operational reporting is a separate step. Mac `scripts/tests/test_backup_pull.py:96` covers failed, truncated and interrupted transfers with prior copies present. Line 129 exercises real local rsync filtering. Pi tests at lines 105 and 120 exercise handled interruption around publication, and line 200 exercises lock contention. These tests give evidence for private staging, complete publication and preservation of earlier copies on the tested failures.

The targeted rerun did not include the application watchdog suite. Its earlier recorded result is above. The route test at Pi `src/tests/test_agent_watchdog.py:336` covers authenticated Mac reporting and rejects a Pi job name on that route. Additional gaps include real SQLite lock contention, same size byte corruption, a simultaneous second Mac process, hard process death, a stale WAL during operator rollback and an interrupted two file restore. The recorded scratch rehearsal is narrower than that operator sequence.

**Unverified rollout conditions.** The Pi unit files specify the required 03:30 local persistent timer, up to five minutes of delay, a oneshot, private umask, priority settings and fifteen minute timeout. The Mac plist specifies 04:40 local and RunAtLoad. Actual wake catch up, the service interpreter and reporting dependencies, stable checkout paths and pins, host key and SSH access over Tailscale, transfer duration against the Mac timeouts, and authenticated report and push delivery remain operational checks. FileVault, a private destination outside cloud sync and the privileged systemd installer still require owner confirmation. Neither implementation was edited. Review activity used local source and synthetic files only.

## Corrections checkpoint

The independent review was preserved by itself in `fdeaeef` before either
implementation changed. The backend corrections follow that commit on
`feature/nightly-backup`. The paired Mac correction HEAD is `3109e0d`
on `feature/backup-pull`, following the reviewed `32d2795`. Pin the paired
backend verifier with SHA-256
`e412157a8cd4613e57fc337e299b3c468ddd69cb9c4224112586626c731788dd`.
The Pi and Mac now use a paired manifest identity protocol. The earlier
schema and name only transport are historical.

All four high findings were corrected. Full scratch verification governs
retention on both hosts and Pi freshness and selection. Monitoring starts
from an explicit marker outside SQLite before rollout jobs are enabled.
Manifest UTC time must match the producer's local name and offset, and
future timestamps and forward clock discontinuities are checked before
pruning. The restore runbook requires a persistent writer hold, stopping
active services, and a durable two pair checkpoint. Either complete pair
can be replayed following interruption, including committed WAL contents
in the rollback image.

All six medium findings were corrected. The Mac compares the selected
manifest digest against both existing and incoming copies. Manifest
validation rejects extra and duplicate fields. The Pi rejects linked
backup ancestors and accesses the revision and roles through the same
validated descriptors. Scratch and expired directories use leases to
protect active work and reclaim abandoned work. Retention failure is
reported separately from successful publication and remains pending
across idempotent repeats. A good backup closes outstanding failure alerts
across days while retaining deduplication records. The space guard reads
logical page size and count from the pinned WAL view. No review findings
were deferred.

Synthetic reproduction against the reviewed backend confirmed invalid sets
could authorize pruning, future timestamps were accepted, zero reports
kept freshness silent after one hundred days, and the old restore sequence
permitted a writer between file promotions. The new tests failed before
the corrections. The Mac retention regression also failed against the
reviewed pairing.

### Corrections verification

- Backend Python 3.13 with a throwaway home. `python -m pytest -q
  scripts/tests/test_nightly_backup.py src/tests/test_agent_watchdog.py
  src/tests/test_mic_watchdog.py` passed all 66 tests. Coverage includes the
  full agent watchdog suite, WAL growth, process death during scratch and
  trash work, and recovery from interruption between file replacements.
- Mac Python 3.14 with `MILES_TEST_BACKUP_VERIFIER` set to the paired
  backend source. `python3 -m pytest -q scripts/tests/test_backup_pull.py`
  passed all 13 tests. Plist lint, loader shell syntax and Git whitespace
  checks passed.
- No real service controls, provider calls or transfers were used. Actual
  persistence of the restore hold across reboot and verification cost on
  Pi storage remain rollout checks. FileVault and the privileged installer
  remain owner prerequisites.

## Focused independent verification

**Hold phase acceptance and rollout.** Verified backend `8bd3fb2` and Mac
`3109e0d` against the ten findings preserved in `fdeaeef`. Six findings
are resolved and four are partially resolved. One new finding affects
concurrent database writes. Source locations refer to the corrected revisions.
The backend verifier SHA-256 matches the corrected pairing recorded above.

### High severity findings from the original review

1. **Verified retention floors and newest selection. Resolved.**
   Backend `src/nightly_backup.py:315` uses the full scratch restore check
   for retention, and line 353 does the same for newest selection. Both the
   Pi at line 528 and the Mac at `scripts/backup_pull.py:117` require the
   newly published set to pass before pruning. The Pi keeps three and the
   Mac keeps seven fully verified sets. The Pi regression at
   `scripts/tests/test_nightly_backup.py:237` confirms that two bad schema
   manifests with intact payload hashes cannot displace an older good copy
   or win selection. The Mac regression at `scripts/tests/test_backup_pull.py:184`
   preserves the oldest verified copy when a more recent manifest is invalid.

2. **Missing first backup or pull. Partially resolved.** The enable command
   at backend `scripts/nightly_backup.py:50` establishes a durable marker
   outside SQLite. The regression at `src/tests/test_agent_watchdog.py:348`
   starts without either report and checks both deadlines, daily deduplication
   and recovery. Once enabled, missing the first run or restoring an earlier
   SQLite image leaves the marker in place. The monitor still treats a missing
   marker or missing nightly directory as disabled at
   `src/agent_watchdog.py:224`. Removing the marker in a synthetic activated
   installation made both checks silent ten days later. Keep a durable record
   of enablement independent of the backup tree so its disappearance raises a
   monitor failure. Add a regression for loss of the active marker or tree.

3. **Manifest time and clock changes. Partially resolved.** Backend
   `src/nightly_backup.py:233` rejects timestamps more than five minutes in
   the future and line 240 checks UTC time against the name and producer offset.
   Tests at `scripts/tests/test_nightly_backup.py:252` and line 306 cover
   changed times in either direction, a valid local offset and a future time
   with a matching name. The test at line 263 covers a thirty day forward
   jump and the next run. The retention guard at `src/nightly_backup.py:409`
   still accepts up to forty eight hours between runs. In a separate daily
   fixture, a twenty three hour forward adjustment produced a forty six hour
   fifty nine minute step. A set one minute short of fourteen days was pruned,
   and the run reported success. Require time trusted independently of the
   current wall clock before destructive age based pruning, or defer deletion
   while the clock is uncertain. Regress a jump greater than ordinary schedule
   drift and below the current limit.

4. **Writer quiescence and interrupted restore. Resolved for the local
   procedure.** Backend `docs/INFRASTRUCTURE.md:596` requires a persistent
   writer hold, explicitly stops the active backup oneshot and checks unit
   state and other writers. At `src/nightly_backup.py:553` preparation syncs
   and publishes both recovery pairs. The replay path verifies checkpoint
   hashes before removing sidecars and verifies the final pair at line 644.
   The regression at `scripts/tests/test_nightly_backup.py:270` interrupts
   after the database rename with old roles still present, checks removal of
   stale sidecars, and successfully replays both choices. The rollback
   includes a committed WAL row. The empty rebuilt target test at line 432
   verifies selected restore and rollback to the empty state. Actual service
   quiescence and writer holds across reboot remain privileged rollout checks.

### Medium severity findings from the original review

5. **Mac identity check. Resolved.** Backend `scripts/nightly_backup.py:56`
   emits the verified name and digest. Mac `scripts/backup_pull.py:103`
   checks the digest before an idempotent success and line 111 checks it before
   publishing an incoming set. Mac tests at `scripts/tests/test_backup_pull.py:199`
   and line 217 exercise both mismatches. The existing copy survives a
   same name conflict and a divergent transfer is removed.

6. **Manifest confidentiality. Resolved.** Backend
   `src/nightly_backup.py:208` rejects duplicate JSON keys and line 269
   enforces exact manifest fields, with nested checks at lines 276 and 289.
   `scripts/nightly_backup.py:59` projects the restore report onto approved
   fields. The CLI regression at `scripts/tests/test_nightly_backup.py:317`
   confirms rejection and verifies that neither output stream contains its
   synthetic sentinel.

7. **Linked paths and validated inputs. Partially resolved.** Backend
   `src/nightly_backup.py:92` rejects an existing linked backups ancestor.
   The revision and roles reads at lines 474 and 480 use the same checked
   descriptors throughout. Tests at `scripts/tests/test_nightly_backup.py:333`
   and line 352 cover these cases. The backup root lookup ends by closing the
   checked directory descriptors and returning a path at
   `src/nightly_backup.py:108`. The lock, publication and prune at lines
   459, 521 and 534 then resolve that path again. If another process running
   as the backup account replaces the parent after validation, later
   operations can still cross into a different private tree. Keep the root
   anchored through the last mutation and regress a parent change after
   validation.

8. **Abandoned workspace cleanup and retention reporting. Partially resolved.**
   Backend `src/nightly_backup.py:112` leases scratch and expiry workspaces
   and line 128 reclaims them once the lease is gone. The hard kill regression
   at `scripts/tests/test_nightly_backup.py:372` preserves live work and
   reclaims it after process death. The tests at line 406 and Mac
   `scripts/tests/test_backup_pull.py:228` verify that an ordinary prune
   failure preserves the published copy and remains a failure on retry.
   There is still a gap between publication and recording pending retention
   at backend `src/nightly_backup.py:521` and line 528, and Mac
   `scripts/backup_pull.py:112` and line 117. An independent interruption
   probe immediately after Mac publication left eight copies and the retry
   reported `already verified`. The Pi also returned success on a same set
   repeat after that interruption. Record retention intent before publishing
   a complete set and reconcile the marker against the published identity
   on startup. Regress interruption at that boundary on both hosts.

9. **Alerts from prior days. Resolved.** Backend `src/agent_watchdog.py:169`
   closes prior unresolved alerts for the successful backup job and retains
   the rows for deduplication. `src/tests/test_agent_watchdog.py:368`
   verifies recovery on a later day and no repeat push for a day that
   already raised an alert.

10. **Space guard for WAL growth. Resolved.** Backend
    `src/nightly_backup.py:490` reads logical SQLite page count and page
    size in the pinned read view and applies the larger of the contractual
    reserve and five times that logical size. The regression at
    `scripts/tests/test_nightly_backup.py:415` holds committed growth in
    the WAL, supplies enough synthetic space for the old main file only,
    and verifies the run fails before publication.

### New high severity finding

**Freshness verification holds the live SQLite write lock during a disk
scan.** Backend `src/agent_watchdog.py:229` starts a write transaction
with an alert update before full scratch verification at line 232. The
transaction persists until the commits at lines 215 or 248. A second
connection to a synthetic WAL database could not insert during that scan,
even with no alert row to update. The same insert succeeded after the check
returned. The scan can read, hash, validate and copy a full snapshot or
fall back across multiple candidates on every watchdog interval. Other
writers can time out while it runs. Collect filesystem verification results
before any watchdog write, commit alert updates in a short transaction and
regress a concurrent writer during the scan. Pi hardware will determine
the scan duration. The write lock is confirmed offline.

### Verification and rollout conditions

- The independent run passed all 66 targeted backend tests on Python 3.13
  with a disposable home and all 13 Mac tests on Python 3.14 with the
  paired verifier and offline transport. Plist lint, loader shell syntax
  and both revision ranges passed whitespace checks.
- Actual timer and launchd execution, wake catch up, SSH access and timeouts
  over Tailscale, reporting and push delivery, Pi verification cost,
  storage durability across power loss, and the writer hold across reboot
  still require real hardware or privileged checks. FileVault, the local
  destination outside cloud sync and the systemd installer remain rollout
  prerequisites.

## Final focused corrections

The canonical backend feature branch fast forwarded to the exact independent
verification commit `c47522f` from the separate local checkout. The duplicate
handoff matched the committed blob. The verification commit also has the local
reference `docs/nightly-backup-independent-verification`. The paired Mac head
is `bfe4384` on `feature/backup-pull`. Its required backend verifier SHA-256 is
`a1020d412526c2cf5c39d9f290e50d425e78c2e2379ff9220803978db5b92d50`.

- The installed watchdog declares monitoring expected independently of the
  backup tree and SQLite. Enablement writes matching private records in the
  data directory and the backup tree. Missing or damaged rollout state
  produces a deduplicated configuration alert, including loss of both records.
- The Pi requires fourteen elapsed days of observation of the exact verified
  manifest on the current Linux boot before age based deletion. Wall clock
  jumps block pruning and report failure. Missing witness state or a reboot
  starts observation again, so additional copies may be kept. The Mac keeps
  ambiguous count boundary ties and does not prune on a backdated publication.
- Both hosts sync retention intent with the selected name and digest before
  publication. Startup reconciles intent with published identities. A retry
  reports pending published work as incomplete until a later retention pass
  succeeds. Aborted unpublished intent can be reclaimed safely.
- Full filesystem freshness verification runs outside the live SQLite
  write transaction. The alert transaction rereads Mac reports and ignores
  the Pi scan result if its report changed during verification. An independent
  SQLite connection committed during the synthetic scan.
- The Pi holds and rechecks the validated directory descriptors and performs
  publication and expiration renames relative to the held root. Tests move
  the parent both before publication and at the rename boundary. Ordinary
  interference does not redirect destructive operations. A malicious process
  running as the backup account can still edit its own data or substitute
  entries inside its private tree.

Synthetic regression results on macOS were 77 backend tests under Python 3.13
and 15 Mac tests under Python 3.14. The backend command was
`python -m pytest -q scripts/tests/test_nightly_backup.py src/tests/test_agent_watchdog.py src/tests/test_mic_watchdog.py`
with a disposable home. The Mac command was
`python3 -m pytest -q scripts/tests/test_backup_pull.py` with
`MILES_TEST_BACKUP_VERIFIER` pointing to the paired verifier. Plist lint,
loader shell syntax and Git whitespace checks passed.

Leave focused independent verification to Claude. Supply the backend diff
after `c47522f` and the Mac range `3109e0d..bfe4384`. The Linux boot clock
path and actual installed watchdog setting were simulated locally and still
need verification in an authorized environment. Phase acceptance and rollout
remain on hold. No production access, installation or publication occurred.
