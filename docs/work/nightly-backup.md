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

Independent implementation review remains pending for the backend diff
from `f4e4fab` and the Mac diff `8871e67..32d2795`. Start that review in a
fresh session with the approved contract and both exact diffs. No real SSH
transfer, Pi timer, launchd installation or provider notification was tested.
FileVault confirmation and the choice of privileged installer are rollout
prerequisites. Production rollout remains separately gated.
