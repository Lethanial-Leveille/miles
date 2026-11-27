# Nightly backup handoff

November 27, 2026. Contract consolidation only. The backend branch `feature/nightly-backup` was cut directly from canonical `main` at `51676b912eac708d03024d02942ba05364ba89e6`. This handoff and the [consolidated contract](../NIGHTLY_BACKUP_CONTRACT.md) are the only deliverables. Cloud development remains on hold. The development environment, engineering workflow and latency branches remain separate.

## Recovered decisions

- The owner approved the November 26 local backup plan and added a scratch restore record for every set, a documented manual restore procedure and retention of the newest seven verified Mac copies. The Pi keeps fourteen days with a floor of three verified sets. The original 03:30 Pi and 04:40 Mac times, Mac catch up on wake, private host configuration and preservation of manual backups carry forward.
- The recorded November 26 Evallo outcome says the Pi deployed `51676b9`, migration 045 ran once, the Mac push was accepted, the filter was active and the comparison passed. It also records a successful scheduled Mac push. This satisfies the historical deployment checkpoint in the [roadmap](../ROADMAP.md#nightly-backup-approved-nov-26-2026-next-item-right-after-the-evallo-deploy-is-verified-before-the-tasks-follow-ups). Verification was recovered from the existing record. No production checks were repeated.
- The existing plan's optional Hevy and seed file recommendation conflicts with its own set definition and with the roadmap. The roadmap and current scope keep the set to the database and roles. Missing roles remains a reported salvage case. The newest complete verified set is the only transfer candidate, and failed or incomplete runs cannot prune. No separate completed backup contract review was found in the recovered records. Prior Evallo and Tasks findings belong to their own phases.

## Resume point

Show the contract before building. Observe the previously recorded November 27 20:00 Eastern build hold and applicable contract gate. Use a synthetic WAL database and synthetic calendar roles and follow the approved Pi first and Mac second sequence. Confirm FileVault and the systemd installation operator before rollout. Resolve the database push routing identifier question before implementing the snapshot contract. No timers, production access, publication or restore is authorized by this handoff.
