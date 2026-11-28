# Nightly backup install — 2026-11-28

Install after the Tasks deploy is finished and verified. Do not proceed until Tasks is confirmed live.


## Install log and corrections (Nov 28 2026)

The Pi side was installed after the deploy of `21e6434` and the first backup ran and verified (`20261128-141635`). Four things in the steps below were wrong or missing; the steps are left as written so the log is honest.

1. **Add before Pi step 2: `chmod 700 ~/miles/data ~/miles/data/backups`.** The backup code refuses any directory in that chain that is writable by group or other (`src/nightly_backup.py`, `_directory`: `info.st_mode & 0o022`). Both were 775, so `--enable-monitoring` and the nightly run would have failed. 700 is the most private mode the check accepts. The same night `miles.db` and the two `.pre-mig` copies in `data/` were set to 600; they were 644.
2. **Deploying first sends one false alarm.** `miles-agent-watchdog` is a timer driven oneshot that runs whatever code is on disk. It ran 11 seconds after the restart, found the 775 directories, and pushed "Backup monitoring configuration is missing or invalid." The alert resolved by itself once monitoring was enabled. Do the chmod and Pi step 2 right after the deploy, before anything else.
3. **Mac step 2: the pin `path` is a Mac path, not the Pi path.** `scripts/backup_pull.py` reads and executes the pinned file locally. It was changed to a copy at `~/.config/miles-evallo/nightly_backup.py` (mode 600, same bytes and same sha256 as the deployed file). With the Pi path the job failed with the generic "pull configuration invalid". Refresh that copy and the pin whenever the Pi's `src/nightly_backup.py` changes. `HostName` in the SSH entry is the Pi's Tailscale address.

4. **Mac step 5: run the manual pull with the venv Python.** `python3 -I scripts/backup_pull.py` uses the system Python, which has no `httpx`: the set is copied and verified, then the report step fails with "backup pull watchdog report failed" and no "verified" line. Use `~/PersonalProjects/miles-evallo-mac/.venv-evallo/bin/python -I scripts/backup_pull.py`, the interpreter the launch agent uses. Done that way the pull printed `already verified`, exit 0, and the Pi recorded the report. Loading the agent (`scripts/backup_load_job.sh`) also pulls once, because `RunAtLoad` is true; it finished with last exit 0.

Pi steps 3 to 8 ran as written, with the Python SQLite backup API in place of `sqlite3 .backup` in step 1. The watchdog unit change was only the two `MILES_BACKUP_MONITORING` lines. The Mac installer ran after the owner's go ahead: the launch agent is loaded and its first run exited 0.

## Branches to merge

| Branch | Into | Who |
|--------|------|-----|
| `feature/nightly-backup` | main (backend) | Tasks terminal |
| `feature/backup-pull` | main (Mac) | Owner, in `~/PersonalProjects/miles-evallo-mac` |

The Tasks terminal merges `feature/nightly-backup` and runs `scripts/deploy.sh`. Do not merge it here and do not check it out in `~/miles`.

---

## Pi — after Tasks deploy lands

SSH into the Pi as `theycallmelee`. All commands run there in order.

**1. Pre-install database backup** (SQLite backup API):
```bash
sqlite3 ~/miles/data/miles.db \
  ".backup '$HOME/miles/data/miles.db.pre-backup-phase-$(date +%Y%m%d).db'"
```

**2. Enable monitoring** (writes marker files before the timer can fire):
```bash
python3 ~/miles/scripts/nightly_backup.py --enable-monitoring
```

**3. Install the two new system units:**
```bash
sudo cp ~/miles/systemd/miles-backup.service /etc/systemd/system/
sudo cp ~/miles/systemd/miles-backup.timer /etc/systemd/system/
```

**4. Save the existing watchdog unit:**
```bash
sudo cp /etc/systemd/system/miles-agent-watchdog.service \
        /etc/systemd/system/miles-agent-watchdog.service.bak
```

**5. Update the watchdog system unit** (adds `MILES_BACKUP_MONITORING=1`):
```bash
sudo cp ~/miles/systemd/miles-agent-watchdog.service /etc/systemd/system/
```

**6. Reload, restart watchdog, enable timer:**
```bash
sudo systemctl daemon-reload
sudo systemctl restart miles-agent-watchdog
sudo systemctl enable --now miles-backup.timer
```

**7. Verify timer and watchdog are up:**
```bash
sudo systemctl list-timers miles-backup.timer
sudo systemctl status miles-agent-watchdog
```
Expect: timer listed with a next-trigger around 03:30, watchdog active.

**8. Run the first backup now** so the watchdog has a verified set immediately:
```bash
sudo systemctl start miles-backup.service
sudo journalctl -u miles-backup.service -n 50
```
Expect: a new directory under `~/miles/data/backups/nightly/` containing `miles.db`, `calendar_roles.json`, `MANIFEST.json`, and a journal line reporting success.

### Pi rollback
```bash
sudo systemctl disable --now miles-backup.timer miles-backup.service
sudo rm /etc/systemd/system/miles-backup.{service,timer}
sudo cp /etc/systemd/system/miles-agent-watchdog.service.bak \
        /etc/systemd/system/miles-agent-watchdog.service
sudo systemctl daemon-reload && sudo systemctl restart miles-agent-watchdog
```

---

## Mac — after Pi step 8 is confirmed

All commands run on the Mac.

**1. Add an SSH config Host entry** (the pi_host file must match `[A-Za-z0-9][A-Za-z0-9.-]+`; it cannot contain `@`):
```
# Add to ~/.ssh/config
Host miles-pi
    HostName <the Pi's Tailscale address>
    User theycallmelee
```

**2. Create the verifier pin file** (one-time, mode 0600). Get the SHA-256 from the Pi:
```bash
ssh miles-pi 'sha256sum ~/miles/src/nightly_backup.py'
```
Then on the Mac:
```bash
mkdir -p ~/.config/miles-evallo
chmod 700 ~/.config/miles-evallo
python3 -c "
import json; p = __import__('pathlib').Path.home() / '.config/miles-evallo/backup_verifier.json'
p.write_text(json.dumps({'path': '/home/theycallmelee/miles/src/nightly_backup.py', 'sha256': '<sha256>'}))
p.chmod(0o600)
"
printf 'miles-pi' > ~/.config/miles-evallo/pi_host
chmod 600 ~/.config/miles-evallo/pi_host
```

**3. Merge `feature/backup-pull` into main and install:**
```bash
cd ~/PersonalProjects/miles-evallo-mac
git merge --no-ff feature/backup-pull
scripts/backup_load_job.sh
```
The installer validates the pin, writes the plist, and loads the launch agent. If `launchctl bootstrap` fails it restores the previous job automatically.

**4. Verify the job loaded:**
```bash
launchctl list com.lethanial.miles-backup-pull
```
Expect: a row with no PID and last exit status `0`.

**5. Manual pull to verify the full chain:**
```bash
python3 -I ~/PersonalProjects/miles-evallo-mac/scripts/backup_pull.py
```
Expect: output like `20261128-033000 verified` (or with `; disk low: X GiB free` appended if space is tight).

### Mac rollback
```bash
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.lethanial.miles-backup-pull.plist
rm ~/Library/LaunchAgents/com.lethanial.miles-backup-pull.plist
```

---

## Known limits (not blocking)

- Mac and Pi: cleanup TOCTOU (requires a malicious same-account process)
- Mac: inventory/retention TOCTOU (retention failures reported, backups preserved)
- Mac: failed job replacement can leave no scheduled pull (F2)
- Mac: failed-transfer cleanup deletes staging path without fd anchor (F6)
- Mac: installer suppresses errors reloading old job during rollback (N1)
- Mac: cleanup handler silently discards staging-dir removal errors (N2)
