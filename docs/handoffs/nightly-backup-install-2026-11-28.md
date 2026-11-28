# Nightly backup install — 2026-11-28

Install after the Tasks deploy is finished and verified. Do not proceed until Tasks is confirmed live.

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
