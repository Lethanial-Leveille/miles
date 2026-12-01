# Infrastructure: services, tunnel, API, reminders

> **Precedence rule.** This document describes the repo. The repo is the
> authority. If anything here conflicts with source, **the source wins**, and
> whoever finds the conflict fixes this file in the same session.
>
> Service and tunnel layout verified Aug 11 2026. The reminder poller was
> changed Sep 6 2026.
>
> Verify current settings in source using the [repository map](REPO_MAP.md). Dated values here describe the evidence available at the time.

Up: [Repository map](REPO_MAP.md) · [Engineering sessions](SESSION_START.md) ·
[BACKEND_TODO.md](BACKEND_TODO.md) · [AUDIO_PIPELINE.md](AUDIO_PIPELINE.md) ·
[LATENCY.md](LATENCY.md) · [VOICE_OUTPUT.md](VOICE_OUTPUT.md) ·
[BRAIN.md](BRAIN.md) · [INFRASTRUCTURE.md](INFRASTRUCTURE.md) ·
[INCIDENTS.md](INCIDENTS.md)

---

What runs as a process, what is reachable from outside the Pi, and the one
piece of scheduled work the system owns.

## systemd services

- `miles-voice.service` runs voice_main.py (room mic pipeline)
- `miles-server.service` runs uvicorn server:app on port 8000 (FastAPI),
  bound to `localhost` rather than to an address
- `miles-tunnel.service` runs cloudflared tunnel (Cloudflare Tunnel)
- `miles-sessions.timer` (every 5 minutes, `scripts/sessions_tick.py`) opens, pushes,
  reminds and settles scheduled sessions such as the nightly review
- `miles-agent-watchdog.timer` (2 minutes after boot, then every 5 minutes,
  `scripts/agent_watchdog.py`) pushes when the Mac missed a scheduled job
- `miles-evallo-canary.timer` (2 AM) checks that the Evallo session script still
  works, changing nothing; `miles-evallo-logincheck.timer` (8 AM) checks that the
  saved Evallo login still works, read only. Both run `scripts/evallo_canary.py`
  and are the Pi's temporary readers of `evallo_state.json` (see the login
  failsafe item in the [roadmap](ROADMAP.md))
- `miles-health.timer` and `miles-hevy.timer` run the Oura and Hevy pulls

`--host localhost` rather than `--host 127.0.0.1`, and the difference is not
cosmetic. asyncio resolves a hostname and binds a socket per result, so
`localhost` yields two listeners, `127.0.0.1:8000` and `[::1]:8000`, while the
literal address yields only the first. cloudflared routes to
`http://localhost:8000` and so may present either family. Confirm both after
any change to that line, because a single listener here fails only for whichever
family cloudflared happens to pick:

```bash
ss -ltnp | grep 8000        # expect a 127.0.0.1 line AND a [::1] line
```

It was `0.0.0.0` until Sep 15 2026. **The consequence is that nothing off the Pi
reaches the API directly any more.** The Nova iOS app must go through
miles.lethanial.com; talking to `miles.local:8000` or the Pi's LAN address now
gets a refused connection, and that is the intent rather than a fault.

Timer driven, not long running:

- `miles-health.timer` runs scripts/healthcheck.py every fifteen minutes
- `miles-wifi.timer` runs scripts/wifi_watchdog.sh every two minutes
- `miles-hevy.timer` runs scripts/hevy_progress.py every fifteen minutes: the
  progression coach looks at each new workout once and makes suggestion cards
  in Nova (src/hevy_coach.py). Since piece C (Nov 30 2026) it never writes to
  Hevy: only a card he approves is applied (src/hevy_cards.py). Rolling back to
  code older than piece C must first run `sudo systemctl disable --now
  miles-hevy.timer`, because the old timer raised weights by itself; re-enable
  it only once the new code is back. Needs HEVY_API_KEY from .env

**Nothing deploys by itself. Pushing to `main` does not change the Pi.** A
deploy happens only when he runs `scripts/deploy.sh` on the Pi, after a fresh
backup. Checked on the Pi Nov 27 2026: no `miles-deploy` unit, no deploy timer in
`systemctl list-timers`, nothing in his crontab or root's. This is a decision,
not an omission: an automatic deploy would run whatever was last pushed to
GitHub, so anyone who could push to `main` could run code on the Pi.

`miles-deploy.timer` and `miles-deploy.service` exist in `systemd/`, written
Oct 30 2026, and **must stay uninstalled**. They would run
`scripts/auto_deploy.sh` every two minutes: it tests a new `origin/main` in a
temporary worktree (which executes that code) and then calls `deploy.sh`.
Do not copy them to `/etc/systemd/system/`, and when installing units by
copying `systemd/`, skip those two files. `auto_deploy.sh` stays in the repo for
`--dry-run`, which decides what it would do without restarting anything. Before
anyone installs it, it needs a verified commit signature and a named commit
(the owner's F1 plan: no unattended deploy, signed commits, deploy a named commit). To confirm
nothing deploys on its own:

```bash
systemctl list-timers --all --no-pager | grep -i deploy   # no output
systemctl cat miles-deploy.timer                          # "No files found"
```

`miles-wifi` checks whether wlan0 has a carrier and a global scope IPv4
address, and runs `nmcli connection up Alsander` when either is missing. It
runs as root because `nmcli connection up` is polkit protected and a non root
caller is refused on the one occasion it has to work. It is silent on a healthy
link, because systemd already writes a Starting and a Finished line per run and
seven hundred daily lines saying nothing happened would bury the ones that
matter:

```bash
systemctl list-timers miles-wifi.timer
journalctl -u miles-wifi.service -n 50
```

**Every unit is versioned under `systemd/`** and installed by copying to
`/etc/systemd/system/`. That became true on Sep 15 2026; before then only the
`miles-health` pair was in the repo and the three long running services existed
nowhere but `/etc`, which meant a reinstall rebuilt them from memory.

`systemd/` is a copy, not the running configuration, so the two can still
diverge. What keeps them honest is checking, not hoping:

```bash
for u in miles-voice miles-server miles-tunnel miles-health miles-wifi; do
    diff -q "/etc/systemd/system/$u.service" ~/miles/systemd/"$u.service"
done
```

The tmpfs mount for `build/` is a unit too, since Sep 25 2026, and is checked the
same way:

```bash
diff -q /etc/systemd/system/home-theycallmelee-miles-build.mount \
        ~/miles/systemd/home-theycallmelee-miles-build.mount
findmnt ~/miles/build    # tmpfs, or build/ is back on the SD card
```

Editing under `/etc` and forgetting to copy back is the drift this invites.
Change the repo copy first, then install it.

```bash
sudo systemctl status miles-voice miles-server miles-tunnel
sudo systemctl restart miles-voice
journalctl -u miles-voice -f
journalctl -u miles-voice -n 50
```

Use these operator commands only within separately approved production scope. See [Engineering sessions](SESSION_START.md#authorized-pi-sessions).

## Cloudflare tunnel

Tunnel name: miles. Routing changes happen at https://one.dash.cloudflare.com
under Networks > Tunnels > miles > Public Hostnames.

Active routes:
- miles.lethanial.com to http://localhost:8000 (primary)
- api.lethanial.com to http://localhost:8000 (legacy fallback)

Domain lethanial.com registered through Cloudflare. Free Zero Trust tier.

## SSH configuration

**Read the effective config with `sudo sshd -T`. Never by reading a file.**

```bash
sudo sshd -T | grep -iE "^(passwordauthentication|permitrootlogin|allowusers|pubkeyauthentication)\b"
```

Expected on this Pi, as of Sep 15 2026:

```
passwordauthentication no
permitrootlogin without-password
allowusers the-owner
pubkeyauthentication yes
```

The reason a file is not good enough is that the config is assembled from
several, and the assembly rule is the opposite of what almost everyone assumes.

`/etc/ssh/sshd_config` line 12 is:

```
Include /etc/ssh/sshd_config.d/*.conf
```

That include is at the **top** of the file, not the bottom, and **sshd takes
the first value it finds for any keyword and ignores every later one**. There is
no last write wins here and no override semantics. First occurrence is the
value, so:

- The drop in directory beats the main file, because it is included first.
- Within the directory, files are read in lexical order, so a **lower numbered
  file wins**.

Which makes the current state read backwards until you know the rule:

| File | Sets | Wins? |
|---|---|---|
| `00-hardening.conf` | `PasswordAuthentication no` | **yes**, it sorts first |
| `50-cloud-init.conf` | `PasswordAuthentication yes` | no, sshd already has a value |

`00-hardening.conf` is numbered the way it is for exactly one reason: to sort
ahead of `50-cloud-init.conf`. That file is **managed by cloud-init and may be
regenerated**, so editing it to say `no` is not a fix, it is a change waiting to
be reverted by something that does not know why it mattered. Winning on sort
order is durable in a way that editing a generated file is not.

`AllowUsers the-owner` is the exception to all of this: it lives in
`/etc/ssh/sshd_config` itself, at line 59, because nothing in the drop in
directory sets it and first occurrence therefore still finds it.

After any change, test before reloading, because a config that fails to parse
takes sshd down and this is a headless machine:

```bash
sudo sshd -t && sudo systemctl reload ssh     # -t validates, reload applies
sudo sshd -T | grep -i passwordauthentication # confirm what actually took
```

Keep a second session open while doing it. Why this is not a theoretical
concern is in [INCIDENTS.md](INCIDENTS.md#one-deauth-cost-21-hours-offline-and-9-hours-exposed-sep-14-2026).

## Tailscale

Third way to reach the Pi, added Sep 15 2026 after the incident below. The
other two are the LAN and the Cloudflare tunnel.

| Path | Reaches | Requires |
|---|---|---|
| LAN | `miles.local`, port 22 only | being on the same network |
| Cloudflare tunnel | miles.lethanial.com, the FastAPI app | nothing, it is public |
| Tailnet | `miles` at `192.0.2.10`, any port | being on the tailnet |

```bash
tailscale status          # who is on the tailnet
tailscale ip -4           # this node's address
tailscale ping <machine>  # round trip, and whether it is direct or relayed
```

**Why it is here.** The Sep 14 incident's recovery required a publicly
addressable machine, which is how three services ended up facing the internet
for nine hours. The tailnet makes the Pi reachable without any listener facing
the internet at all, so the next recovery does not have to trade an outage for
an exposure.

**Tailscale SSH is deliberately off.** `tailscale up` ran without `--ssh`, so
SSH is still governed by the hardened sshd config above rather than by tailnet
ACLs. Reaching the Pi over the tailnet still uses your key and still obeys
`AllowUsers`.

**MagicDNS rewrites `/etc/resolv.conf`** to `100.100.100.100` and adds your
tailnet's search domain. Name resolution was verified working through
it for the Anthropic, ElevenLabs and OpenWeatherMap hosts. If anything ever
starts reporting `no_dns`, this is the first place to look rather than the
router.

**The CGNAT ranges overlap, and today they do not collide.** Tailscale assigns
from `100.64.0.0/10` and this Pi's wlan0 lease is `100.70.20.218/25`, inside
that same range, with a link scope route for `100.70.20.128/25` out `wlan0`.
Both current nodes are clear of it, `miles` at `192.0.2.10` and the MacBook
at `192.0.2.11`. The failure to watch for is narrow and specific: a future
node assigned between `100.70.20.128` and `100.70.20.255` would be routed out
wlan0 from this Pi and be unreachable from here, and nowhere else.

```bash
ip route | grep 100.      # the local /25 that tailnet traffic must not land in
```

## FastAPI endpoints

REST: /auth/login, /auth/refresh, /chat, /chat/stream, /speak, /history,
/status, /status/details, /docs

Memories: GET and POST /memories, GET /memories/pending,
POST /memories/{id}/approve, PATCH /memories/{id}, GET /memories/{id}/history,
DELETE /memories/{id}, GET /memories/similar, POST /memories/similar/dismiss,
POST /memories/merge/draft, POST /memories/merge

Reminders and timers: GET /reminders, DELETE /reminders/{id}

Push: POST /push/register, POST /push/unregister, POST /push/test
Health: POST /health/sync
Device token: POST /auth/device
Phone presence: POST and GET /presence/phone

Calendar: GET /calendar/events?days=, PATCH and DELETE /calendar/events/{id}

Lists and tasks: GET /lists, GET /lists/{id}/items?include_checked=,
POST /lists/items/{id}/check, POST /lists/items/{id}/uncheck,
GET /tasks/today, POST /tasks/{id}/complete
WebSocket: /ws

`POST /speak` takes `{"text": "..."}` and streams back mp3, `audio/mpeg`,
`Cache-Control: no-store`. It is Nova's voice for a client with no speaker of
ours, added Sep 23 2026 so the iOS app can play her replies. It takes a finished
reply rather than sentences because eleven_v3 voices each request separately and
a reply synthesized piecewise changes speaker partway through; see
[VOICE_OUTPUT.md](VOICE_OUTPUT.md#the-app-asks-for-audio-of-its-own-sep-23-2026).

It runs no turn: no Claude call, no history row, no memory. The caller already
has the text. Nothing on the path touches `speak_lock` or `aplay`, so a phone
asking for audio can never stall the room speaker mid sentence. Failures are
`400` for empty text, `413` over `_SPEAK_MAX_CHARS` (2000, a billing guard, not
a safety one), and `502` when synthesis returns nothing. The `502` is possible
only because the route pulls the first chunk before the response starts; after
one byte the status is already chosen, so a failure partway through can only end
the audio early.

`/chat/stream` is the same turn as `/chat`, sent as Server Sent Events while it
is written: `event: delta` per piece, `event: stage` with what Nova is doing
while a tool runs ("Checking your calendar"), `event: reset` when what was
streamed is being dropped, then `event: done` with the finished reply, or
`event: error`.
The turn runs on a worker thread, because `ask_nova` starts its own event loop,
and it finishes whether or not the client is still listening. A comment line
goes out every 15 seconds of silence so the tunnel does not close a connection
waiting on a slow tool.

**`/ws` is broken and has been since it was written.** The handler is `async`
and calls `ask_nova`, which calls `asyncio.run` inside the loop that is already
running, so every message raises. Nothing uses it: the app posts to `/chat`.
Found Sep 14 2026, left alone rather than fixed blind; see BACKEND_TODO.md.

Auth: JWT, HS256, Authorization Bearer header. Access tokens expire after 60
minutes (`ACCESS_TOKEN_EXPIRE_MINUTES` in `auth.py`). No refresh token is issued;
`/auth/refresh` needs a token that has not expired yet.

**App endpoints, added Sep 16 2026.** Rules that are not obvious from the routes:

- `PATCH /memories/{id}` supersedes rather than rewrites, so the old wording is
  kept and linked, and the replacement is explicit and active. Editing a pending
  memory therefore approves it. Only active and pending rows can be edited;
  superseding a replaced row would fork its history. `DELETE /memories/{id}`
  still removes the row outright, which breaks the chain of anything it
  superseded. Left as it was; see BACKEND_TODO.md.
- `POST /memories` stores text as typed, explicit and active; a duplicate is 409.
- **Duplicates, Sep 28 2026.** `GET /memories/similar` lists active pairs from
  `MEMORY_SIMILAR_LIST` up, older as `a`, minus pairs he kept both of.
  `POST /memories/similar/dismiss` `{a_id, b_id}` is keep both, stored in
  `memory_pair_dismissals` and shared with `memory.py keep-both`.
  `POST /memories/merge/draft` `{a_id, b_id}` returns `{content, drafted}` and
  stores nothing; `drafted` is false when the model was unreachable and the
  content is the longer memory. `POST /memories/merge` `{keep_id, drop_id,
  content}` supersedes keep_id and deletes drop_id in one transaction; drop_id
  may be pending, which is how a pending fact replaces the one it updates. 404
  unless both are current and different. `GET /memories/pending` items carry
  `similar_to` (`{id, content, similarity}` or null). These routes are declared
  before the `/memories/{id}` ones: FastAPI tries routes in order and "similar"
  in the id's place would fail validation rather than fall through.
- `GET /reminders` lists timers too, told apart by `kind`.
- `GET /status/details` is `get_system_state` plus whether each service is
  active. The service check lives in `server.py` so it cannot change what Nova
  reads aloud.
- Calendar edits are MILES calendar only, enforced by fetching the event by id
  from that calendar. They happen at once, titles are kept exactly as typed, and
  they are **not** added to Nova's spoken undo, which groups changes by
  conversation turn. Google failures return 502 with Google's message, so an
  expired token never reads as an empty week.
- **Lists and tasks, Nov 13 2026.** The app reads and taps; adding stays voice
  only. Every route goes through the same `database.py` functions as the
  tools, so a tap and "check off eggs" leave the same row.
  `GET /lists` is `[{id, name, unchecked}]` by name, a list with nothing left
  on it included at zero. `GET /lists/{id}/items` is `[{id, text, checked,
  checked_at, created_at}]`, unchecked only, in the order added;
  `include_checked=true` adds the purchase history after them, most recent
  first. A missing list is 404.
  `POST /lists/items/{id}/check` answers `{"checked": true}` and
  `.../uncheck` answers `{"checked": false}`. **Both are idempotent:** checking
  an item that is already checked is 200 and keeps its first `checked_at`, and
  unchecking sets `checked` back to 0 and clears `checked_at`. Only an item that
  does not exist is 404, so a retry from the phone never reads as an error.
  `GET /tasks/today` is `{day, tasks: [{id, text, recurrence}]}`. `day` is the
  4am day (`DAY_STARTS_AT_HOUR` in `config.py`): at 1am it is still
  yesterday's date, and the app should show it rather than leave him
  wondering why today's vitamins read as done. `POST /tasks/{id}/complete` is
  `{"completed": true, day}`, 404 for a task that is missing or archived.

## Environment variables

The services read `~/miles/.env` (gitignored, mode 600) through systemd
`EnvironmentFile`, and `config.py` loads the same file for anything run by hand.
`~/.bashrc` also exports ANTHROPIC_API_KEY, WEATHER_API_KEY (unused since Nov 21 2026) and FISH_API_KEY, but
only interactive shells see it; no service does.

`~/miles/.env`:
- MILES_PASSWORD_HASH
- MILES_JWT_SECRET
- ANTHROPIC_API_KEY
- WEATHER_API_KEY (unused since weather moved to WeatherKit on Nov 21 2026; safe to delete)
- ELEVENLABS_API_KEY
- FISH_API_KEY (retained for rollback only)
- OURA_CLIENT_ID, OURA_CLIENT_SECRET
- APNS_TEAM_ID, APNS_KEY_ID, APNS_KEY_PATH (one key, "MILES Pi", for APNs, WeatherKit and Maps; the .p8 lives in ~/.miles-keys, mode 600; see
  [Push notifications](#push-notifications-oct-30-2026). Push is off until all
  three are set. `APNS_BUNDLE_ID` defaults to `com.Lethanial.Nova`)
- HEVY_API_KEY (from Hevy's developer settings; needs Hevy Pro. A static key,
  no OAuth and nothing to refresh)
- PROWL_URL, PROWL_TOKEN (the job tracker's MILES surface. The token must match
  `MILES_SERVICE_TOKEN` on the Prowl droplet, and Prowl answers a mismatch and
  an unset token with the same 401, so check both sides)

The voice id used to live here. It moved to config.py: a voice id is neither
secret nor deployment specific, and keeping it in a gitignored file meant voice
changes carried no history. `ELEVENLABS_VOICE_ID` is now unused and can be
deleted from .env.

### OAuth tokens

Two outside services hold a standing grant, each stored as a token file in
`data/`, gitignored and mode 600. Never give a credential a fallback value in
source: `oura_auth.py` briefly carried the real client secret as a default.

- `data/token.json`: Google Calendar. Created by `python3 scripts/google_auth.py`
  from `credentials.json`, the OAuth client, also gitignored and 600. Refreshed
  in memory on use and not written back.
- `data/oura_token.json`: Oura. Created by `python3 scripts/oura_auth.py`.
  Refreshed under a file lock and saved by write then rename, because voice and
  server are separate processes sharing one token.

**If the Google Cloud OAuth app is still in Testing, Google expires its refresh
tokens after seven days**, and every calendar tool starts failing with an auth
error. Moving the app to In production removes the limit; for a personal app the
unverified warning screen can be clicked through.

## Reminders are fired by a poller, not by a thread

Changed Sep 6 2026. `set_reminder` used to write a row and then spawn a
`threading.Thread` that slept until the due time and fired from there.

**That made the thread the state and the row a record of it.** The row survived
a restart and the thread did not, and nothing scanned the table at boot, so
every pending reminder was silently dropped by any deploy or crash. With
`Restart=always` on the unit, both are routine. A reminder set for tomorrow
morning simply never happened, and the row sat at `completed = 0` forever with
nothing to distinguish it from one still waiting.

It had not bitten yet only because every reminder ever set was a one minute
test that fired before anything restarted.

`actions.poll_reminders` now reads `reminders` every `REMINDER_POLL_S` and
fires whatever is due. **There is no boot rearm, which is the point:** nothing is
held in memory, so a restart is just the next poll. `start_reminder_poller` is
called once from `voice_main.py`.

**Only the voice loop polls.** Both processes can create reminders and exactly
one may deliver them. A poller in the server would race for the same rows, and
the claim below would keep that correct while the alert landed in a queue
nothing drains.

**This fixed a second bug for free.** A reminder set through the app used to
spawn its thread inside the uvicorn process, so the alert queued into *that*
process's `alerts._pending`. `server.py` never calls `take_for_speech`, and
`brain.py` only folds, so it was delivered only if another chat message arrived
inside the 15 second fold window, and otherwise lost without even reaching
`alert_log`. Under the poller the row is created by whichever process and fired
by the voice loop.

**Completion happens before the alert is queued, deliberately.**
`complete_reminder` returns whether it changed a row, so the UPDATE doubles as a
claim and two passes cannot both win the same reminder. Firing first would be at
least once, whose failure mode is announcing every twenty seconds forever if
completion keeps failing. Claiming first is at most once, whose failure mode is
losing one reminder if the process dies in the microseconds between the commit
and the in memory append. The second is rarer and far less bad.

**Completion is by id.** The old code matched on `content AND due_at`, so two
reminders agreeing on both were closed by a single firing and only one was ever
spoken.

**A due time in the past is stored and announced, not dropped.** It is a bug
when it happens, almost always the clock guidance being ignored, and `alerts.py`
argues that silent non delivery is the worst available outcome. Past
`REMINDER_LATE_S` (1 hour) the wording says it came due while he was away,
because delivering a four hour old reminder as though it had just fired makes
the clock look broken.

**Timers are still in memory threads and do not survive a restart.** They are
not persisted at all, so there is no table and no record one ever existed.
Making them durable is a separate decision, not an oversight.

> **Correction (Sep 16 2026).** That decision is now made: timers are rows in
> `reminders` with `kind = 'timer'` (migration 24), fired by the same poller.
> The in memory version had a second cost this paragraph did not name: a timer
> set from the app slept in `miles-server`, whose alert queue nothing drains, so
> it never went off at all, the exact bug reminders had until Sep 6. The poll
> interval was lowered for timers, which are set to the second; the value is in
> CLAUDE.md. "Cancel the timer" now works by voice, because the row's text says
> timer.

`REMINDER_POLL_S` and `REMINDER_LATE_S` are defined in `src/actions.py`, not
in `config.py`.

## Push notifications (Oct 30 2026)

Reminders and timers used to be heard only in the room. The reminder poller now
also sends each one to his phone through Apple's push service (APNs), after the
room alert is queued and on its own thread, so Apple being slow cannot make a
timer late. `PUSH_KINDS` in `config.py` says which kinds go; the module is
`src/push.py`.

**One time setup, by hand:**

1. developer.apple.com, Certificates, IDs and Profiles, Keys, add one with Apple
   Push Notifications service ticked. Download `AuthKey_XXXXXXXXXX.p8`. Apple
   allows that download once. The ten characters in the name are the key id.
2. The team id is under Membership details. Do not copy it from the Xcode project:
   that is whichever team the app was last signed with.
3. Put the `.p8` somewhere gitignored, for example `~/miles/data/`, mode 600, and
   add `APNS_TEAM_ID`, `APNS_KEY_ID` and `APNS_KEY_PATH` to `.env`.
4. `pip install --user -r requirements.txt` for `h2` (HTTP/2, the only transport
   APNs accepts) and `cryptography` (what signs the token), then restart both
   `miles-server` and `miles-voice`. The poller lives in voice; the register and
   test routes live in the server.
5. In the app, Settings, Send Test Notification.

**Sandbox against production.** A build run from Xcode is signed for Apple's
sandbox host and a TestFlight or App Store build for production, and a device
token only works against the host that issued it. The app reports which one it
is when it registers and the Pi sends each token to its own host. A phone with
both builds installed is two rows.

**When a push does not arrive**, start with `POST /push/test`. A `503` lists the
settings still missing. A `502` means Apple refused, and the reason is in
`journalctl -u miles-server`:

| Reason | Meaning |
|---|---|
| `BadDeviceToken` | The token is for the other host, or another app. The phone registers again on its next launch |
| `Unregistered` (410) | The app was deleted. The row is deactivated |
| `InvalidProviderToken` or `ExpiredProviderToken` | Wrong team id or key id, or the key was not made with APNs ticked |
| `DeviceTokenNotForTopic` | `APNS_BUNDLE_ID` is not the app's bundle identifier |

`sqlite3 data/miles.db "select environment, active, last_failure from push_devices"`
shows what the Pi holds, including why a token was switched off. Apple says a
push was accepted, never that it was shown; a phone with notifications turned off
in iOS Settings accepts it and says nothing.

The provider token (a signed JWT) is cached 45 minutes. Apple rejects one older
than an hour and also one minted more often than every 20 minutes, so signing a
new one per push would be refused within a few reminders.

## Health from the phone (Oct 30 2026)

The Pi cannot read HealthKit. The Nova app reads two weeks of steps, active
calories, body weight and workouts when it opens, and posts them to
`POST /health/sync`. `get_health_summary` reads that copy and says how old it
is: a step count at four in the afternoon from a sync at nine is a wrong answer
if it is read as live. Each day sent replaces the stored day whole, so a reading
deleted in Health disappears here too. Every number is bounded at the endpoint
because they are read back aloud.

Since Nov 21 2026 (migration 38, `health_hours`) the app also sends the last
two days of steps hour by hour, and "today" means his waking day: from the end
of his last main sleep on the Oura ring (`oura_tools.last_wake`), or from 4 AM
when the ring has no recent wake time. The tool returns
`iphone_steps_since_waking` beside `iphone_steps_since_midnight`, so a question
at 12:49 AM is no longer answered with the 27 steps since midnight.

`get_oura_sleep` now answers the way a person would: about how long, from when
to when, time awake in bed, naps since, a one word rating and how the night
compares with his median over two weeks. Score, efficiency, deep, REM, heart
rate and HRV sit under `if_he_asks_for_detail`.

Oura also reports steps and active calories. The tool's fields say `iphone` so
the two are not read as one. What only the phone has is body weight over time and
the workouts Apple records, like a run with its distance.

## The device token and the geofence (Nov 2 2026)

The phone writes two things while it sits in a pocket: geofence crossings and
Health data. A login lasts an hour and renewing it takes Face ID, so those writes
would mostly be refused. `POST /auth/device`, called with a full login, returns a
180 day JWT carrying `scope: device`.

**The rule that keeps it safe:** `get_current_user` refuses any token with a
scope, so a device token opens nothing a login protects. Only `get_device_user`
accepts it, on `POST /presence/phone` and `POST /health/sync`. It cannot mint
another device token. Rotating `MILES_JWT_SECRET` revokes every token at once.
`tests/test_device_token.py` uses real signed tokens, and is mutation tested:
removing the scope refusal fails three of its tests.

`POST /presence/phone` takes `{"state": "home" | "away", "at": <the phone's
time>}` and logs it to `phone_presence` with the arrival time beside it. The
latest state is chosen by the phone's time, since iOS can deliver an older
crossing after a newer one. **Logged only.** Nothing reads it until a few days of
rows show how late and how reliably iOS reports a crossing; compare `at` with
`received_at` for the lateness.

The geofence itself is in the app (`LocationService.swift`): CLMonitor, a 150 m
circle set from Settings while at home, Always location. Only home or away leaves
the phone, never coordinates.

## Related

- Why a failed turn must not kill the voice loop, and why the boundary is not in `brain.py`: [BRAIN.md](BRAIN.md#failure-boundaries)
- What broke and how it was found: [INCIDENTS.md](INCIDENTS.md)

## Deploy step: the server warms its embedding model

`miles-server` loads the embedding model in a background thread when it starts (`server._warm_embeddings`), about 7 seconds on the Pi (5 to import `sentence_transformers`, 1.3 to load the model). Until it finishes, the first app turn that needs memory retrieval pays whatever is left. Before this existed, the first app turn after every restart took about 10 seconds (Nov 28 2026: "What's on my list for today" took 9.8 s).

**After every deploy that restarts `miles-server`, add these steps to the deploy plan:**

1. Wait for `Embedding model ready.` in `journalctl -u miles-server` (about 7 seconds after the restart). `Embedding model unavailable, retrieval is keyword only` means the load failed: look at why before going on.
2. **Backstop: send one throwaway question from the app,** a plain one such as "what's the weather", before he uses it. It does the same work a first real turn would, so a failed or still running warm-up costs the throwaway turn and not his. The turn is recorded in `timing_log` (`turn_type = 'app'`, with `intent_ms`, `retrieval_ms`, `claude_ttft_ms`, `tool_ms` and `second_ttft_ms`), so a slow one can be read from the table.

The harness scenario `list-today-fast-after-a-restart` checks the same thing with a limit of 4 seconds.

## Deploy step: the Mac's nightly backup verifier pin

The Mac's pull (`scripts/backup_pull.py` in the Mac repo, launch agent `com.lethanial.miles-backup-pull`, daily at 04:40) executes a local, pinned copy of the Pi's `src/nightly_backup.py` to verify each set, and refuses to run if the file or its hash no longer matches. The pin is `~/.config/miles-evallo/backup_verifier.json` (`path` is a Mac path, `sha256` the file's hash) and the file is `~/.config/miles-evallo/nightly_backup.py`, both mode 600.

**Whenever a deploy changes `src/nightly_backup.py`, add these steps to its deploy plan, after the deploy and before the next 04:40:**

1. Copy the deployed file to the Mac and compare it with the Pi's: `ssh miles-pi 'sha256sum ~/miles/src/nightly_backup.py'` must equal the hash of the copy.
2. Replace `~/.config/miles-evallo/nightly_backup.py` with it (mode 600) and set `sha256` in `backup_verifier.json` to the same hash.
3. Run one manual pull with the launch agent's interpreter, not the system `python3` (which has no `httpx`, so the report step fails after the copy):
   `~/PersonalProjects/miles-evallo-mac/.venv-evallo/bin/python -I ~/PersonalProjects/miles-evallo-mac/scripts/backup_pull.py`
   Expect `<set name> verified` or `already verified`, exit 0, and a `POST /agent/jobs/report 200` in the Pi's `miles-server` journal. `pull configuration invalid` means the pin or the copy is wrong.

The Pi side needs `data` and `data/backups` to be mode 700 (the code rejects group or other write), and the watchdog raises one alert a day, then clears it, if the markers or modes are wrong.

## Restore from a nightly backup

Nightly sets are under `data/backups/nightly/` on the Pi and
`~/miles-backups/nightly/` on the Mac. Treat the whole set as confidential.
From a trusted backend checkout, pick the newest complete set that passes
`python3 scripts/nightly_backup.py --verify <set-dir>`. This command checks
hashes and restores a scratch database using SQLite alone. It loads no
application configuration and does not contact notification providers.
A database only salvage set is incomplete and needs a separate recovery decision.

### Enable monitoring and handle clock failures

During a separately approved rollout, configure the installed watchdog unit
with `MILES_BACKUP_MONITORING` set, as in the checked in service. Confirm the
running scheduler uses that unit. Run
`python3 scripts/nightly_backup.py --enable-monitoring` as the backup service
account before enabling the backup timer or the Mac pull. It writes matching
private start records at `data/.nightly-backup-enabled` and
`data/backups/nightly/.monitoring-since`, both outside SQLite. Preserve both.
The watchdog detects missing or damaged records even if the entire backup
directory disappears. Restore a lost record from a verified copy or recover
activation explicitly with the owner's approval. Repeating the enable command
with intact records preserves the original start time.

Age based pruning on the Pi requires both a valid manifest age and evidence
that the exact verified manifest has been present for fourteen elapsed days
on the current Linux boot clock. A reboot or missing witness state restarts
the observation period and may keep additional copies. Wall clock jumps
that disagree with elapsed time block pruning, preserve the published set
and report retention failure. An interrupted post publication run also
leaves a durable intent, which an idempotent retry reports as incomplete.
Before recovering from clock damage, stop the backup timer and active
service, confirm the Pi time independently and preserve the old
`data/backups/nightly/.retention-clock` privately. A separately approved
reset can archive that state and let the next run build new witnesses.
Do not edit elapsed evidence to make old sets eligible sooner.

The Pi checks directory identity through a held descriptor and anchors
publication and expiration renames to it. Avoid manual moves and permission
changes while a job is running. These safeguards protect against ordinary
interference. The backup account owns the tree and can still deliberately
alter its data, markers or directory entries.

### Prepare, replace and recover the pair

1. Obtain owner approval. Record the selected set's UTC backup time and the
   services and timers to resume. Writes since that time will be lost.
   Before any replacement, establish a writer hold that persists across
   reboot. Persistently mask the writer units, including their activation
   timers, where supported. For locally installed units that cannot be
   masked, use a temporary persistent systemd drop in for each writer
   service with `ConditionPathExists=!/etc/miles-restore-hold` in `[Unit]`,
   create that hold file, and reload unit definitions. Record exactly
   what was changed. Disable any other automatic writer outside systemd.
   Then stop the
   backup, watchdog, deployment, sessions, health, Hevy and Evallo timers and
   their corresponding active service units, where present. Stop the server
   and voice services so incoming requests and audio cannot write. A stopped
   timer does not stop an active oneshot. Check the unit states and pending
   systemd jobs, and confirm that there are no manual database writers,
   migrations or other scheduled jobs still running or able to start. Keep
   writers stopped until a complete pair is verified.
2. As the database owner, use a trusted backend checkout and a new checkpoint
   directory under an existing private, durable parent outside Git and cloud
   sync. With `DATA` the target data directory, `SET` the verified set and
   `CHECKPOINT` the new private path, run:

   ```sh
   python3 scripts/nightly_restore.py --writers-stopped "$DATA" "$CHECKPOINT" --prepare "$SET"
   ```

   Wait for the verified checkpoint before changing either live file. It
   contains both the selected database and roles and the complete rollback
   database and roles. The SQLite backup API includes committed WAL changes
   in the rollback image. The checkpoint records hashes and sizes and syncs
   both pairs before publishing. For a rebuilt Pi, transfer the verified Mac
   set through the approved private route first. An empty target records an
   empty rollback state. A partially populated starting pair requires
   separate recovery before proceeding.
3. With the same writers still stopped, run:

   ```sh
   python3 scripts/nightly_restore.py --writers-stopped "$DATA" "$CHECKPOINT" --apply selected
   ```

   The helper checks the checkpoint, removes stale SQLite sidecars once a
   rollback image is safe, and replaces the database and roles using
   separate durable renames. If interrupted between them, leave every writer
   stopped, keep the checkpoint and rerun the same command to finish the
   selected pair. To restore the original pair instead, repeat the command
   with `--apply rollback`. Both paths replay the complete pair from its
   checkpoint and verify the final hashes and permissions. Never start
   services with a mixed or unverified pair. After a crash, verify that no
   scheduled writer has restarted before replaying either path.
4. After a verified pair, lift only the restore holds and resume on owner
   approval. On restart, immediately push the Mac
   Evallo session set under the
   [permanent Evallo rule](ROADMAP.md#evallo-rules-permanent). Check `/status`,
   one authenticated request and calendar roles before resuming other jobs.
   If health checks fail, repeat the full quiescence procedure before applying
   the rollback pair. Keep the checkpoint private until recovery is accepted.
