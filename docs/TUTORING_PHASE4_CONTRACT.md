# Tutoring session follow ups (contract, revision 2)

Large tier. Approved by the owner on Nov 28 2026 with the decisions below. ROADMAP name: "Tutoring session follow ups", placed ahead of the queue by him. (The roadmap's existing "Phase 4: directions" is a different item.)

## What it does

About 15 minutes after one of his Evallo sessions ends, Nova pushes "How did Alex's session go?" with **Completed**, **Canceled, emails the family** and Skip. One tap marks it in Evallo through the Mac, which then reads Evallo again and tells him. After a confirmed Canceled, Nova asks once "Want to reschedule Alex's session?" with Yes and No. Yes adds a task "Reschedule Alex's session". Rescheduling inside Evallo is a later phase and is not built.

## Decisions (owner, Nov 28 2026)

1. Buttons are Completed and Canceled plus Skip. No No Show.
2. The reschedule question is a Pi only task add. Nothing is rescheduled in Evallo.
3. The Canceled button says it emails the family (probe result P3).
4. All nine Codex findings are folded in below. Two risks are accepted by name: **R1** and **E1**.
5. Late catch up: if the Mac was asleep, ask on wake for sessions that ended less than 6 hours ago.
6. The push tap to the home screen bug is fixed in this phase (section "Push tap bug").
7. Branch limit waived for this phase.

## Probe results (Nov 28 2026, read only, counts only)

- **P1, ids.** His rows carry a unique `_id` per occurrence, recurring or not (43 rows, 43 ids, recurring series have distinct ids). Statuses seen: `SCH`, `COMPLETED`, `CANCEL`, and `null` for a row that is not a session (no student, so never a candidate). Opening an event in Evallo's calendar makes the page request `/api/session/singleSession/<_id>`. In the dry run all four such requests carried the target id, and the page's own list response held exactly one row for (first name, date, start) and it was that id. So the writer can bind the click to the approved id.
- **P2, times.** `eventEndDate` is not the session end (it equals the start day for 40 of 43 rows). `date` is the session day at local midnight, `time.start` and `time.end` are 12 hour clock values in the row's `timeZone`. End of session = Eastern date of `date` plus `time.end`. An end not after the start, or any unparseable field, means no candidate.
- **P3, Canceled is different and it emails.** Choosing Canceled opens a dialog titled "Cancel Event": "Are you sure you want to cancel this event? Note: This action cannot be reversed. An email will be sent to all the attendees." Buttons "Back" and "Cancel". The existing runner expects the Completed dialog ("Update changes", "Yes, confirm") and stops safely on this one, so it needs a Canceled branch. Cancel cannot be undone, so it is verified only by reading `CANCEL` back.
- **P4, verification.** Completed reads back as `COMPLETED` and Canceled as `CANCEL` by `_id`. `collect` drops `CANCEL` rows by design, so verification uses its own one day read.
- Not probed because it would change Evallo: the real Cancel confirm click and its success toast. The Mac verifies by the API read, not the toast.
- Today he has no session in the next 30 days, so a live end to end run waits for the next real session.

## Rules and where each is enforced

1. **Only his sessions.** Candidates come from `evallo_sessions.collect` (pinned tutor id and name, completeness check). The Pi refuses a proposal whose id is not 24 lowercase hex, and **refuses every proposal while the Evallo filter is not active or the id is not in `evallo_verified_sessions`** (the Mac tries again on its next run, so a Pi restart delays the push, never bypasses the check). At execution the Mac re reads the row and requires `tutorId` equal to the pin.
2. **Nothing changes in Evallo without his tap.** Writes happen only in the executor, for a row the Mac claimed as `approved` with a stored choice of Completed or Canceled. Expiry is 2 hours from the proposal, no retries, a claimed request is handed out once, the Mac checks expiry again right before the click. Dry run is the default of every script.
3. **Mac asleep.** A tapped request not claimed within 5 minutes makes the Pi watchdog push once ("Marking Alex's session Completed is waiting, the Mac is not checking in. It expires at 4:40 PM"). A request claimed but not reported within 10 minutes pushes once ("the Mac took it and never reported, check Evallo"), never retried. A failed follow up job alerts through `HOURLY_JOBS` like the sessions push.
4. **Already marked.** A candidate needs `sessionStatus == "SCH"` exactly. Any other value, a null, or a value never seen means no push. The executor re reads the status and does nothing unless it is still `SCH`.
5. **One push per session, tap opens the request.** `dedupe_key = "evallo_followup:<id>"` on the unique `approvals.dedupe_key`; a Skip, an expiry or a rerun never asks again, and two runs racing is caught as a duplicate. The push carries `approval_id`, `kind: "approval"` and the category. If the request exists but no `pushed` event was recorded (the Pi died between saving and sending), the next propose call sends the push again, once the first accepted send writes `pushed`. The waiting and unreported alerts write their `approval_events` row first, so each fires at most once.
6. **Zoom attendance auto marking with Undo: later, not built.** Seams left: a `suggestion` key in the proposal payload (ignored now) and a separate executor entry that would run without a tap and record an undo window. It needs a new approval state and an Undo route, so it is its own contract.

## Accepted risks, named

- **R1, no conditional update in Evallo.** Between the executor's last status read and the click there is a window of a few seconds. If he marks the same session in Evallo in those seconds, the tap's choice overwrites it. After the click the Mac reads Evallo and reports what it shows.
- **E1, exception to "only session ids go to the Pi".** Follow ups send the student's first name, the session start and end (Eastern) and the session id in the approval payload and push text, because the phone has to say whose session. No last name, email, family details, tutor id or token. Reminders already store first names the same way. The permanent Evallo rules in `docs/ROADMAP.md` and `AGENTS.md` are amended in the same commit.

## Executor steps (Mac), every one a stop on failure

Claimed row, kind and choice valid, not expired. Read Evallo row by id: his, `SCH`, same start. Open the session in the runner and **require the page's `singleSession` id to equal the approved id** before touching the status (finding 1). Check expiry again. Choose the status. Completed uses the "Update changes" dialog, Canceled uses the "Cancel Event" dialog, each matched by its exact text, anything else stops without confirming. One attempt, no retry. Then read the row by id: `COMPLETED` or `CANCEL` matches, so report done and notify; no match or no read, report "unconfirmed, check Evallo". A script timeout after a possible write reports "may have changed" and still tries the read. A login problem goes to `/agent/login-expired` and stops.

## Approvals on the Pi

`decide` and the generic approve route refuse `evallo_status` ("choose a status"). `POST /approvals/{id}/choose` (full login only, the agent token is refused) accepts a choice that is in the payload's options, in one transaction with the status change and the audit row; Choose and Skip racing leave exactly one winner. `reschedule_offer` (created by the Pi when a Canceled is reported done, `dedupe_key = "reschedule_offer:<id>"`, options Yes and No, same 2 hour expiry) is never claimed by the Mac: Yes adds the task through the Pi's task code, then marks the request done; No marks it skipped.

## Files and repos

Branch `feature/tutoring-phase4` in each repo, from current main. Nothing merges to main, nothing deploys, no migration (046 to 050 are taken, 051 stays free; the choice lives in the payload and `approval_events`; if review finds a column is needed this contract is amended first).

- **Backend:** `approvals.py`, `server.py`, `agent_watchdog.py`, `push.py`/`config.py`, tests, README, `docs/ROADMAP.md` (new section and the amended Evallo rule), `docs/KNOWN_LIMITS.md`.
- **Mac:** `src/session_followups.py` and `scripts/session_followups.py` (new, `plan` is the default, `run --real`), a one day status read and a row reader in `src/evallo_sessions.py`, the Canceled branch and the singleSession id capture in `src/evallo_runner.py`, the claim hook in `src/stage_d.py`/`src/agent_runs.py`, `launchd/com.lethanial.miles-session-followups.plist` (every 300 seconds, not loaded), tests.
- **Nova** (from Nova `main`, not `feature/lists-tasks`): `Approval.swift`, `PushService.swift`, `ApprovalsView.swift`, `APIService.swift`, the push tap router and its logging.

## Push tap bug

Symptom: tapping a push opens the home screen, not the request. I cannot run his phone, so the cause is not confirmed from the device. The build does what can be done without it: (a) a pure function from a notification's payload, category and action to one route, with tests for every push kind including the new ones, a cold launch and a background tap; (b) the tap is stored in the router and consumed once the main view is on screen, so it cannot be lost when it arrives before the login or the tab view; (c) the three status actions open the request after deciding instead of dropping to the home screen; (d) `os_log` lines (`Nova.push`) at every hop: received, route chosen, stored, consumed, presented; (e) a simulator run with `xcrun simctl push` for the background case and for a cold launch. The phone reproduction with those logs is a step in the install plan. If it shows another cause, that is a follow up, and the report says so.

## Tests (fakes only: Alex, Jordan, `primary.fake@example.com`)

Backend: proposal validation (bad id, filter inactive, id not in the set, bad options, expired); `choose` needs a full login, refuses the agent token, an unknown choice, a second tap, an expired, skipped or generic approve; concurrent Choose and Skip; dedupe including after Skip and expiry and a race; push resent only when no `pushed` event; claim hands out once; waiting and unreported alerts fire once and not for a finished request; `reschedule_offer` only after a reported Canceled, Yes adds one task, No adds none, never claimed by the Mac; push payload holds `approval_id`, kind, category, first name only; schema version stays 50; the existing approval and watchdog tests unchanged.

Mac: candidates only his, `SCH`, ended 15 minutes to 6 hours ago; end time from `date` plus `time.end`, never `eventEndDate`; null status, unknown status, canceled, overnight and unparseable rows give none; two runs propose once; the Pi's refusal is retried next run; executor does nothing for expired, unclaimed, wrong kind, wrong choice, changed status, a different tutor, a `singleSession` id that differs; a spy proves `set_session_status` is never called by `plan`, `run`, propose or poll without a claimed approved row; one attempt, no retry; Completed and Canceled dialogs each matched exactly, anything else stops; verification match, mismatch and unreadable; timeout after a possible write; login expired; logs hold no token, cookie or id beyond 4 characters; plist parses with a 300 second interval.

Nova: builds for the simulator; route table tests for approval, agent, watchdog, login, session, status actions and the reschedule offer; cold launch and background taps keep the route until consumed; the old text approval card unchanged.

Review: `scripts/loop --tier large --contract docs/TUTORING_PHASE4_CONTRACT.md` for the backend, and the same for the Mac and Nova diffs. Codex reviewer if its window is under 80 percent and the week under 70 (15 and 59 at last check), otherwise Claude.

## What he notices day to day

- A push about 15 to 20 minutes after each of his sessions ends, with the student's first name, Completed, Canceled (emails the family) and Skip. Six sessions, six pushes.
- Tapping a button needs the phone unlocked, opens Nova on that request and shows the result. About a minute later: "Marked Alex's 4:15 session Completed in Evallo", or "could not confirm, check Evallo".
- After a Canceled: one "Want to reschedule?" with Yes and No. Yes puts "Reschedule Alex's session" in his tasks.
- Sessions he marked in Evallo himself, skipped, or ignored for 2 hours are never asked about again.
- A sleeping Mac after a tap gives one "waiting" push.
- Nothing else changes.

## Deploy (planned only, separate approval)

Written after the build: Pi backup, merge and restart following the permanent Evallo restart procedure, Mac merge, loading the new launchd job, installing the Nova build, and the phone push reproduction. Rollback: revert the merges, unload the job, the old Nova build is harmless without the Pi routes. No database restore, because no migration runs.
