# Pause, schedules, fitness tracks and the Hevy coach: contract (revision 2, draft)

Large tier. The backend and Nova each get a branch named
`feature/pause-schedules-coach`. Both open after the Nova hotfix merges and
the harness cost branch ships.

**Base and migrations (changed Nov 30 2026).** He said go on Nov 30 while SEC5
was still undeployed, so this branch starts from backend `main` c1f42ab and
deploys BEFORE SEC5, as the tasks editing branch did. Its migrations are 054,
055 and 056 (A, B, C). SEC5 renumbers its auth migration to 057 when it
rebases. Wherever this file says 055, 056 or 057 below, read 054, 055, 056.

This file amends [TASKS_CONTRACT.md](../TASKS_CONTRACT.md) and
[tasks-editing-reading-contract.md](tasks-editing-reading-contract.md).
TASKS_CONTRACT.md is updated to match before Nova builds, with every new
field and route below.

Revision 2 answers the Claude review of revision 1: 5 Blockers, 24 Should
fix and 10 Notes. The answers are marked [R].

**Personal data rule.** [R] Every seeded title, schedule, layout, lift list,
health reason and memory text lives in the private seed file. This file and
the tests use fakes: "Skill A" (a daily practice), "Run B", "Hard C" (a hard
cardio session), "Rope D", "Course E" (a language course), "Lift L1" to "L4"
(routines) and "Game G" (a game that counts as Hard C).

**Real model runs** follow the harness cost branch's rules:
- Large tier, at most $0.50 per phase for every run combined;
- text only, with no reruns;
- a hand-picked list of 15 to 18 cases that he approves with its cost
  estimate before anything runs.

## Pieces, order and dropping one

| Piece | What | Migration | Outside systems |
|---|---|---|---|
| A | Pause and resume, flexible schedules, the weekly layout, the short voice list, Bible links | 055 | none |
| B | Optional calendar placement, "schedule X" and "unschedule X" | 056 | Google Calendar, MILES blocks only |
| C | Hevy edit approvals, the progression coach, auto raise off, resume Skill A | 057 | Hevy |
| Seed v2 | The new slots, pauses, layout, lift list, Skill A record, memories | none | link checks |
| Nova | Pause section, k of n label, placement note, the Hevy card and coach cards | none | none |

Dependencies:
- **B** needs A.
- **C** needs A only for the resume of Skill A.
- **Seed v2** needs A and C.
- **Nova** needs A, B and C.
- [R] **If review leaves an unfixable Blocker in B or C,** that piece's
  commits are dropped, its migration is not applied, the seed omits its
  rows, and Nova hides its parts until the matching fields exist.
- **A** cannot be dropped alone.

## A1. Pause and resume

**Schema (055).** `pauses`:

| Column | Notes |
|---|---|
| `id` | INTEGER PRIMARY KEY |
| `target_kind` | TEXT NOT NULL, CHECK IN ('task','track','group') |
| `target_id` | INTEGER |
| `group_name` | TEXT |
| `start_day` | TEXT NOT NULL |
| `resume_day` | TEXT |
| `check_in_day` | TEXT |
| `check_in_question` | TEXT |
| `reason_private` | TEXT |
| `created_at` | TEXT NOT NULL |
| `resumed_at` | TEXT |
| `resumed_by` | TEXT: 'him', 'auto', or 'approval' |

[R] There is a unique index on `(target_kind, COALESCE(target_id, -1),
COALESCE(group_name, ''))` WHERE `resumed_at IS NULL`. Delivery bookkeeping
lives in `pause_notices (pause_id, kind CHECK IN ('headsup_reply',
'headsup_push','check_in'), delivered_at)`. That keeps undo's after-image
check off the pause row.

**Paused, computed from dates.** [R] An item is paused on day `d` when an
open pause covers it with `start_day <= d`, and either `resume_day` is null
or `d < resume_day`. A group pause covers the item when the item's `category`
is in the group. The `workouts` group is `{workout, cardio}`.
`pauses.is_paused(kind, id, d)` is the only check. It never depends on a job
having run. [R] Item and group pauses both apply: a group resume does not
end an item's own pause, and the reverse holds too.

**Effects on a paused day.**
- The item is not on the list and not due, and it is not matched for
  complete, skip or move.
- [R] Complete, reopen and skip return 409 `paused`, after `day_changed` and
  before `skipped` in the error order. PATCH (title, schedule) and DELETE
  still work.
- Archiving a paused item ends its pause with `resumed_by='him'`.
- A track keeps every pointer, and nothing advances.
- `per_week` quotas: see A2.
- Placed blocks: see B.

**Voice and chat.** These are new intent actions. Each is bound to one tool,
spoken by code, and recorded in the change log, so it can be undone.

- **"pause X for N days" or "for N weeks":** `start_day` is today, and
  `resume_day` is today plus N days (or 7N). [R] The reply names the day:
  "Paused X. It's back on Friday, December 4."
- **"pause X until <date>":** [R] the item is paused through that date and
  back the day after. The reply names both: "Paused X through Thursday. It's
  back Friday."
- **"pause X"** with no length asks "Until when?" and writes nothing.
- [R] **Pausing an item already done today** still pauses from today. Today's
  completion stays.
- **Refused, with nothing changed:** a past date, or a date more than 365
  days ahead. An item that's already paused gets "X is already paused until
  <day>. Say 'pause X until …' to change it." That change edits the open
  pause and can be undone.
- **"resume X":** ends the pause today. An item that isn't paused gets "X
  isn't paused." [R] An item whose pause has a resume action (Skill A, see C)
  is routed to that action's approval, never resumed directly.
- **"what's paused":** read only. Each item, and the day it comes back.
- **"pause workouts …" and "resume workouts"** act on the `workouts` group.
- **Matching:** the existing rule. A track and a task with the same name ask
  which one. F13 applies: timing the intent didn't capture writes nothing.

**Automatic resume.** An item is back on its resume day because pausing is
computed from the dates. At or after 04:00 that day, a job sets
`resumed_at` and `resumed_by='auto'` for the record; if it runs late, it
catches up.

[R] The heads-up:
- **In a reply:** "Back on your list today: X." (or "X and Y", or "your
  workouts") is said once, after the first reply of the day, never before a
  refusal. That writes a `headsup_reply` row.
- **By push:** a push at 08:00, when push is set up, writes a `headsup_push`
  row.

Each is sent at most once. An automatic resume can't be undone; pausing again
is the way back.

**Check-in questions.** [R]
- **When it's asked:** on or after `check_in_day`, while the item is still
  paused, and only at the end of a turn that asked nothing itself. If the
  item was resumed early, the question is dropped.
- **Delivered means:** fully spoken on voice (not cut off), or sent as text.
  Only then is the `check_in` row written.
- **"Yes":** resumes the item, or opens the Skill A approval when the item
  has one.
- **"Not yet":** asks "Until when?", and the answer sets `resume_day` and a
  new `check_in_day` three days before it.
- **Anything else** is an ordinary turn.

**Workout blocks and future schedulers.** `is_paused` and `is_group_paused`
bind any future workout scheduler, including Hevy scheduling, which is out of
scope here:
- no block on a paused day;
- future blocks removed when a pause starts;
- no missed-workout rescheduling while paused.

The coach and the deload clock also skip paused days.

**Undo** [R]
- **Undo of a pause:** removes the pause row, then asks B to place the
  item's blocks again.
- **Undo of a resume:** reopens the pause and asks B to remove the blocks
  again.
- Block outcomes are reported as in B and never block the database undo.

## A2. Flexible schedules

**Schema (055).**
- `tasks.schedule TEXT` and `tracks.schedule TEXT` hold JSON, one of:
  - `{"kind":"daily"}`;
  - `{"kind":"weekdays","days":[...]}`;
  - `{"kind":"every_n_days","n":2-30,"anchor":"YYYY-MM-DD"}`;
  - `{"kind":"per_week","n":1-6,"days":[...]}`.
- `category`: `workout`, `cardio`, `reading`, `other`, or null.
- `intensity`: `hard`, `easy`, or null.
- [R] The three columns are on both tasks and tracks.

[R] **Single source of truth.** `schedule` wins.
- A null `schedule` with `recurrence='daily'` means daily, or the 052
  weekdays when `weekdays` is set, as today.
- Writing a `weekdays` schedule also writes `weekdays`, in the same writer,
  so old code shows it on the right days.
- `every_n_days` and `per_week` items are not shown at all by old code. The
  rollback's `--pause` archives every task or track with a non-null
  `schedule`, and `--resume` brings them back.
- PATCH `weekdays` on an `every_n_days` or `per_week` item returns 409
  `schedule_kind`. A new PATCH field `schedule` takes the JSON above.

**Due days.**
- **`every_n_days`:** due when `(d - anchor) mod n == 0` and `d >= anchor`.
  A new one's anchor is today. A missed day doesn't move the anchor.
- **`per_week`:**
  - **Due:** on each allowed day of the ISO week (Monday to Sunday) until it
    has n completions that week. `days` defaults to all seven.
  - **Limits:** n can't be more than the number of allowed days, or it's
    refused.
  - **One per day:** one completion per day counts, and extras that day are
    ignored with "Already counted today."
  - **A day it isn't shown:** a completion counts when he says it ("I did
    Run B"). Matching includes hidden `per_week` items for complete only.
  - [R] **Paused days:** the week's n becomes `ceil(n * unpaused allowed
    days / allowed days)`, with a minimum of 0.
- `repeat_label`:
  - "Every 3 days";
  - "2× a week";
  - "2× a week, Mon Wed Fri".
- `daily` stays true on every recurring item.
- Later-day sections and `upcoming_daily` keep the existing rules.

[R] **The k of n field.** A new Task field, `week_count`, holds `{"done": k,
"of": n}` or null. The title never changes, so matching, `track_log` and the
voice list are unaffected.

**Voice.**
- "add X every 3 days", "add X twice a week", "add X 2 times a week on
  Mondays, Wednesdays and Fridays", "make X every other day", "make X three
  times a week". Each is undoable.
- "every other Sunday" and monthly still ask and write nothing.
- F13 holds.

**The weekly layout (055).** `week_plan`:

| Column | Notes |
|---|---|
| `id` | |
| `weekday` | INTEGER 1-7 |
| `position` | INTEGER |
| `item_kind` | CHECK IN ('hevy_routine','task','track') |
| `item_id` | INTEGER, for a task or track |
| `routine_id` | TEXT, for Hevy |
| `routine_title` | TEXT, the last seen title |
| `body` | TEXT CHECK IN ('upper','lower','full') |
| `after_position` | INTEGER, for an item planned after another that day |
| `alt_group` | TEXT |

[R] Rows point at ids. A Hevy routine is matched by `routine_id`, and its
title is refreshed whenever routines are read.

- **Editing:** "move Run B to Thursday" moves its layout row and adds that
  weekday to its `per_week` days. It's recorded in the change log and can be
  undone.
- **"what's my week":** read only.
- **A `per_week` item** shows on every allowed day, as above. The layout only
  orders placement and the list.
- [R] **The hard day rule.** An item with `intensity='hard'` is never due on,
  and never placed on, the day before a day whose layout has a `body='lower'`
  routine: that day is removed from its allowed days for that week. There's
  no moving and no rescheduling. If the rule leaves no allowed day in a week,
  the item shows on its planned day with the note "This breaks the no hard
  session before legs rule." Owner rule: move, don't skip. The removed day
  never makes the quota fall, because the allowed days shrink and n stays.
- **An `alt_group` row** lets a day hold alternatives. "I played Game G", by
  matching the group's alternatives, completes that week's `alt_group` item
  once. If the week's quota is already met, it says "Already counted this
  week." An item with no `alt_group` isn't affected.

## A3. The short voice list

[R] On the voice channel, "what's on my list" counts only the pending items:
- 0 items: "Nothing left today."
- 1 to 3 items: names them all.
- More than 3: "Seven left today: A, B, C, and four more."

The text channel and the Tasks tab keep the full list. This replaces the
voice wording of that row in the editing contract.

## A4. Bible links

[R] Links are built from `assignment`, never by parsing the title.
- **Proverbs and Bible chapter tasks** link to
  `https://www.bible.com/bible/116/<USFM>.<chapter>.NLT`, with kind
  `youversion` and label "Open in YouVersion". USFM codes come from a fixed
  table of the 66 books.
  - Probe (Nov 29 2026): bible.com answers 403 to scripted requests, so the
    link can't be checked from the Pi. It's a universal link the YouVersion
    app opens when it's installed, and the phone check verifies it.
- **The overview task** links to
  `https://www.youtube.com/results?search_query=BibleProject+overview+<Book>`
  (URL encoded), with kind `youtube` and label "Find on YouTube".
  - Probe: no scriptable source maps a book to its video.
  - Owner decision: a search link, which can't name a wrong video.
- **Kind `youversion`** is new. An older Nova treats an unknown kind as a web
  link and opens it in Safari, which is acceptable.
- TASKS_CONTRACT's "every other task has a null link" is updated.

## B. Optional calendar placement

**Schema (056).**
- On tasks and tracks:
  - `placed` INTEGER NOT NULL DEFAULT 0;
  - `window_start` and `window_end`, as "HH:MM";
  - `duration_min` INTEGER.
- `placements`:

  | Column | Notes |
  |---|---|
  | `id` | |
  | `item_kind` | |
  | `item_id` | |
  | `day` | |
  | `event_id` | |
  | `starts_at` | |
  | `ends_at` | |
  | `state` | CHECK IN ('active','removed') |
  | `created_at` | |
  | `updated_at` | |

  [R] A unique index on `(item_kind, item_id, day)` WHERE `state='active'`.

**What gets placed.**
- **Only items with `placed=1`.** "schedule X" asks "How long does it take?"
  when `duration_min` is null. [R] `placed` is set only once the duration is
  known.
- **"unschedule X"** clears it and removes X's future blocks.
- **Recording:** both are recorded in the change log and can be undone.
  Placement runs themselves never write `task_changes` rows, so they never
  block his undo.

**Reconciling, never re-creating.** [R] One function, `reconcile(day)`, runs
for each day from today to two days ahead:
- **The target:** the set of (item, slot) pairs the rules below choose.
- **An active placement with the same slot:** left alone.
- **Same item and day, different slot:** that event is moved.
- **An active placement whose item no longer qualifies** (done, paused,
  archived, unplaced, removed, or sent to the backlog): its event is deleted
  and the row marked `removed`.
- **A qualifying item with no placement:** a new event is created.

Events go through the guarded MILES-only path, one write at a time per event,
as today. Evallo and other events are only ever read.

**When it runs.** [R]
- at the 04:00 task day;
- after a change to a placed item, the layout or a pause;
- after a calendar sync that brought a change to a non-MILES event. Its own
  writes never trigger it, because MILES events are excluded from the trigger.

A run that finds nothing to do writes nothing. Runs during the day place
only slots that start after now plus 15 minutes.

**Where.**
- **Window:** the item's window. The default is 07:00 to 21:00 for
  `workout` and `cardio`. [R] Other items have no default window, so they
  can't be placed until he gives one ("schedule X between 6 and 8"). F13
  applies.
- **Busy:** these are avoided:
  - every busy event on his calendars, his classes included;
  - his sleep;
  - other workout and cardio blocks;
  - the wind-down block.
- **Sleep:** [R] the stored bedtime and wake defaults in config. Oura gives
  past sleep only, so it isn't used for tonight.
- **Choice:** the earliest free slot of the right length.
- **Never:**
  - two workout or cardio blocks with less than 60 minutes between them;
  - a `hard` item ending less than 3 hours before bedtime.
- **"After":** [R] an item whose layout row has `after_position` goes right
  after that row's block that day. Lifts aren't placed by MILES, so this
  works only when the earlier item is a placed MILES item or a calendar event
  titled with the routine's name. Otherwise it's placed normally.
- **No slot:** no block. [R] A new Task field `placement_note` reads
  "Couldn't find a time today." This isn't a refusal.
- **`has_block`** is true when the item has an active placement today.

**Block outcomes.** [R]
- **Create and delete:**
  - success: done;
  - failure or time-out: read back by searching the event id or the MILES
    tag, and record `created`, `not_created`, `removed`, `not_removed`, or
    `unknown`;
  - a placement left `unknown` is retried by the next `reconcile`.
- **Moves** use the existing outcomes.
- **Database writes** never wait on Google, and a Google failure never
  undoes them.

## C. Hevy edit approvals and the progression coach

**Probe (Nov 29 2026, read only).**
- `GET /v1/workouts`: each workout has `id`, `routine_id`, `start_time` and
  `exercises`. Each exercise has `exercise_template_id`, `title`, `notes` and
  `sets`; each set has `type`, `weight_kg`, `reps`, `duration_seconds` and
  `rpe`. `rpe` was never filled in.
- Routines carry each set's `rep_range` start and end, plus `rest_seconds`,
  `superset_id` and notes.
- `PUT /v1/routines/{id}` replaces the whole routine. It was used
  successfully on Nov 29.
- Templates have a `type` (logging kind), not equipment.

**Auto raise off** (owner decision).
- `hevy_progress.run` no longer writes to Hevy. The timer produces
  suggestions only.
- [R] **Rollback** disables writing the old way too: the deploy plan's
  rollback runs `sudo systemctl disable --now miles-hevy.timer` before old
  code starts, and re-enables it only once the new code is back.

**Approval kind `hevy_routine_edit` (057).**
- **Schema.** [R] If approvals has a CHECK on `kind`, 057 rebuilds the table
  in one transaction, keeping every row and id. The rehearsal covers it. New
  columns:
  - `detail TEXT`, the full before and after, up to 60,000 characters;
  - `payload TEXT`, JSON with the proposed operations and the full routine
    snapshots read at proposal time;
  - `expires_at TEXT`.
- **Size limit.** [R] A proposal whose before and after would be longer
  than that is refused when it's proposed, and split into one card per
  routine. A diff is never cut off.
- **Expiry.** [R] By kind:
  - an edit he asked for: 2 hours;
  - coach cards: 7 days;
  - deload return and note-revert cards: no expiry until acted on.

  A coach card that expires is offered again with the next workout if it
  still applies.
- **Claiming.** Only the Pi creates and claims this kind. The Mac's claim
  query excludes it by kind.

**Apply** [R]
1. Read each routine fresh.
2. Compare every field of the fresh routine with the snapshot in `payload`:
   - title, notes and folder;
   - each exercise's template, superset, rest and notes;
   - each set's type, weight, reps, rep range, duration and distance.

   Any difference means: "Your routine changed in Hevy since this was
   proposed. Nothing was changed." No write happens, and it offers to propose
   again.
3. Back up to `data/hevy_backups`, with mode 600, kept 90 days.
4. Build the PUT body from the fresh routine with only the proposed
   operations applied, keeping every other field as read.
5. PUT.
6. Read it back and compare every field with the intended result.
   - **On a mismatch:** PUT the backup, read it back again, and report "Hevy
     didn't save <routine> as planned. I put it back as it was." If even that
     fails: "Hevy didn't save <routine> as planned and I couldn't put it back.
     The backup is <file>."
   - **Only on a full match:** "Updated <routine>. Refresh routines in the
     Hevy app."
7. A card with several routines applies them in order and stops at the first
   failure. It reports exactly which routines are updated, which were put
   back, and which weren't tried. Applying the same card again is refused as
   already used. A fresh proposal skips routines that already match the
   target, so it's idempotent.

**The edit tool.** `edit_routine` (voice and chat) creates a
`hevy_routine_edit` card instead of asking for a spoken yes:
- It stays EXTERNAL_WRITE.
- It replies "I've put the change in Nova for you to approve."
- A batch edit makes one card, subject to the size split.
- Several template matches still ask which one.
- A Hevy timeout, a 401 or a rate limit during apply reports what happened
  and changes nothing more.

**The progression coach.** It runs from the existing `miles-hevy` timer,
every 15 minutes, once per new workout, recorded in `hevy_progressions`. A
workout logged on a paused day, or with a null `routine_id`, is recorded and
skipped. Exercises not in the routine are ignored.

- [R] **Inputs.**
  - The rep range is the routine set's `rep_range`. Sets without one use
    `reps` as the target.
  - Equipment comes from the exercise title's suffix: (Barbell), (Dumbbell),
    (Machine), (Cable), or none for bodyweight. A `lift_overrides` table in
    057 holds `template_id`, `equipment` and `one_rir`. The seed fills the
    1-RIR lifts there.
  - The body side comes from the routine's `week_plan` row. With no row, or
    `full`, the upper increment is used.
  - Weights are converted at 0.45359237 kg per lb and rounded to the lift's
    step.
- **Double progression.** Every working set reached the top of its range
  with logged reps. The suggestion is the next weight:
  - +10 lb on a lower-body barbell lift;
  - +5 lb on an upper-body barbell lift;
  - the next dumbbell size for dumbbells, using the existing
    `hevy_progress._increment`;
  - the existing step for machines and cables.
- [R] **1-RIR lifts.** Progress is the same signal: the top of the range at
  the planned effort. The difference is in stalls. A session where every
  working set is within one rep of the top doesn't count toward a stall, and
  it doesn't reset the stall count either. It's skipped.
- **Stall.** Three counted sessions in a row at the same weight, with no rise
  in total working reps and no top of the range. [R] In order:
  1. A note card, not a Hevy edit: "Lift X has stalled 3 sessions. Check
     sleep and food this week." It's text only and dismissed with OK.
  2. If the next counted session still stalls, two separate cards he can
     approve one at a time: a 10% reset rounded to the step, and a variation
     swap listing up to three templates with the same main muscle. Approving
     the swap opens a choice of which one.
- [R] **Deload.**
  - **Triggers:** at least half of the coached exercises stalled at once, or
    6 weeks of unpaused training since the last deload or since coaching
    started. Declined, it's offered again at 8 weeks.
  - **The card:** one card, one week long. It shows every routine with half
    the working sets (rounded up) at 80% weight, rounded to the step. It
    snapshots the full pre-deload routines into `payload`.
  - **During the deload week:** no stalls are counted and no coach cards are
    made.
  - **Getting out:** the card is made when the deload is approved. It sits
    with no expiry until 7 days later, when it's offered first: "Put your
    routines back as they were before the deload." It restores the snapshot.
    If he changed a routine during the week, that routine's restore is shown
    as a diff from what's there now, not overwritten blind.
  - **Never automatic:** nothing returns to normal without his tap.
- [R] **Granularity.** Every suggestion is its own card with Approve and
  Skip. A skip records a decline for that suggestion and that workout, so it
  isn't offered again for it.

**Resume Skill A** ("cleared for skill work", "resume the skill work", and the seeded
aliases). [R]

- **The record.** The saved record (seed v2, `hevy_saved_sets` table in 057)
  lists, per routine:
  - the exercises to restore, each with its full snapshot and its preceding
    neighbor's template id;
  - the placeholder exercises to remove, by template id;
  - Skill A's task id.
- **One card does it all.** It shows the full before and after, then:
  1. In each routine: insert each saved exercise right after its neighbor.
     If the neighbor is gone, insert at the saved index, capped at the end.
  2. Remove each placeholder.
  3. Skip any saved exercise already present with the same template. This
     makes it idempotent.
  4. If a placeholder is missing, the card says so, and goes ahead with the
     rest only if he approves that shown diff.
- **Order of apply.** Hevy first, by the Apply rules. The pause ends, with
  `resumed_by='approval'`, only if every routine matched. A partial result
  keeps the pause and reports per routine. Proposing again restores only
  what's missing.
- **The first week back.** [R] The restore is exact. A separate coach card,
  made once the restore succeeds, suggests about two-thirds of the last
  logged hold time and one fewer negative set for 7 days. It is a note card,
  not a Hevy edit, so the routine notes stay exactly as saved.

## Seed v2

`scripts/seed_tracks.py --file <private seed v2>`, key `tracks_v2`. It runs
once, with v1's safety: one transaction, placeholder refusal, link checks and
no migration.

[R] **Items v1 already made.** If an item already exists, v2 applies only
the fields this file adds: schedule, category, intensity and pause. That's
recorded per field in the report, and v2 never changes a title or progress.
This is the one exception to v1's skip rule. It applies only to fields
introduced in 055 to 057.

[R] **Dates.**
- A seeded pause's `start_day` is the seed day.
- A `resume_day` and `check_in_day` given as offsets ("+14 days") are taken
  from the seed day. Fixed dates are used as given.

**The saved record** goes into `hevy_saved_sets` (its own table, not
`seed_runs.report`). It's built from the backup file the Nov 29 batch wrote,
whose path is given in the seed file. It's read and checked before writing.

**What it adds:**
- tasks and tracks with schedules, categories and intensities;
- pauses with check-ins;
- `week_plan` rows;
- `lift_overrides`;
- the saved record;
- the weekly review task;
- five pending memories.

## Nova

- **The `hevy_routine_edit` card:**
  - a summary line, then the full before and after, scrollable and
    monospaced, with removed and added lines marked;
  - Approve and Skip buttons;
  - the result sentence after apply.
- **Coach cards:** the same view plus a "why" line. Note cards have OK only.
- **A "Paused" section** at the end of the Tasks tab, from a new overview
  field `paused` (a list of Task objects, each with `paused_until`). Its
  Resume button calls `POST /pauses/{id}/resume`:
  - the body is empty or `{}`, and the request takes an Idempotency-Key;
  - it answers `{"task": Task, "change_id": N}`, or `{"approval_id": N}` when
    the item resumes through an approval;
  - errors are 404 for an unknown pause and 409 `not_paused`.
- `week_count` shows as "k of n this week", and `placement_note` under the
  title.
- **`youversion` links** open with `UIApplication.open`. Without the app,
  Safari opens the chapter.

## Errors

Every refusal starts "Nothing was changed." The cases:
- pause with no length;
- a past date, or a date too far ahead;
- already paused;
- not paused;
- an unknown or ambiguous item;
- an unsupported schedule, or n out of range;
- a routine changed since the proposal;
- an expired card, or a card already used;
- resume Skill A with no saved record;
- an unknown exercise;
- a Hevy timeout, 401 or rate limit before any write.

These are not refusals, and say what happened:
- no placement slot (the note);
- a partial Hevy apply (the per-routine report);
- block outcomes.

## Tests (required before review)

**Pause**
- for N days, for N weeks, until a date (back the day after);
- no length asks;
- already paused, not paused;
- 409 `paused` on complete, reopen and skip;
- a track keeps its pointer;
- the date-computed resume works even with the job not run;
- the heads-up once per channel, never before a refusal;
- the check-in only at the end of a turn that asked nothing, dropped if
  resumed early, "not yet" asks until when;
- group and item pauses are independent;
- undo of a pause re-places blocks;
- the Skill A resume goes through the card.

**Schedules**
- `every_n_days` with an anchor, and a missed day;
- `per_week`: shown until n, the `week_count` field, the paused ceil rule,
  n greater than allowed days refused, one per day, a hidden completion
  counts;
- the hard day rule removes the day before a lower day, and notes when no day
  fits;
- Game G completes the alt group once;
- PATCH weekdays on `per_week` returns 409;
- rollback pause and resume archive and unarchive the scheduled items.

**Voice and links**
- the short voice list for 0, 1 to 3, and more than 3 items, counting only
  pending;
- links built from the assignment, including numbered books;
- the search link is encoded.

**Placement**
- reconcile is idempotent: a second run writes nothing;
- moves, not re-creates;
- removed on done, pause, archive, backlog and unschedule;
- its own events never trigger it;
- not in the past;
- no default window for other kinds;
- 60 minutes apart, hard not within 3 hours of bedtime, after-placement;
- create, delete, time-out and read-back outcomes;
- `unknown` is retried.

**Hevy approvals**
- the full-field compare refuses on any change;
- the PUT keeps unproposed fields;
- a read-back mismatch restores the backup and says so;
- a multi-routine card stops at the first failure and reports;
- already used is refused;
- oversize splits;
- the kinds' expiries;
- the Mac can't claim this kind;
- the table rebuild keeps every row.

**Coach**
- increments by side and equipment;
- kg-lb rounding;
- the 1-RIR skip;
- the stall, then the note card, then the two cards;
- deload triggers, the week's no-stall rule, the return card at 7 days, and
  the diff against changes made in the deload week;
- a decline is remembered;
- no PUT without approval;
- a paused-day workout is skipped.

**Resume Skill A and seed v2**
- an idempotent restore by neighbor;
- a missing placeholder is shown;
- partial keeps the pause;
- the first-week note card;
- seed v2 adds fields to existing v1 items only, offsets from the seed day,
  runs once, and refuses placeholders.

Acceptance scenarios go in `tasks.toml`, `tracks.toml` and a new
`fitness.toml`, and the hand-picked run list comes from these.

## Out of scope

Hevy workout scheduling and missed-workout rescheduling (only the pause rule
binding them is in scope), swim and bike (later, as data), every other week
and monthly schedules, the Hevy app's local copy.

## Amendment 1: daily steps from Oura (owner request, Nov 29 2026)

- **New track kind `metric`.**
  - Source `oura_steps`.
  - Target `target` (integer), stored in `tracks.state`. The starting target
    is in the private seed.
  - Schedule `daily`, category `other`. Steps are not `cardio` and never
    count toward a quota or the coach.
- **Title.** "Steps: <latest> of <target>" when there is a reading, and
  "Steps: no reading yet" otherwise. The reading comes from the existing
  `oura_tools` daily activity for today's task day. It is read when the list
  is built, cached for 15 minutes, and a fetch failure keeps the last value.
- **It completes itself.** When a reading reaches the target, the task is
  marked done for that day, and a `track_log` row records the reading. This
  is a system write, so it's not in his undo log. Reaching it again the same
  day writes nothing. He can't check it off by hand: complete returns 409
  `metric`, "This one checks itself from your Oura ring."
- **The evening nudge.**
  - **When:** at 19:00, or in the first voice or chat reply after it.
  - **What:** if the reading is below 75% of the target, he gets one
    suggestion: "You're at 5,200 of 8,000 steps as of 6:40 PM. A 20 minute
    walk would close most of it." It always names the sync time Oura gave.
  - **When it's skipped:** on a day with a completed `cardio` item, or a
    completed `workout` item that's planned as a run or a game; on a paused
    day; and when the reading is more than 3 hours old. For a stale reading
    the line is "Your ring hasn't synced since <time>", said only once.
  - It runs once a day, recorded in `pause_notices`-style bookkeeping as a
    `steps_nudge` kind.
- **Voice.**
  - "set my step goal to N" (1,000 to 50,000), undoable.
  - "how many steps today", read only, with the sync time.
  - "pause steps" uses A1.
- **The weekly read.** "what's my week" adds the daily average of the last 7
  readings.
- **Errors that write nothing:** a target out of range, and a manual
  complete.
- **Tests:**
  - the title with and without a reading;
  - it completes itself at the target, once;
  - manual complete gives 409;
  - the nudge under 75%;
  - the nudge is skipped after cardio, on a paused day, and for a stale
    reading, where it says the sync time;
  - the target edit and its undo;
  - the weekly average;
  - Oura fails and the last value is kept.

## Amendment 2: weekly items stay 3 days when missed (owner request, Nov 30 2026)

**Today.** An item repeating on chosen weekdays (052 `weekdays`, the A `weekdays` schedule, and
track slots such as a weekly video slot on Thursday) is on the list only on its day, and complete on any
other day returns `TaskNotDue`. A Sunday item not done on Sunday is gone on Monday.

**Change.**
- **Grace.** A `weekdays` item not completed (and not skipped) on a due day stays on today's list
  for the next 3 task days, labelled "From Sunday" (the missed day's name). It leaves the list when
  it is completed, skipped, or the grace ends, or when its next due day arrives, whichever is first.
  An item due several days a week never shows twice: the newest due day wins.
- **Completing it late** counts for the missed due day (`task_completions` row for that day, and
  the track moves on by one, as if done on time). `TaskNotDue` stays for days outside the grace.
- **Grace length** is one setting, default 3 days, stored data, not a constant per item.
- **Not covered:** `daily` (tomorrow is its next due day), `every_n_days` and `per_week` (per_week
  already stays until done for the week). One time tasks keep their own overdue rule.
- **Pause wins:** a paused item gets no grace for days missed while paused, and none for the due
  day it was paused on.
- **Nightly review and day counts:** a carried item counts on the day it is shown; done late, it
  counts for the day it was done on the list, and the missed day's count is not rewritten.
- **Voice list and Nova Today** show it with the "From <day>" label; the Nova Today row needs only
  the label (no new route): the overview carries `carried_from: "YYYY-MM-DD"` or null.

**Tests:** missed Sunday shows Mon to Wed and not Thu; done Tuesday clears it and the track moves
on once; skipped Sunday gets no grace; next due day inside the grace replaces it; paused day no
grace; complete on Thursday after the grace returns `TaskNotDue`; the grace setting changed to 1.

## Amendment 3: Nova understands looser wording (owner request, Nov 30 2026). MOVED

The full contract is in [looser-wording-contract.md](looser-wording-contract.md). It is its own
Large phase with its own $0.50 harness budget and its own hand-picked list, so it does not draw on
this file's budget.

- **Same branch and deploy:** it is built on `feature/pause-schedules-coach`, after piece A and
  before B, and ships with the pause build.
- **Who:** Fable writes and builds it. One review, of the finished build, by Codex on Astra at
  High.
- **What binds this file:** its section 3.9 says how it lives with pieces A, B and C and
  Amendments 1 and 2. Their phrasings and questions keep their own rules, and every new intent
  action B or C adds must be listed in its action table.

## Build notes for Amendment 1 (Nov 30 2026, before the review)

Built in `src/metrics.py` (the reading, the cache, the self completion, the nudge), `steps_intent.py` and
`steps_tools.py` (the goal and the read), with hooks in `tracks.py`, `database.py`, `tasks_view.py`,
`lists_tasks.py`, `nightly_review.py`, `schedules.py`, `sessions.py`, `brain.py` and `task_intent.py`.
Tests in `src/tests/test_steps.py`. Where the amendment was silent the build took the safer reading:

- **Schema, no new number.** It is folded into migration 054, which is not deployed. `tracks` is rebuilt
  there (a CHECK cannot be changed) to allow kind `metric`, with every row, id and index kept, plus two
  tables: `metric_readings (track_id, day, value, as_of, fetched_at, attempted_at)`, which is the cache, the
  last value and what the weekly average reads, and `metric_notices (day, kind 'steps_nudge')`, which holds
  the once a day bookkeeping. `pause_notices` is unchanged: its key is a pause id, and the nudge has none.
- **The title is built from the stored reading only,** never the network, so a title inside a writer
  transaction never waits on Oura. The reads happen where lists are built (the overview, the voice list)
  and in the timer.
- **A failed attempt counts for the 15 minute cache,** so a dead ring is asked once per 15 minutes.
- **Sync time.** Oura gives none on the activity row; it is the newest heart rate sample since 04:00. With
  none, no nudge is said (it must name the time).
- **Complete and reopen both give 409 `metric`.** A skipped day, a paused day and a day already logged do
  not complete themselves. The nightly review's mark done is refused with the same words.
- **One nudge a day,** from 19:00 to 04:00: the stale line counts as that day's nudge. It needs the reading
  under 75% for either line. The push (timer) and the first reply after 19:00 share the row. Since the
  review fixes it is claimed before delivery and deleted again when the delivery fails (no phone took the
  push, the reply was cut off), so the two never both say it.
- **The week.** "what's my week" adds "Steps: averaging N a day over your last K readings", from the newest
  seven stored day readings on or before today.
- **Actions.** One new intent action, `steps_goal_set`, with a row in the looser action table (no
  reference, not batchable). "how many steps today" is a code read, and "pause steps" is `pause_set`.
- **The 409 on voice** is spoken as it stands: "Nothing was changed. This one checks itself from your Oura
  ring."

## Build notes for B (Nov 30 2026, before the review)

Built as migration 055 in `src/placement.py` (reconcile, the timer, the seams),
`placement_intent.py` and `placement_tools.py`, with hooks in `task_changes.py`
(`AFTER_WRITE`), `pauses.py` (`AFTER_CHANGE`), `server.py`, `sessions.py`, `tasks_view.py` and
`calendar_tools.py`. Where B was silent the build took the safer reading:

- **Two columns and a table beyond the schema above.** `placements.outcome` records the last
  Google outcome (so `unknown` can be retried and a claimed create told from a finished one), and
  `placement_misses (item_kind, item_id, day)` records "no slot that day" for `placement_note`.
  The timer keeps its day marker and calendar hash in `task_settings` (`placement_day`,
  `placement_calendar`); only a hash is stored, never an event.
- **"Provably a MILES block."** Every event placement creates carries a private property
  `milesPlacement = <kind>:<id>:<day>`. Before a move or delete the event is read from the MILES
  calendar and must carry exactly that tag; an event without it (a nightly review block, anything
  else) is never written, its row is marked `removed` with outcome `not_ours`. The Evallo guard
  still runs on every write, and an Evallo key is refused on a new event.
- **A create is claimed before it is sent.** The active row is inserted first, so two processes
  never both create. A claimed row under five minutes old is left to the run making it; an older
  one, or an `unknown` one, is read back by its tag: found, it is adopted (extra copies with the
  same tag are deleted); not found, the row goes and the next step creates it. A write that timed
  out is never recorded as failed: with no event found it stays `unknown`.
- **Runs are serialized** across the server, voice and the timer by a lock file next to the
  database, and run on a background thread after a change, so no reply waits on Google.
- **A block of today that starts before now plus 15 minutes is never moved or deleted,** even
  when its item is done or paused: it is under way, or his record. "Removed on done" applies to
  future blocks.
- **A block still free where it is stays there** unless an earlier slot opens, so "now plus 15
  minutes" moving forward never moves a block later run after run.
- **The calendar sync trigger** is the sessions timer comparing a hash of every non-MILES event
  (today to two days ahead) with the last one. There is no calendar sync in the backend to hook.
- **When a calendar that blocks his time cannot be read,** a run creates and moves nothing and
  keeps every block; it still removes blocks whose item no longer qualifies.
- **Sleep and wind down** come from config (`PLACEMENT_BEDTIME`, `PLACEMENT_WAKE`). His real times
  are private, set as `MILES_BEDTIME` and `MILES_WAKE_TIME` in the Pi's `.env`; the code defaults
  (23:00, 07:00) are generic placeholders. Wind down is 60 minutes before bed.
- **What can be placed:** recurring tasks, tracks (through their main task) and one time tasks
  with a day. A one time task that already has the nightly review's block is not placed again.
- **"After"** places the item at the end of the earlier row's block when that slot is free and
  breaks no rule; the 60 minute workout gap wins over it. A routine's calendar event is matched
  by its title, whole or as whole words.
- **Voice.** "schedule X" is a placement only when X names one of his tasks or tracks, so
  "schedule a dentist visit Friday at 3" keeps the calendar's own confirm first flow. A window
  with no AM or PM takes the reading while he is awake, and asks when both or neither fit. A
  time or day outside the duration and window clauses is refused (F13). "unschedule X" keeps the
  duration and window for next time. Both actions take a reference and are not batchable (the
  looser table).
- **The reply** says what was stored; the blocks come from the background run, and the Tasks tab
  shows `has_block` or the note.

## Build notes for C (Nov 30 2026, before the review)

Built as migration 056 in `src/hevy_cards.py` (the card, the compare, apply), `hevy_coach.py` (the
coach and the deload), `hevy_resume.py` (Skill A), with hooks in `approvals.py`, `hevy_edit.py`,
`hevy_progress.py`, `server.py` (approve and choose), `pause_intent.py`, `pause_tools.py`,
`tasks_view.py` and `task_intent.py`. No new intent action, so the looser action table is unchanged
(the resume of Skill A is `pause_resume`; `edit_routine` stays outside the intent step). Where C was
silent the build took the safer reading:

- **No CHECK on `approvals.kind` exists (039),** so 056 only adds `detail`. The rebuild is still
  there and tested on a table given a CHECK: same columns and order, every row with its id, its
  indexes and its AUTOINCREMENT counter, in the migration's one transaction.
- **Tables beyond the schema above.** `hevy_coach_sessions` (what the coach read from each lift of
  each workout, for stall counting) and `hevy_coach_events` (when coaching started, when a deload
  began). `hevy_saved_sets` is one row per routine and also holds the seeded `aliases`.
- **A second Pi only kind, `coach_note`,** for the text only cards (the stall note, the first week
  back). Its only button is OK (approve, which finishes it). It is never claimed by the Mac either.
- **Apply runs in the approve (or choose) request** and the answer carries the result sentence. An
  approved card the server never applied (it stopped between the tap and the apply) is applied by
  the next timer run. A card is claimed before it runs, so it is applied at most once; one stopped in
  the middle stays claimed and is never retried, as for the Mac's kinds.
- **The compare** treats 0 and empty as the same for numbers (Hevy's older rows carry 0), empty
  notes as none, and weights to the gram, so an old row never reads as a change.
- **A PUT that times out or fails is never followed by a restore:** it may have landed. The card says
  to check the routine in the app and names the backup, and nothing more is tried. The same when
  the read back itself fails.
- **Backups** are `data/hevy_backups/card_*`, mode 600; only those are pruned after 90 days.
- **A batch edit** is every `edit_routine` call in one turn (`pending_action.current_turn`): later
  calls join the pending card. Together too long, the new routine gets its own card; one routine too
  long is refused. Since the review fixes a join never rewrites the shown card: it makes a new card
  with the same expiry and expires the old one in one transaction (`approvals.supersede_card`).
- **A paused day** for the coach is a day the `workouts` group is paused (there is no link from a
  routine to a task). A rep target without a range is the most reps planned for a working set.
  Timed holds (no rep target) are not coached. A bodyweight lift gets no raise or reset card (there
  is no weight); its stall note and swap still come.
- **Steps.** Barbell 5 lb, dumbbell 5 (10 for a pair), machine and cable 10. A half step rounds down
  (the lighter choice), never below one step.
- **The stall.** The current run of counted sessions at the same weight, total reps never rising,
  none at the top. Three makes the note; four or more makes the reset and the swap, each only when no
  card of that type is waiting for that lift. A 1 RIR session within one rep is recorded as skipped.
- **Deload.** Coached lifts are those with a counted session in the last 21 days. The check runs
  when a new workout is coached. After a decline neither trigger offers it again before 8 weeks. A
  deload that updated at least one routine starts the week and makes the return card for the
  routines it updated, hidden (not listed, not decidable) until 7 days later, when the timer offers it
  refreshed against what is in Hevy then: a routine he changed shows the change from what is there
  now, with a line saying so.
- **The swap's choices** are templates with the same `primary_muscle_group` and the same logging
  `type`, not already in the routine. The probe did not record `primary_muscle_group`; a template
  without it gets no swap card.
- **Skill A.** A pause routes to the card only when its task (or its track's task) has a saved record;
  with none it resumes directly. "Resume Skill A with no saved record" is refused when the record
  cannot be read. An alias matches the whole message, words only, eight words at most; the wide check
  reads it from the database. The pause ends only when a read of every saved routine shows the
  restore whole (so split cards end it on the last one); a routine no longer in Hevy is named on the
  card and skipped. An empty restore (already in place) still makes a card, and approving it resumes.
- **The first week card** takes the newest logged hold time from the last 40 workouts; a "negative"
  is an exercise whose title says so. There is no note-revert card in this build (the first week card
  is a note, not a Hevy edit), so the no-expiry class holds only the deload return.
- **Nova sees** the summary, `detail` and a slim payload; the routine snapshots stay on the Pi.
- **The Mac's claim query** needs no change: it asks for its own kinds by name, and the Pi's claim
  never hands out a Pi only kind whatever is asked.

## Build notes for seed v2 (Nov 30 2026, before the review)

Built in `src/seed_v2.py`, called from `src/tracks_seed.py` inside v1's one transaction; tests in
`src/tests/test_seed_v2.py`. Run it as
`python3 scripts/seed_tracks.py --file <seed v2> --key tracks_v2 [--dry-run]`. The real file is
private and is not in the repo. There is no example file in the repo: the tests build a fake one
(Skill A, Run B, Hard C, Rope D, Lift L1 and L2, made up targets) in `v2()`.

**How it runs.** Everything is read and checked before the first write (the file, every link, every
backup file). The write is one transaction; any refusal, including one that names an item the
database does not have, writes nothing. It runs once per `seed` name (the `seed_runs` row). It never
migrates: a file that uses any v2 key or field is refused, writing nothing, when the database lacks
`pauses`, `week_plan`, `lift_overrides`, `hevy_saved_sets` or the `schedule`, `category` and
`intensity` columns. A v1 file runs as before. Nothing is in the undo log. Nothing is printed except
titles, field names and dates: no pause question or reason, no memory, no note, no backup content.
`--key` is the run's name: it must equal the file's `seed` when the file has one, and supplies it when
it has none.

**The file.** One JSON object; every key is optional except that the file needs a `seed` name or
`--key`. v1's keys (`bible`, `proverbs`, `book_track`, `passive_track`, `categories`,
`category_weights`, `books`, `slots`, `tasks`) work as before. A string is never a placeholder when
it is non-empty and has no `<` or `>` and is not the word `title` (or `text` for a memory).

- **Item fields.** `slots[]`, `tasks[]`, `bible`, `proverbs`, `book_track` and `weekly_review` may
  carry:
  - `schedule`: an object as in A2: `{"kind":"daily"}`; `{"kind":"weekdays","days":[1..7]}`;
    `{"kind":"every_n_days","n":2-30,"anchor":<day>}`; `{"kind":"per_week","n":1-6,"days":[1..7]}`
    (`days` optional for per_week, n at most the number of days). `anchor` is a day (below).
    Not together with `weekdays` on the same item.
  - `category`: `workout`, `cardio`, `reading` or `other`.
  - `intensity`: `hard` or `easy`.
  A new item is written with them. An item that already exists (archived rows included) gets only
  these fields, each only when it is empty: written to the track and to its tasks (a schedule also
  writes the 052 `weekdays` beside it), never a title, a pointer, a link or a progress. Each field is
  one report line: `Field <title>: <field> set`, `already set`, `left as it is (a different value is
  stored)`, `left alone (archived)` or `left alone (does not repeat)`. `passive_track` has no task
  and takes none of them.
- **Days.** Wherever a day is asked (`anchor`, `resume`, `check_in`) it is `"YYYY-MM-DD"`, used as
  given, or `"+N days"` / `"+N weeks"` (N from 0 to 999 in days, 0 to 999 in weeks, the text exactly
  that shape) counted from the seed day, the task day of the run.
- **`steps`**: `{"name": str, "target": int 1000-50000}`. Added with `tracks.insert_steps` (kind
  `metric`, daily, category `other`). Skipped when a metric track of that name exists; the target of an
  existing one is never changed.
- **`weekly_review`**: `{"title": str, "weekdays": [..] or "schedule": {..}, "category"?, "intensity"?}`.
  An ordinary recurring task (no special kind exists in the code), so it needs a weekly rhythm: a file
  with neither `weekdays` nor `schedule` is refused. Matched like `tasks[]`.
- **`pauses[]`**: `{"task": <title>` or `"track": <name>` or `"group": "workouts",
  "resume"?: <day>, "check_in"?: <day>, "check_in_question"?: str, "reason"?: str}`. Exactly one
  target. `start_day` is always the seed day. `resume` must be after the seed day and at most 365 days
  ahead; `check_in` must be on or after the seed day and before `resume` (when there is one);
  `check_in_question` needs `check_in`; the question and `reason` are stored private and never
  printed. With no `resume` the pause has no end. A target that already has an open pause is skipped
  (the pause is left as it is). A task or track must exist, be active, and a task must repeat. It is
  written straight to `pauses` (the seed is not in the undo log, notices are not written, so the heads
  up and the check in still come). Blocks are not removed here: B's timer does that.
- **`week_plan[]`**: `{"weekday": 1-7, "position": int >= 1, "kind": "routine"|"task"|"track",
  "routine_id": str (routine), "routine_title"?: str, "item": <title or name> (task, track),
  "body"?: "upper"|"lower"|"full", "after"?: <position of another row the same day>,
  "alt_group"?: str}`. Task and track rows are written with the item's id. A row for an item and day
  already in the layout is skipped; an existing row is never changed.
- **`lift_overrides[]`**: `{"template_id": str, "equipment"?: barbell|dumbbell|machine|cable|bodyweight,
  "one_rir"?: bool}`; must set at least one of them. An existing template is skipped.
- **`hevy_saved_sets[]`**: `{"task": <title>` or `"track": <name>` (its main task), `"routine_id": str,
  "routine_title"?: str, "backup_file": <path>, "restore": [template ids], "remove": [template id or
  {"template_id", "title"}], "aliases"?: [phrases]}`. Needs something to restore or remove. The backup
  file is a JSON routine as Hevy gave it before Skill A came out, either the routine itself or
  `{"routine": {...}}`; it must be a file of at most 5 MB, hold `exercises` that each carry an
  `exercise_template_id`, and, when it has an `id`, that id must be `routine_id`. Each `restore`
  template must be in it exactly once. The record stores, in routine order, each restored exercise's
  full snapshot, its preceding neighbor's template id (null for the first) and its index; `remove`
  and `aliases` are kept as given, and a template cannot be both restored and removed. The existing
  (task, routine) record is skipped.
- **`memories[]`**: a string (category `reading`, as v1) or `{"text": str, "category"?: str}`, written
  pending.

**Where the contract was silent (the safer reading).**
- A field an existing item already holds is left, not overwritten, and said so.
- An archived or one time task found by title is reported and left, not filled.
- `weekly_review` is an ordinary weekly task (there is no weekly review kind); it needs a rhythm.
- A pause target is a task, a track or the `workouts` group, resolved by the same words matching as
  v1 (a track by its name); more than one match, or none, refuses.
- The backup file's shape is not in the contract; the reader accepts the routine as Hevy gives it,
  alone or under `routine`, and refuses anything else.
- `--key` is a name check, not a second run record.
- An existing layout row, lift override, pause or saved record is skipped, never edited.
- The `hevy_saved_sets` neighbor is the one just before the exercise in the backup, even when that
  one is also restored (the restore applies in routine order, so it is there by then).

**Known limits.**
- The seed cannot tell the backup file is the right backup, only that it is a routine with that id
  and those templates. The dry run lists the saved record by routine title only; check the restore
  card after the real run, before the pause is ever resumed.
- Nothing asks placement (B) to react at once; the timer does it.
- The `after` rule is checked inside the file only.

## Build notes for the review fixes (Nov 30 2026, after the Astra review)

The end of phase review found 5 Blockers and 13 Should fix items; all were fixed on
`feature/pause-schedules-coach`, each with a test. What changed against the notes above:

- **Read only requests.** `brain._run_tools` refuses any WRITE or EXTERNAL_WRITE call when the turn does
  not allow writes, so the by code path (`_run_by_code`, a batch or a resolved reference) gets the same
  refusal preflight gives the model's path.
- **Batches (looser wording 3.5).** A batch's change ids are the ones its own calls wrote
  (`task_changes.collect`), never "every voice or chat row above an id"; a turn's remembered changes are
  found the same way. A batch whose joined undo record cannot be written is taken back whole.
- **Hevy.** A shown card is never rewritten: a join replaces it (`approvals.supersede_card`), and
  `revise_card` only touches a hidden card (the deload return before it is offered). Each routine is
  applied under a lock file per routine (`<db>.hevy-<routine>.lock`) covering the read, compare, PUT,
  read back and restore. `approvals.report` needs the claimant: the Mac's result route cannot settle a Pi
  only card. A deload or Skill A card records its follow up with its result, in one transaction
  (`follow_up_due` in `approval_events`); the timer runs it until `follow_up_done`.
- **Placement and the calendar.** A placement move or delete reads the raw event once, checks the tag
  and the Evallo keys on that read, and sends the write with its etag (If-Match); a 412 writes nothing
  and the next run reads again. The generic guarded patch and delete are conditional on the guard's read
  too. The MILES calendar is `MILES_CALENDAR_ID`, else the one calendar with role `miles` in the private
  roles file, else the one calendar he owns named MILES; two candidates, or a designated id he does not
  own, write nothing (`CalendarAmbiguous`). A create that timed out keeps its claim for 15 minutes
  (`LATE_GRACE`); each run reads the day's tagged blocks once, forgets a row whose block is gone (it is
  made again) and deletes a second tagged copy of a row's block. A block is moved or made only into a slot
  no other block still holds, so a failed move never gets a block on top of it.
- **Questions per conversation.** The placement plan behind "How long does it take?" and "Between what
  times?" and the pause behind "Until when?" are kept per conversation scope
  (`pending_action.conversation_key`).
- **Pauses.** `pauses.id` is AUTOINCREMENT (054), so an undone pause's id is never reused, and a restore
  card resumes its pause only while that pause is still for the card's task. The heads up, the check in
  and the steps nudge are claimed before delivery and given back when it fails.
- **Weekly grace (Amendment 2).** `task_completions` gains `completed_on` (054): the task day a weekly item
  carried from `date` was done on, NULL when done on its own day. The completion still counts for the
  missed day for the track, streaks and the week, but the day counts read the day it was done: the missed
  day keeps 0 of 1 and the carried day shows it done. A reopen on a later day only takes back a completion
  made late on that day, never an on time one.
- **Steps.** `complete_if_met` checks the main task's own pause inside its transaction.
- **Migrations.** 056 also drops a table level CHECK on `approvals.kind`, and refuses (writing nothing) one
  that names another column too. Undo compares an after image recorded before 054 by its recorded
  columns, with every newer column at its migration default.
- **Seed.** A v1 file runs on 053 again: the 054 columns are named only when a value is set.

Then the Claude review of these fixes (no Blockers, 3 Should fix, Nov 30 2026):
- A claimed notice is given back on a cut off, a cancel (CancelledError) or any error in saying it, and
  the nudge claim and release use one clock reading, so the 19:00 push is not skipped.
- No MILES calendar is made while any calendar named MILES exists, his own or not (`CalendarAmbiguous`);
  the app's week and the busy check read on, nothing editable, when MILES is unclear.
- After a partial take back a batch names only the items whose own change is still open.
- The per routine Hevy lock waits at most 15 seconds, then the card ends with a try again sentence and
  nothing read or written.
