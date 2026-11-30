# Tasks tab: the shared contract

Approved Nov 25 2026. The backend and the Nova app build against this file and nothing else.
Neither side changes it; a change is proposed, approved, then written here first.
The action day guard was approved at `9e1fd59`. The scheduling amendment was
approved at `2203bbc`. The request intent contract
([tasks-intent-contract.md](work/tasks-intent-contract.md)) adds skipped days
(migration 048, below). The task editing contract
([tasks-editing-reading-contract.md](work/tasks-editing-reading-contract.md),
revision 3) adds editing, weekday repeats, the change log, undo and the
Idempotency-Key header (migration 052, below), and tracks, books and links
(migration 053, below).

## Task object

```json
{"id": 7, "title": "COP3530 Project 3: Campus Compass, due 11:59 PM", "short_title": "Project 3",
 "notes": null, "daily": false, "status": "pending", "must_do": false,
 "scheduled_for": null, "due_date": "2026-11-30", "start_date": null, "overdue": false, "has_block": false,
 "source": "manual", "weekdays": null, "repeat_label": null, "track": null, "assignment": null,
 "link": null}
```

- `title` is the task text; `short_title`, `notes`, `scheduled_for` and `due_date` can be null.
- `status` is `pending` or `done`. A daily task is `done` when it has a completion on the 4am day the
  response is for; a one time task is `done` when its status is done.
- `overdue` is true for a pending one time task whose `scheduled_for` or `due_date` is before today.
- `has_block` is true when the task has a MILES calendar block id (no Google call is made to check it).
- `start_date` is the first eligible 04:00 task day of a daily task. Null
  means the existing every day behavior. One time tasks have no start date.
  Migration 046 adds the nullable column after 045, with no backfill or
  transformation of existing tasks or completion history.
- All dates are plain `YYYY-MM-DD` strings, never converted to a time zone. "Today" is the 4am day
  (`task_day()`): at 1am it is still the previous date. `task_day()` uses
  `ZoneInfo("America/New_York")` for its clock everywhere (day guard,
  completions, skips), not the process's local zone.
- `weekdays` (array or null), `repeat_label` ("Daily", "Sundays", "Mon, Thu"),
  `track` (`{"id", "name", "kind"}` or null) and `assignment` (stable string
  such as `bible:c1:Acts:3`, `bible_overview:c1:Acts`, `book:12:ch4`,
  `series:7:s4e2`, `simple:5`, null for ordinary tasks) came with migration
  052. `daily` stays true for every recurring task. A recurring task with
  `weekdays` is on a day only when that day's ISO weekday (7 is Sunday) is in
  the list; null means every day.
- Since migration 053, a track task's `title` is computed from its track for
  the day asked about (a done day shows the title logged that day), `track`
  is set, and `assignment` names what the row asks for today (also
  `proverbs:<day of month>` and `series:7` or `series:7:e2` without a
  season). See Tracks below.
- `link` (migration 053) is `{"url", "kind", "label"}` or null. A `series` or
  `simple` track task carries its track's link (kind `youtube` or
  `apple_podcasts`, label "Watch on YouTube" or "Open in Apple Podcasts"); a
  followed playlist links the newest episode not yet logged
  (`https://www.youtube.com/watch?v=<id>`, label the episode title cut to 60
  characters), or the playlist with the label "Latest episode not out yet" or
  "Couldn't check for a new episode". The main book task carries the reading
  book's app, kind `app`: `ibooks://` "Open Books", `kindle://` "Open Kindle",
  `libby://` "Open Libby", and null for a physical copy or an unknown app.
  Every other task has a null `link`.

## Routes

All need the normal full login JWT. Errors include `detail` and may have additional fields as documented below.

### `GET /tasks/overview?days=3`

`days` is 1 to 7, default 3 (today plus the next two days). Answers:

```json
{"today": "2026-11-25",
 "days": [{"date": "2026-11-25", "label": "Today", "tasks": [Task]},
          {"date": "2026-11-26", "label": "Thursday Nov 26", "tasks": [Task]}],
 "backlog": [Task], "upcoming_daily": [Task]}
```

- Today: daily tasks whose start is null, today or earlier; one time tasks scheduled today or earlier that are pending (earlier ones have
  `overdue` true); and one time tasks completed today (status done), so a checked item stays visible.
- Each later day: one time tasks scheduled on that date, pending or done.
- Backlog: one time tasks with no `scheduled_for`, pending only, ordered by `due_date` (soonest first,
  null last), then by when they were added.
- `upcoming_daily` contains active daily tasks starting after today, ordered
  by start date and then ID. They are pending. An empty list is returned when
  none qualify. They stay out of today and all later day sections of the
  overview. A historical read for a specific day uses that day's eligibility.
- Moved, skipped and archived tasks never appear.
- Later day sections keep the existing rule (one time tasks only). Recurring
  and track tasks appear in Today only; this is intended.
- A daily task skipped for a day (a row in `task_skips`, migration 048) is not
  shown on that day and is not due. Only that day is affected: the task stays
  active and is back on the next day. Skipping is done by voice (see below);
  there is no route for it yet, and `Task` has no field for it.

### `POST /tasks`

Send `{"title":"...","where":"today"|"backlog"|"daily"|"repeat","due_date":null,"start_date":null}`.
`"where":"repeat"` also takes `weekdays`, a non empty array of distinct ISO
weekdays from 1 to 7; `weekdays` with any other `where` is 422.
The title is trimmed before checking its length of 1 to 200 characters.
Unknown fields are invalid. The existing one time destinations accept an
optional valid due date and keep their existing scheduling behavior. A daily
task has no due date or scheduled day. Only daily tasks accept a nonnull
start date. Null and omission are equivalent. If both date fields have
values, the request returns 422. Invalid or impossible dates also return 422
without creating a task. A start equal to the current task day stores null.
Future starts must be no more than 365 calendar days away.

### Day guard for complete and reopen

Send `{"day":"YYYY-MM-DD"}` using the `today` from the overview that rendered
the row. The route captures the backend clock once and uses that task day for
validation, the write, and the returned Task. Midnight stays on the previous
task day until 04:00 local time. A request captured before 04:00 keeps that day
even if it finishes later.

After authorization, an invalid body returns 422 before task lookup. The
guarded form must contain one `day` with a real date in the exact format.
Unknown or duplicate keys, top level JSON null, explicit null or nonstring
`day`, and malformed JSON are invalid. A missing or zero byte body and an
empty JSON object remain accepted legacy forms. They act on the current server
task day and are logged by route and task ID. Legacy clients cannot protect a
tap or retry from crossing 04:00 because they omit the rendered date.

Both routes return 404 for a missing or archived task before checking a valid
supplied date against the server day. On an active task, an earlier or later
supplied day returns 409 without changing task or completion state:

```json
{"detail":"The day changed at 4 a.m. Nothing was changed.",
 "code":"day_changed","today":"2026-11-26"}
```

A retry keeps its original day and follows the same checks. A guarded request
that succeeded before 04:00 receives `day_changed` if repeated afterward
with its original day and the task is still active.

### `POST /tasks/{id}/complete`

Answers 200 `{"completed":true,"day":"<captured day>","task":Task,"change_id":N}`
(`change_id` is null when nothing changed, as on a repeat). The strict body
also accepts `assignment` (string) beside `day`. For a track task a supplied
value that differs from the current assignment is 409 `assignment_changed`
with the current Task; nothing changes. A missing `assignment` acts on the
current assignment, so an older Nova still works. Ordinary tasks ignore it. A daily
task records only the captured day's occurrence. A one time task is also
marked done. Repeating completion on the same day succeeds and leaves one
completion for that day. An active daily task before its first day returns
409 with `code: "not_started"`, a detail message and `start_date`. A mismatched
guarded request day is still rejected as `day_changed` first.

A daily task skipped on the captured day cannot be completed: the route
returns 409 with `code: "skipped"` and the detail `That task was skipped today`,
and changes nothing. Reopen on a skipped day returns `not_done`.

### `POST /tasks/{id}/reopen`

Answers 200 `{"task":Task,"change_id":N}`. A track task's reopen is exactly
the reversal of that day's completion (the track's pointer, book status,
overview, Bible cycle and order, and any "I read both" rows), with no 30
minute limit on the same task day. When any of those rows changed since, it
is 409 `changed_since` with the detail "Nothing was changed. <title> changed
since you checked it off; say 'I'm on chapter N' to fix it." and the current
Task; nothing changes. A one time task returns to pending and all its
completion rows are removed. A daily task loses only the captured day's
completion, and other days are preserved. When the task is already open,
including a second same day reopen, the route returns 409 with
`code: "not_done"` and the detail `That task is not done` for a one time task
or `That task is not done today` for a daily task. A daily task before its
first day also returns `not_done` and preserves any prestart history. No task
state changes on refusal.

### `POST /tasks/{id}/backlog`

Clears `scheduled_for` and `must_do`, and removes the task's MILES block if it has one, only through the
guarded, MILES only delete path (an Evallo or non MILES event is never touched). Answers
`{"task": Task}`. 404 unknown, 409 for a daily task or a task already in the backlog.
- 409 also for a task that is done or skipped: only a pending task can go to the backlog.
- 502 when Google fails while removing the block: nothing is changed (day, must do and block id are kept), so a retry is safe.

### Editing routes (migration 052)

All need the normal JWT. Errors are checked in this order: 422 body, 404,
`day_changed`, `skipped`, `not_started`, `assignment_changed`, then the
route's own 409s.

**Idempotency.** Every write route accepts an optional `Idempotency-Key`
header. On success the status and body are stored in `request_keys`. The same
key with the same route and body hash within 24 hours replays the stored
response without acting again, and the day guard is not re-checked for that
replay (it already passed). The same key with a different route or body is
422 `key_reused`. Failed requests store nothing, so a retry after a failure
runs again with all checks. Requests without the header keep the existing
behavior above, including `day_changed` on a retry after 04:00.

- `PATCH /tasks/{id}` with any of `title`, `scheduled_for` (a date; null is
  422, use the backlog route), `due_date`, `weekdays` (non empty array of
  distinct 1 to 7), `repeat` (only `false`). Validation covers the whole body
  before any write: unknown fields, an empty body, `weekdays: []`, duplicates,
  and `repeat:false` with any other field are 422. `weekdays` or `repeat` on
  a one time task is 409 `not_recurring`. `scheduled_for` or `due_date` on a
  recurring task is 409 `not_one_time`. On a track task `title` and `repeat`
  are 409 `track_task`; `weekdays` edits the track's schedule. Answers
  `{"task": Task | null, "change_id": N, "calendar": "moved" | "not_moved" |
  "unknown" | null}`.
- `DELETE /tasks/{id}` archives; answers `{"change_id": N}`. 404 unknown or
  archived; 409 `track_task` for a track task.
- `POST /tasks/changes/{id}/undo` answers `{"said": "...", "task": Task |
  null, "calendar": ... | null}`. 409 `already_undone`, 409 `changed_since`,
  409 `not_undoable`, 409 `not_newest` (an app undo of a change that is not
  the newest one), 410 `expired` (30 min). 404 for an unknown change id.

**Calendar blocks on move and undo.** The task write commits first. The block
move then runs through the guarded MILES only path. If Google fails or times
out, the event is read back once by id: read back moved is `"moved"`; read back
not moved keeps the task moved and the block id, `"not_moved"`; a failed read
is `"unknown"`. Undo of a move uses the same three outcomes. Backlog keeps its
existing rule (502 and nothing changed).

## Tracks (migration 053)

A track is a stored routine whose task title is computed: `proverbs`
("Proverbs N", N the day of month of the task day), `bible` ("Read <Book>
<chapter>", plus the overview task "Watch BibleProject overview: <Book>"),
`book` ("Read <title> chapter N", with " (plus chapter N+1 if you have
time)" when the current or next chapter is under 12 pages), `series`
("<title> episode N" or "<title> season S episode N", just "<title>" with no
item), `simple` (its stored title) and `passive` (no task). Completing a
track task advances its track in the same change (one chapter or item, at
most once per task day), so undo and reopen reverse both together.

- A track task appears in Today only. The overview task shows while a book's
  overview is pending and on the day it was done. The main book task shows
  only while a main book is being read.
- PATCH `title` and `repeat` and DELETE on a track task are 409 `track_task`.
  PATCH `weekdays` changes the track's schedule and every task of the track
  in one change.
- The Task's `title` for a track task is never the stored `tasks.text`, which
  only keeps the last title for older code.
- Tracks, books, categories and recommendations are edited by voice and chat
  in this phase; there is no REST route for them.
- A chat recommendation carries its verified link the same way: `POST /chat`
  answers `{"response", "link"}` and the `/chat/stream` `done` event has a
  `link` field, both only when a recommendation found one. The model never
  types a link: podcast links come from iTunes Search, a video URL is kept
  only when YouTube oEmbed confirms its title.

## Change log and undo (migration 052)

`task_changes` holds one row per user visible write: every mutating tool call
and every task REST write, in the same transaction as the write for task
writes. Task writes are undoable and list every row they touched with its
before and after image. A calendar write is a row of kind `calendar` that
delegates to the existing calendar undo. Every other write is not undoable and
carries a summary. Undo looks only at the newest row not undone in the last 30
minutes, and applies only if every listed row still equals its after image.
Rows older than 7 days in `task_changes`, and older than 24 hours in
`request_keys`, are deleted once a task day by the sessions tick.

## Nova

- Tab order: Chat, Sessions, Tasks, History, Settings. The old Tasks link in Settings is removed;
  Lists stays in Settings.
- Sections: Today, the next two days (a header per day with its label), Backlog.
- Each row: title (`short_title` when present), badges for due date, must do and has block; overdue
  shown in red.
- Actions: tap the circle to complete, tap again to reopen; swipe to Backlog (not offered on daily
  tasks or backlog items); pull to refresh; a plus button to create a task with a title, Today or
  Backlog, and an optional due date.

- Bind the day for both actions to the overview snapshot that rendered the
  tapped row, including later sections and Backlog. Keep that day through
  refresh and retry. On `day_changed`, show the notice and reload without
  replaying the action. The client change must be paired with a backend that
  supports the guard.

## Offline scheduling resolver

The resolver in `src/task_scheduling.py` handles a verified scheduling
utterance independently of model defaults. Voice uses it only as a timing
validator behind the request intent step (see the intent contract): a supported
daily recurrence is saved, a first day is refused because voice cannot store
one yet, and any other timing writes nothing and asks. See the
[approved interpretation rules](work/tasks-scheduling-amendment.md).
Current limitations are rejection of voice deadlines, including deadlines
paired with a start, and a complete restatement after clarification. These
limits can be revisited. The resolver is outside the runtime tool registry.
Voice scheduling writes remain gated on confirmation and concurrent
execution safeguards.

## Skipped days (migration 048)

`task_skips (task_id, date)` records one skipped 04:00 task day for one daily
task. It is additive: no existing table or row changes. Overview, today's list
and completion treat a skipped day as not shown and not due. Cancelling a daily
task "today" or "tonight" writes one row. A bare cancel on a daily task asks
"Skip today or stop it for good?" and writes nothing until answered.

## Chat request receipts (migration 047)

Reply text is erased 24 hours after the request, an unfinished row is marked
failed after 24 hours, and the row is deleted after seven days. A retry after
seven days is a new request. The cleanup runs once a task day inside the
sessions tick.
