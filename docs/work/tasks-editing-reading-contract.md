# Task editing and tracks: contract (revision 3 with the owner amendments of Nov 29 2026)

Branch `feature/tasks-editing-reading` in the backend and in Nova (one branch
name per repo, separately shippable). Base: backend `origin/main` at `2c2cfc4`
(Pi runs schema 51). Large tier. This contract amends
[TASKS_CONTRACT.md](../TASKS_CONTRACT.md) and
[tasks-intent-contract.md](tasks-intent-contract.md). Where they conflict, this
file wins, and TASKS_CONTRACT.md is updated before Nova builds.

History: revision 1 was reviewed by Codex (Sol High); revision 2 added the
owner's changes (chapters, read history, every track as stored data, a
Thursday slot) and the Codex answers; revision 3 answers the Claude review of
revision 2 (4 Blockers, 20 Should fix, 10 Notes).

**Personal data rule.** Book titles, show and podcast names, the opening Bible
order and the reading context memories are personal. None is written in this
repo (code, tests, docs, commits). Everything that seeds them is in the
private seed file kept outside this repo (see Seed). Tests and docs use fakes
("Book A", "Show B", "Podcast C").

**Order with SEC5.** Changed by the owner on Nov 29 2026, as a one time
exception: this branch deploys first, rebased onto main at `44d3704` (tutoring
follow ups live, schema 51), so its migrations are 052 and 053. SEC5
(`infra/sec5-tokens`) deploys right after and renumbers its `auth_sessions`
migration from 052 to 054 on its own branch.

## Pieces and order

1. **Backend A: editing.** Migration 052, fuzzy matching, new intent actions,
   the change log and undo, new REST routes.
2. **Backend B: tracks.** Migration 053, the tracks module, its intent actions,
   read history, the recommendation tool, the seed script.
3. **Nova: Tasks tab editing.** Needs A and B deployed.

A and B are separate commits on one backend branch, reviewed and deployed
together. If the review leaves a Blocker in B that cannot be fixed, B's
commits are dropped from the deploy merge and A deploys alone (053 is then
not applied).

## Migrations

Both are additive: no existing row changes, and old code ignores the new
columns and tables (see Rollback for what old code shows).

**052 `task_weekdays_and_changes`**
- `ALTER TABLE tasks ADD COLUMN weekdays TEXT` (null = every day): a comma list
  of ISO weekdays, `7` Sunday, `4` Thursday. Only meaningful with
  `recurrence = 'daily'`, so the existing CHECK stays and no table rebuild is
  needed. A weekly task is `recurrence='daily', weekdays='7'`.
- `task_changes (id INTEGER PRIMARY KEY, at TEXT NOT NULL, origin TEXT NOT NULL
  CHECK (origin IN ('voice','chat','app')), kind TEXT NOT NULL, summary TEXT NOT
  NULL, undoable INTEGER NOT NULL, records TEXT NOT NULL, undone_at TEXT)`.
  `records` is a JSON list of every row the change touched:
  `{"table", "key", "before", "after"}` (before null for an insert, after null
  for a delete). A change need not involve a task.
- `request_keys (key TEXT PRIMARY KEY, route TEXT NOT NULL, body_hash TEXT NOT
  NULL, status INTEGER NOT NULL, response TEXT NOT NULL, at TEXT NOT NULL)`.
- Rows older than 7 days in `task_changes`, and older than 24 hours in
  `request_keys`, are deleted by the daily sessions tick.

**053 `tracks`**
- `tracks (id INTEGER PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL CHECK
  (kind IN ('proverbs','bible','book','series','simple','passive')), title TEXT
  NOT NULL, item_label TEXT, season INTEGER, item INTEGER, weekdays TEXT,
  state TEXT, created_at TEXT NOT NULL, archived_at TEXT)`. Unique index on
  `(kind, lower(name))` where `archived_at IS NULL`.
- `books (id INTEGER PRIMARY KEY, title TEXT NOT NULL, author TEXT, role TEXT
  NOT NULL CHECK (role IN ('main','passive')), status TEXT NOT NULL CHECK
  (status IN ('queued','reading','finished','dropped')), position INTEGER,
  current_chapter INTEGER, chapter_count INTEGER, skimmed INTEGER NOT NULL
  DEFAULT 0, started_on TEXT, finished_on TEXT, toc_asked INTEGER NOT NULL
  DEFAULT 0)`. Partial unique index: at most one `role='main'` row `reading`.
- `book_chapters (book_id INTEGER, chapter INTEGER, start_page INTEGER,
  pages INTEGER, PRIMARY KEY (book_id, chapter))`. `pages` null = unknown.
- `bible_order (cycle INTEGER, position INTEGER, book TEXT, PRIMARY KEY (cycle,
  position))`.
- `track_log (id INTEGER PRIMARY KEY, day TEXT NOT NULL, track_id INTEGER NOT
  NULL, role TEXT NOT NULL DEFAULT 'main', book_id INTEGER, label TEXT NOT NULL,
  season INTEGER, item INTEGER, task_id INTEGER, at TEXT NOT NULL)`, unique on
  `(track_id, role, day, item)`. One row per completed assignment; "I read
  both" writes a second row for item N+1.
- `seed_runs (name TEXT PRIMARY KEY, at TEXT NOT NULL, report TEXT NOT NULL)`.
- `ALTER TABLE tasks ADD COLUMN track_id INTEGER` and
  `ALTER TABLE tasks ADD COLUMN track_role TEXT` (`main` or `overview`; null
  for ordinary tasks).

**Single source of truth.** The track row owns its title, schedule and
current item. `tasks.weekdays` of a track task is written only by the same
function that writes `tracks.weekdays`, in the same transaction. `tasks.text`
of a track task holds the track's last resolved title (refreshed whenever a
list is built), so an old build shows a recent title, but new code always
computes the title from the track.

## The task day

`task_day()` uses `ZoneInfo("America/New_York")` for its clock everywhere
(day guard, completions, skips, tracks), not the Pi's local zone. The Pi is
set to America/New_York today, so production behavior does not change. Tests
run with the process zone set to UTC to prove it.

## Matching

Replaces `LIKE '%words%'` plus exact-first for tasks (lists keep theirs).

1. Normalize both sides: lower case, strip punctuation, drop filler words
   (the, my, a, an, to, task, thing, stuff) and fold simple plurals.
2. Score, rounded to two decimals: 1.00 for an exact normalized title; 0.90
   when every target word is in the title; otherwise token overlap blended
   with the `difflib` ratio. Below 0.60 is not a candidate.
3. Exactly one candidate at 1.00 wins. Two or more at 1.00 ask. Otherwise act
   when the best leads the second by 0.20 or more, or is the only candidate.
4. Otherwise write nothing and ask "Which one: A, B or C?" with the top three
   by score, then id. When more than three candidates are within 0.20 of the
   best, it says "N tasks match 'X'. Say more of the name." where N counts all
   of them. The answer goes through the existing FollowUp path; "the second
   one", the name, and "neither" work. "neither" writes nothing.
5. No active candidate: if a done or skipped task scores as a match, say
   "X is already done today." or "X is skipped today."; else "No task
   matches 'X'." plus up to five of today's titles.

Task actions match tasks, using each track task's computed title for today.
Track actions match tracks by `name` and computed title. Book actions match
books by title. The reply always names what it acted on in full.

## Voice and chat: one step each

New intent actions: `task_rename`, `task_move`, `task_undo`,
`task_repeat_edit`, and the track and book actions further down. The intent
schema gets a `new_value` field (new title, day, chapter, or new track title;
empty otherwise). All existing gates stay: a covered action may only call its
one tool, code speaks the result, and **F13 stays**: timing in his words that
the intent did not capture means nothing is written and Nova asks.

**Precedence for overlapping phrases**, checked in this order before the
generic add: "add X to my reading list" (book queue), "add X to books I've
read" (read list), "add a new track for X" / "add a track" (track add), then
"add X" (task).

| He says | Result |
|---|---|
| "add X" | One time task today. The strict "say it like 'add X'" refusal is relaxed: the title is the words after the verb, minus a trailing "to my list" / "to my tasks". |
| "add X every day" | Daily task (existing). |
| "add X every Sunday", "on Thursdays", "every week on Monday", "weekdays", "Mondays and Thursdays" | Recurring task with `weekdays`. "every week" with no day asks which day. "every other Sunday" and monthly write nothing and ask. |
| "remove X", "delete X" | Archive. A track task refuses: "Nothing was changed. That's your X track; say 'remove the X track'." The "Skip today or stop it for good?" question stays only for "cancel X" and "skip X". |
| "rename X to Y" | Title changes. A track task refuses: "Nothing was changed. That title comes from your X track; say 'switch X to ...'." |
| "move X to tomorrow / Friday / the backlog" | One time task: `scheduled_for` changes, then its MILES block (Calendar blocks). Backlog uses the existing backlog path. Recurring task + "tomorrow": skip today, reply "Skipped X today. It's next on <next scheduled day>." Recurring task + any other day asks. |
| "mark X done", "I did X" | Complete (existing). A track task also advances its track. |
| "undo that", "undo", "put it back" | See Change log and undo. |
| "stop repeating X", "make X every Sunday instead" | `task_repeat_edit`: changes `weekdays`, or stops (archive, history kept), undoable. On a track task it edits the track's schedule; "stop repeating" a track task refuses and points to "remove the X track". |
| "what's on my list" | Read only: today's tasks, track titles resolved, recurring ones marked. |

Two changes in one message stay refused with the existing "one at a time" reply.
(Amended Nov 30 2026 by [looser-wording-contract.md](looser-wording-contract.md):
several items of the same action in one message are allowed, and a list add or
check off can be undone. Two different actions stay refused.)

## Change log and undo

**Every user visible write is logged.** Every mutating tool call (any tool
whose permission is above READ, including lists, memories, timers, reminders,
calendar) and every task REST write writes a `task_changes` row in the same
transaction as the write. Task, track and book writes are `undoable=1` and
list every touched row (the task, completion, skip rows, the track row with
season, item and state, the book row, chapter rows, the `track_log` row, the
Bible order rows a cycle rollover writes). A calendar write is a row with
`kind='calendar'`, `undoable=1`, delegating to the existing calendar undo.
Every other write is `undoable=0` with a summary.

**Undo** looks only at the single newest row not undone in the last 30
minutes:
- `undoable=0`: "Nothing was changed. The last change was <summary>, and I
  can't undo that." It does not reach past it to an older change.
- `kind='calendar'`: the existing calendar undo runs. If it no longer holds
  that change (the service restarted), it says so and writes nothing.
- Otherwise it applies only if **every** listed row still equals its `after`
  image, and reversing does not break a unique index. On a conflict: "Nothing
  was changed. That can't be undone because <title> changed since."
- Nothing in the window: "Nothing was changed. There's nothing to undo from
  the last 30 minutes."

A second "undo" looks at the next newest not undone row. No redo. A move with
a calendar block is one change; its undo moves the block back as in Calendar
blocks.

**Reopen of a track task** is exactly the reversal of that day's completion
change (all of its rows: pointer, book status, overview book, cycle and order,
extra "I read both" rows), with the same conflict check and no 30 minute
limit on the same task day. On a conflict, reopen is 409 `changed_since` and
voice says "Nothing was changed. <title> changed since you checked it off; say
'I'm on chapter N' to fix it."

## Calendar blocks on move and undo

The task write commits first. The block move then runs through the guarded
MILES only path. If Google fails or times out, the event is read back once by
id:
- read back moved: success, `calendar: "moved"`.
- read back not moved: the task stays moved, the block id is kept,
  `calendar: "not_moved"`, reply "Moved X to Friday. Its calendar block is
  still on Wednesday; I couldn't move it."
- read fails: `calendar: "unknown"`, reply "Moved X to Friday. I couldn't
  confirm whether its calendar block moved; check your calendar."
Undo of a move uses the same three outcomes. Backlog keeps its existing rule
(502 and nothing changed).

## REST routes, added to TASKS_CONTRACT.md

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
TASKS_CONTRACT.md behavior, including `day_changed` on a retry after 04:00.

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
- `POST /tasks/{id}/complete`: the strict body now also accepts `assignment`
  (string). For a track task a supplied value that differs from the current
  assignment is 409 `assignment_changed` with the current Task; nothing
  changes. A missing `assignment` acts on the current assignment, so an older
  Nova still works. Ordinary tasks ignore it. The answer adds `change_id`.
- `POST /tasks/{id}/reopen` adds `change_id`; track tasks follow Reopen above.
- `POST /tasks/changes/{id}/undo` answers `{"said": "...", "task": Task |
  null, "calendar": ... | null}`. 409 `already_undone`, 409 `changed_since`,
  409 `not_undoable`, 409 `not_newest` (an app undo of a change that is not
  the newest one), 410 `expired` (30 min).
- `POST /tasks` accepts `"where":"repeat"` with `weekdays`.
- The Task object gains `weekdays` (array or null), `repeat_label` ("Daily",
  "Sundays", "Mon, Thu"), `track` (`{"id", "name", "kind"}` or null) and
  `assignment` (stable string such as `bible:c1:Acts:3`,
  `bible_overview:c1:Acts`, `book:12:ch4`, `series:7:s4e2`, `simple:5`, null
  for ordinary tasks). `daily` stays true for every recurring task.
- Later day sections keep the existing rule (one time tasks only). Recurring
  and track tasks appear in Today only; this is intended.

## Tracks

Nothing about any track is hardcoded except the logic of the two built in
kinds (Proverbs numbering, the Bible chapter table). Every track and weekly
slot is a `tracks` row with a name, a title, a current item and a schedule.
Each track with a task owns one recurring task (`track_role='main'`); the
Bible track also owns an overview task (`track_role='overview'`). The title is
computed from the track whenever a list or overview is built, so a track
change shows in today's title at once. A day already completed shows the
title recorded in `track_log` for that day.

| Kind | Title | On completion |
|---|---|---|
| `proverbs` | "Proverbs N", N = day of month of the task day | log only |
| `bible` | "Read <Book> <chapter>" | advance one chapter |
| `book` | "Read <title> chapter N", plus " (plus chapter N+1 if you have time)" when the short rule holds | advance one chapter |
| `series` | "<title> <item_label> N"; "<title> season S episode N" when `season` is set; just "<title>" when `item` is null | item + 1; with item null, log only |
| `simple` | the stored title | log only |
| `passive` | no task | none |

**Bible.** The cycle 1 order is the seed's opening list followed by the
remaining books of the 65 (all but Proverbs), shuffled once by the seed and
stored in `bible_order`. Chapter counts come from a fixed table (66 books,
Protestant canon, 1,189 chapters).
- Only a completion advances the pointer, one chapter, at most once per task
  day. A second completion the same day does not advance; reopen that day
  reverses it; a missed day does not advance.
- Entering a new book (including the first book of a cycle) sets
  `state.overview_book`. The overview task "Watch BibleProject overview:
  <Book>" shows while `overview_book` is set, and also on the day it was
  completed (so a checked item stays visible). Completing it clears
  `overview_book`. Entering another book first replaces it.
- After the last chapter of the last book: cycle + 1, a full new shuffle of all
  65, stored, pointer to its first book. Reply: "That finishes the whole
  rotation. Cycle 2 starts tomorrow with <Book>." "what cycle am I on" reads it.

**Main book (chapters).**
- When a main book becomes `reading` (the queue advancing, or a book added to
  an empty queue, which starts reading at once), Nova asks once, setting
  `toc_asked`: "What page does each chapter start on? Read them off the table
  of contents, and the last page. Or say skip." Ignoring it is the same as skip.
- He can answer over several messages ("chapter 1 page 1, chapter 2 page 19").
  Start pages must strictly increase with the chapter number; an answer that
  breaks this writes nothing and says which chapter is wrong. A chapter's
  `pages` is set once the next start page is known. `chapter_count` and the
  last chapter's pages are set only when he gives the last page. Until then
  `chapter_count` stays null. Answering again for a chapter replaces it
  (undoable). "What are my chapter pages" reads them back.
- Short rule: a chapter is short when its `pages` is under 12. When the
  current chapter or the next one is short and the next exists (known count,
  or unknown count), the title adds "(plus chapter N+1 if you have time)".
  One chapter is the minimum: completing advances one. "I read both" or "I
  read the next one too" the same day advances one more, undoable.
- Unknown length: after completing a chapter whose `pages` is null, the reply
  asks "How many pages was chapter N?" The answer is stored; "skip" or no
  answer leaves it null. Known lengths feed the short rule from then on.
- Completing the last chapter (only when `chapter_count` is known) finishes
  the book: `finished`, `finished_on` today, the next queued book starts. With
  no next book the track shows no task and the reply asks "Want a
  recommendation for your next book?"; yes runs the recommender, and an
  accepted pick is added and starts reading. With `chapter_count` unknown, the
  book ends only on "I finished my book".
- "what chapter am I on": read only. "I'm on chapter N": sets
  `current_chapter` (1 to `chapter_count`, or 1 to 200 when unknown), undoable.
  Without "of <title>" it means the main book.
- "reorder my books" reads the queue and asks what to move; "put X next" /
  "move X after Y": one move per message, read back as the new order.

**Passive book.** A `passive` track and a book with `role='passive'`. No task.
"I read chapter 3 of <title>" sets its `current_chapter` to 4 (the next to
read); "I'm on chapter N of <title>" sets N; "I finished <title>" finishes it
into the read list. Undoable. "what's on my shelf" reads the main book, the
queue and the passive book.

**Editing tracks.** Intent actions `track_swap`, `track_set_item`,
`track_add`, `track_remove`, each bound to one tool, spoken by code, undoable.
- "switch my science thing to Show B", "swap Show C for Show D": match the
  track; set `title` (and `name`, if the name was the old title); clear
  `season`, `item` and `item_label` unless the words give them ("starting
  episode 1"). Today's title changes at once. If today's track task is
  already done: "Today's is already done; it shows from <next scheduled day>."
- "Show C is on season 5 episode 3", "science is on chapter 4":
  `track_set_item`.
- "add a new track for X every Tuesday": `simple` with weekdays 2, or
  `series` when the words give an item. Timing goes through the same resolver
  and F13. With no timing: "How often?" and nothing written.
- "remove the X track": archives the track and its tasks; history kept.
- Proverbs, Bible and book tracks keep their kind: "switch Proverbs to Psalms"
  writes nothing and says it is not supported. They can be removed.

## Read history

The read list is `books` with status `finished` and `skimmed = 0`, newest
`finished_on` first, then the books with null `finished_on` ("before MILES").
The Bible rotation is never in it.
- "what books have I read": the list with finish dates.
- "mark <title> as skimmed": `skimmed = 1` among finished books, undoable.
- "add <title> to books I've read": a finished book with null `finished_on`.

## Recommendation

- The seed creates the reading context memories as **pending** memories,
  category `reading`, through the existing pending path. He approves them in
  Nova Memories. Nothing is approved automatically.
- `recommend_book` (read only) gathers approved `reading` memories, the read
  list, skimmed books, the queue, the passive book and `track_log` books. The
  model answers with one book and a one line reason, never a list.
- Code checks the named title against every book row (any status, skimmed
  or not) with the matching rule; a hit retries once excluding it; a second
  hit says "I couldn't find a new pick right now." Pending memories are never
  read. (Known limit: code cannot verify the book exists.)

## Seed

`scripts/seed_tracks.py --file <json> [--dry-run]` runs after the migrations.
The JSON is the owner's private seed file (kept outside this repo), copied to the Pi (mode 600) for
the run, then deleted. It creates **all** the starting data, so after deploy
everything is on his list with no setup from him and editable by voice:

- the Proverbs track (daily);
- the Bible track (daily) with the opening order from the file then the
  shuffled rest, pointer on chapter 1 of the first book, `overview_book` set;
- the main book track (daily) and the queue in order, the first book
  `reading` at chapter 1, chapter lengths unknown (the fallback applies at
  once; the table of contents question is offered and needs no answer);
- the passive track and its book, `reading`;
- every daily and weekly slot listed in the file, each a `simple` or `series`
  track with its schedule and starting item;
- every plain recurring task listed in the file;
- the reading context memories, pending.

Safety:
- **Runs once.** The run writes a `seed_runs` row (`tracks_v1`) in the same
  transaction. A second run sees it, prints "Already seeded on <date>" and
  writes nothing, so later edits (a swapped slot, a removed track, a renamed
  task) are never undone or duplicated by a rerun.
- Within the first run, each item is also checked against existing rows,
  archived ones included (task by `same_title`, track by kind plus name, book
  by title plus role, memory by exact text), and skipped if present.
- One transaction: any error writes nothing.
- It refuses to run, writing nothing, when any title is empty or looks like a
  placeholder (contains `<` or `>`, or is "title"), or when a book has
  `"edition_confirmed": false`, and names the field.

The file's shape (fake values; the real file is private):

```json
{"seed": "tracks_v1",
 "bible": {"name": "bible", "weekdays": null, "opening": ["Book X", "Book Y"]},
 "proverbs": {"name": "proverbs", "weekdays": null},
 "book_track": {"name": "main book", "weekdays": null},
 "books": [{"title": "Book A", "author": "Author A", "role": "main",
            "status": "reading", "current_chapter": 1},
           {"title": "Book B", "author": null, "role": "main", "status": "queued"},
           {"title": "Book C", "author": null, "role": "passive", "status": "reading",
            "edition_confirmed": true}],
 "passive_track": {"name": "passive book"},
 "slots": [{"kind": "simple", "name": "Podcast C", "title": "Listen to Podcast C", "weekdays": null},
           {"kind": "series", "name": "Show B", "title": "Show B", "season": 4,
            "item_label": "episode", "item": 1, "weekdays": [7]}],
 "tasks": [{"title": "Task D", "weekdays": null}],
 "memories": ["text", "text"]}
```

Queued books take `position` from their order in the list. The opening Bible
books must be real names from the chapter table, with no duplicates and no
Proverbs, or the seed refuses.
- Prints what it added and skipped, titles only, never memory text.
- `--dry-run` prints the report and writes nothing. The rehearsal runs it for
  real twice against the database copy and checks the second run writes zero
  rows.

## Rollback

Old code on the new schema shows a weekly task every day, track tasks with
their last stored title, and no overview logic. The deploy plan's rollback
therefore runs `scripts/seed_tracks.py --pause` before redeploying old code:
it archives every track task and every task with `weekdays` set, records
their ids in `seed_runs` (`paused`), and `--resume` unarchives exactly those.
The schema stays at 053 (additive, safe to keep).

## Nova (piece 3)

- Tap a row's title: inline edit, return saves (PATCH), cancel restores.
  The circle still completes. Track rows are not title editable and say why.
- Swipe leading: complete. Swipe trailing: delete, and Backlog where it is
  offered today. Track rows offer no delete. The two tap arming goes, since
  complete is now undoable.
- Complete sends the row's `assignment`. On `assignment_changed`, show "This
  changed since the list loaded" and reload without retrying.
- The plus button stays and gains Repeat: none, daily, or chosen weekdays.
- An undo toast shows for 5 seconds after delete or complete. A 409 or 410
  shows the reason and reloads. Every write sends an `Idempotency-Key`, which
  is reused on a retry.
- Recurring rows show `repeat_label` with the repeat icon. The row's detail
  sheet changes the weekdays or stops the repeat, with an undo toast after.
  A move answer of `not_moved` or `unknown` shows the reply's sentence.

## Errors that write nothing

Every refusal starts "Nothing was changed." Cases: no match, ambiguous match,
uncaptured timing (F13), unsupported repeat, a track without timing, rename or
remove of a track task, recurring move to a day other than tomorrow, a chapter
out of range, start pages not increasing, a reorder naming an unknown book,
finish with no reading book, an unsupported track swap, any undo refusal, a
stale assignment. A calendar block move is the one partial result, reported
as such. The read only "already done" and "No task matches" replies change
nothing and say so.

## Tests (required before review)

- Day: `task_day()` with process zone UTC gives the New York answer, for
  complete, reopen, skip and tracks.
- Proverbs: Jan 31 gives 31, Feb 1 gives 1; Feb 28 gives 28, Mar 1 gives 1;
  Feb 29 2028 gives 29; 1:30 a.m. ET on the 1st shows the previous day's number.
- Bible: no completion, no advance; one completion advances one; two in a day
  advance once; reopen reverses; the last chapter of the first book moves to
  chapter 1 of the second and the overview task appears; the overview carries
  over until done and stays visible the day it is done; entering the next book
  replaces it; the last book rolls to cycle 2 with a full reshuffle and the
  reply names the cycle; reopen after a rollover restores cycle 1 and its order.
- Main book: short current chapter suggests plus next; short next suggests it;
  neither short, none; unknown length asks after check off and the answer
  feeds the next suggestion; partial table of contents leaves the count null
  and never finishes the book early; non increasing start pages refused; last
  chapter finishes and starts the next; reopen after that restores both books;
  empty queue asks about a recommendation; reorder.
- Read history: finished books listed with dates and before MILES last;
  skimmed excluded from the list and from recommendations; Bible never listed.
- Tracks: a swap regenerates today's title; a swap when today's is done says
  so; series with no item titles cleanly; set item; a Tuesday track shows only
  on Tuesdays; a track without timing asks; remove a track then undo brings it
  back; undo after a same name track was added refuses.
- Recurring: "every Sunday" stores weekdays 7; Thursday; edit weekdays; stop
  and undo; recurring move to tomorrow skips today and names the next day.
- Fuzzy: "bank thing" finds "Call the bank"; two candidates ask; "the second
  one" acts; "neither" writes nothing; a 0.20 lead acts; two exact ask; a done
  task says already done.
- Undo: after delete restores; after complete removes the completion and the
  track advance; after a later change refuses; after a list add refuses
  without reaching past it; after 30 min, 410; idempotent retry returns the
  same answer; reused key with another body, 422.
- Stale assignment: an old assignment is 409 and nothing changes; a missing
  one acts.
- Calendar move: a Google timeout read back as moved, not moved, and unreadable.
- F13: "add stretch every Sunday at 9" writes nothing and asks.
- Seed: a first run creates every item; a second writes zero rows; a
  placeholder title refuses; `--pause` then `--resume` restores exactly.
- Recommender: never returns a book in any book row; ignores pending memories.
- Acceptance scenarios in `acceptance/scenarios/tasks.toml` and a new
  `tracks.toml` for each voice phrase above.

## Out of scope

Redo, multi change messages, monthly or every other week repeats, recurring
tasks on later day sections, a Nova tracks or shelf screen (tracks are edited
by voice and chat in this phase), checking a recommended book exists.

## Book categories (revision 3 amendment, owner request Nov 29 2026)

Applies to piece B. Categories are stored data, never code.

**Schema (in 053).**
- `book_categories (id INTEGER PRIMARY KEY, name TEXT NOT NULL, position
  INTEGER NOT NULL, archived_at TEXT)`, unique on `lower(name)` where not
  archived.
- `books.category_id INTEGER` (nullable).
- The `books.status` CHECK adds `'on_deck'`: a candidate he was told to
  consider. It is not in the queue, not in the read list, and never gets a task.

**Choosing the category.** For each active category, its last read date is the
newest `finished_on` of a finished, not skimmed book in it. A finished book
with null `finished_on` (before MILES) counts as read, older than any dated
one. A category with no read book is the longest without reading. The pick
comes from the category whose last read is oldest, with ties going to the
lower `position`.

**Weights.** `book_categories.weight REAL NOT NULL DEFAULT 1`, between 0.25
and 4. The ranking uses weighted gap = days since that category's last read ×
weight, and the highest weighted gap wins. A category never read ranks above
every read one; among never read ones, the higher weight wins, then the lower
position. Before MILES books count as read on a date older than any dated one
(for the gap, 3650 days). Voice: "weight <category> double" (2), "normal
weight for <category>" (1), and "set <category> weight to N". Each is logged
and undoable. The seed file's optional `category_weights` map sets the
starting weights. Tests: with equal gaps a weight 2 category wins; at 10 days
×2 against 15 days ×1, the weighted category wins; never read beats any read
category; an out of range weight is refused.

**Picking.** `recommend_book` takes an optional `category`. Without it, code
chooses the category as above. The tool gives the model that category's
`on_deck` books first, plus the context in Recommendation. The model answers
one book, with a one line reason that names the category. It can name an
on deck book or a new book in that category. The exclusion check runs against
every book row except `on_deck` ones: any status, skimmed or not. An on deck
book can be picked, and it is the preferred choice.

**Free to read note.** He reads ebooks on an iPad through Libby, Kindle or
Apple Books. The pick can carry one short availability note, and it must
never claim more than code can back up:
- When the model gives a first publication year of 1930 or earlier (US
  public domain as of 2026), the note says "Likely public domain (first
  published <year>), so it's probably free on Apple Books or Kindle." The
  word "likely" stays, because code cannot verify the year.
- Otherwise the note says "Check Libby for a free loan." It never says a
  book *is* on Libby, because availability is not checked.
- Tests: a book with year 1903 gets the public domain note. A 2011 book gets
  the Libby note. No reply claims verified availability.

**Override.** "give me something from <category> instead" matches the
category with the matching rule and reruns the tool with it. If no category
matches, it writes nothing and lists the categories.

**Accepting.** "yes" or "add it" puts the pick in the queue with its
category. When the queue was empty, the pick starts reading at once, which
asks the table of contents question. An on deck book moves from `on_deck` to
`queued` or `reading`. A new book is created with the chosen category. It is
undoable.

**Editing categories by voice and chat**, each a logged, undoable change:
"add a category X", "rename category X to Y", "remove category X" (archives
it; its books keep a null category in reads), "put <book> in <category>",
"what categories do I have", and "add <book> to my on deck list in
<category>".

**Seed.** The private file gains a `categories` list, written in its order
as `position`, and an optional `category` on each book. It also gains books
with `"status": "on_deck"`. An unknown category name in a book makes the seed
refuse, naming the book.

**Tests.**
- Never read categories rank first; ties go by position.
- A category whose last read is oldest is chosen over newer ones.
- Before MILES books rank older than dated ones.
- Skimmed books do not count as read.
- An on deck pick is allowed, and a read, queued or reading book is refused.
- The override picks from the named category; an unknown category lists them.
- Accepting an on deck pick moves it to reading when the queue was empty.
- A category rename and its undo.
- The seed refuses an unknown category.

## Media and links (owner request Nov 29 2026)

**Probe (Nov 29 2026, read only, no keys).**
- The iTunes Search API (`itunes.apple.com/search?media=podcast&term=...`)
  returns `collectionName`, `artistName` and `collectionViewUrl` (for example
  `https://podcasts.apple.com/us/podcast/<slug>/id<digits>?uo=4`). A specific
  name returned exactly one match. A network name returned several shows, and
  the right one was first.
- YouTube oEmbed (`youtube.com/oembed?url=<video or playlist url>&format=json`)
  answers 200 with `title`, `author_name` and `type` for a real playlist, and
  400 for a made up playlist id.
- A YouTube channel page (`youtube.com/@<handle>`) answers 200 with a `<title>`
  of `<channel name> - YouTube` and `canonicalBaseUrl` `/@<handle>`; a made up
  handle answers 404. oEmbed does not take channel URLs.
- Spotify is dropped: he uses Apple Podcasts and YouTube. Apple Music does not
  carry these podcasts; Apple Podcasts links open the Podcasts app.

**Recommendations can be media.** `recommend_book` becomes `recommend`, with a
`medium` of `book` (the default), `podcast` or `video`. The category wheel,
weights, override and exclusion rules apply to all three. Podcasts and videos
are excluded when a track exists with that title, archived ones included.
"recommend a podcast" or "a video series about science" sets the medium. An
accepted podcast or video pick asks "How often?" and writes nothing until he
answers, under the same F13 rule as task timing. It then creates a `series`
or `simple` track carrying the link.

**Links are never typed by the model.**
- Podcast: code looks the title up with iTunes Search, takes the first
  result whose name matches with the matching rule, and uses its
  `collectionViewUrl` with `?uo=4` removed.
- Video: the model may propose a YouTube URL. Code accepts it only when
  oEmbed answers 200 and the returned title matches the pick with the
  matching rule.
- With no verified link, the pick is shown without one and says "I couldn't
  find a link." A lookup timeout of 5 seconds counts as no link.
- A link he gives in chat ("link Show C to <url>") is stored when it is
  https and on youtube.com, youtu.be or podcasts.apple.com, and passes the
  check above (a YouTube channel link: the page answers 200 and its title
  matches the slot with the matching rule).

**Schema (in 053).**
- `tracks.link TEXT` and `tracks.link_kind TEXT CHECK IN ('youtube',
  'apple_podcasts')`.
- `books.app TEXT CHECK IN ('books','kindle','libby','physical')`, null when
  unknown. `physical` means a print copy: no link, and he is never asked.

**Task object.** A new field `link` holds `{"url", "kind", "label"}` or null:
- A `series` or `simple` track task carries its track link (kind `youtube` or
  `apple_podcasts`).
- The main book task carries the app link of the reading book, kind `app`.
  Only the app is opened, never a specific book:
  - `books` opens `ibooks://` ("Open Books")
  - `kindle` opens `kindle://` ("Open Kindle")
  - `libby` opens `libby://` ("Open Libby")
- Every other task has a null `link`.
- The recommendation reply carries the same `link` object in its chat
  payload.

Voice and chat: "<book> is in Kindle" / "in Apple Books" / "I borrowed <book>
on Libby" / "I have the physical copy of <book>" set `books.app`. Each is logged and undoable.

**Nova.**
- A task row with a link shows a small tappable link button. A chat
  recommendation shows the link as a tappable button under the reply.
- Web links open with `UIApplication.open`, which hands Apple Podcasts
  and YouTube links to their apps when installed.
- App links: the three schemes go in `LSApplicationQueriesSchemes`. When
  `canOpenURL` is false, the button reads "Open the Kindle app" with no
  action. The schemes are verified on his iPhone during the Nova piece; a
  scheme that fails there is dropped and recorded in KNOWN_LIMITS.

**Seed.** Slots and books take an optional `link` (url and kind) and `app`.
The seed checks each link as above before writing. A link that fails the
check makes the seed refuse, naming the slot.

**Tests.**
- A podcast link comes from the lookup and never from model text.
- A video URL whose oEmbed check fails or whose title doesn't match is
  dropped.
- A lookup timeout gives "I couldn't find a link."
- A non allowed host (Spotify included) is refused.
- A YouTube channel link is accepted on a 200 page with a matching title
  and refused on a 404.
- An accepted podcast pick asks how often and writes nothing until answered.
- The book task link follows the reading book's app and is null when the
  app is unknown.
- The Task `link` field is null for ordinary tasks.
- A recommendation excludes an existing or archived track title.

## Follow the latest episode (owner request Nov 29 2026)

**Probe (Nov 29 2026, read only, no keys).** A YouTube playlist feed
(`youtube.com/feeds/videos.xml?playlist_id=<id>`) answers 200 with Atom XML
and 14 entries. Each entry has `yt:videoId`, `title` and `published`. In the
weekly show's playlist the entries were one a week, posted on Thursdays. The
playlist's oEmbed gives the show title and channel.

**Behavior.**
- A slot can set `follow = 'latest'` and a YouTube playlist link.
- When today's task for that slot is built, code reads the feed, with a 5
  second timeout and a cache of at most once an hour, and picks the newest
  entry whose video id is not already logged in `track_log` for this track.
- That entry becomes the task link (`youtube.com/watch?v=<id>`). Its label is
  the episode title, cut to 60 characters. The task title stays the slot
  title ("Watch <show>").
- Completing the task logs the video id in `track_log.label`, so next week
  links the next new episode.
- When no new episode is out yet, or the feed fails, the link falls back to
  the playlist and the label says "Latest episode not out yet". When the
  fetch failed, the label says "Couldn't check for a new episode" instead.
- Nothing about the episode is ever invented: the title and id come only
  from the feed.

**Schema (in 053).** `tracks.follow TEXT CHECK (follow IS NULL OR follow =
'latest')`.

**Voice and chat.** "follow the latest episode of <slot>" and "stop following
<slot>". Each is logged and undoable. "what's the latest <slot>" reads the
newest entry's title and date. It is read only.

**Tests**, with a fake feed:
- The newest unlogged entry is linked.
- After completion, the next week's newer entry is linked.
- With no newer entry, the link falls back to the playlist with "not out
  yet".
- On a timeout or a 404, it falls back to the playlist with "Couldn't check".
- Malformed XML is handled like a failed fetch.
- The cache stops a second fetch within the hour.
- Test: a book with app physical has a null task link.
