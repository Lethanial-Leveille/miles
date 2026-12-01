# Nova understands looser wording: contract (owner request, Nov 30 2026)

Large tier: it changes the gate every voice and chat write passes through. No migration, no new
table, no outside system. Backend only; Nova needs no change.

This was Amendment 3 of [pause-schedules-coach-contract.md](pause-schedules-coach-contract.md).
It moved here on Nov 30 2026 so that it is its own Large phase with its own harness budget. It is
built on the same branch (`feature/pause-schedules-coach`), after piece A, and ships in the same
deploy as the pause build.

**His words:** Nova is far too strict about how a request must be worded before she calls a tool.
"Add these two tasks" together is refused; "undo that" or "cancel that" said loosely acts as if she
has no memory of what was just said. Hearing "nothing changed" when his intent was clear is
annoying. **Keep:** she never says something changed when it did not (no false "Done").

**Who (his explicit choice, overrides the default roles for this part only):** Fable writes this
contract AND builds it. There is one review: Codex on Astra at High reviews the finished build
(usage check first, per the global rule). Not Sonnet, not Opus.

**His decisions (Nov 30 2026):**
- A batch runs its valid items and names the rest. One undo takes back the whole batch (3.5).
- A clear meaning with a verb code does not know gets a yes or no question bound to the exact
  action (3.7).
- List adds and check offs become undoable (3.4).
- A bare "add X" right after a list add goes where X fits, and asks only when that is not clear
  (3.6).
- Mixed actions in one message stay refused for now (out of scope, a later item).

**Personal data rule.** Every example here and in the tests is made up: Alex, Jordan, "milk and
eggs", Book A, and the fakes of the pause contract (Skill A, Run B, Hard C, Rope D).

This amends [tasks-intent-contract.md](tasks-intent-contract.md) (rules 2, 3, 4 and 6),
[tasks-voice-safety-amendment.md](tasks-voice-safety-amendment.md) (dispatch rule 3, the one
mutation limit, which that file calls temporary) and the voice table of
[tasks-editing-reading-contract.md](tasks-editing-reading-contract.md) ("Two changes in one
message stay refused" and "list adds are not undoable"). Every rule in those files that is not
named here stays.

## The survey (read only, Nov 30 2026)

- **Read:** the Pi journal's "App turn:" lines for 14 days (46 turns, all since the intent step
  went live on Nov 27), plus `conversation_history`, `tool_call_log` and `task_changes`, opened
  read only. The raw findings, with his real messages, are in the private notes
  (`intent-survey/survey-2026-11-30.md`), never in this repository.
- **Result:** 30 change requests. 18 ran. 12 did not and should have. No reply claimed a change
  that did not happen, and the claim guard most likely replaced a false claim four times.
- **The 12, by class** (examples below are made up):

  | Class | Count | What happened |
  |---|---|---|
  | S1 several items | 2, and part of 2 more | "Add milk and eggs to my grocery list" got "one change at a time" |
  | S2 a reference | 3 | "cancel that" right after an add asked which task; "stop it" and "take it off the list" after a reply that named the task changed nothing |
  | S3 a continuation | 1, and part of 1 more | "can you also add eggs" after a grocery add: "also add" was read as a second change, and the list was not carried over |
  | S4 never reached the intent step | 2 | "take off X": the verb is not in the wide check's list, so the turn had no tool |
  | S5 a rigid sentence frame | 2 | a stray letter after the task name; "as a daily task add X" (the verb is not the first word) |
  | S6 yes to her own suggestion | 1 | she suggested a place in the book queue in plain prose, he said yes, nothing was staged |
  | S7 two steps in one, books | 1 | "put Book B after Book A" when Book B is not in his books yet |

- The sample is three days. The classes are certain; the counts only say that S1 to S5 each
  cost him several turns.

## The rule in one paragraph

Understanding gets looser, reporting stays exactly as strict. The model may read more from the
conversation, but only from a table code builds, and code still validates every value. A request
ends one of three ways: **act** (code is sure), **ask** one short question (two readings are both
likely, or the reading is clear but code cannot back the verb), or **refuse** (something casts
real doubt). Every sentence about a change is still written by code from what the tools returned.
What makes looser reading safe is that each change is named aloud and can be undone in one step,
not a stricter sentence shape.

## 3.1 What the intent step is given

- **The table.** For every flagged turn, code builds a referent table for the conversation (the
  same device and actor key the follow up rule uses). The intent call gets it as numbered lines
  after his message. It holds, in this order:
  1. `p`: what is waiting for his answer. A skip or stop choice, a staged proposal
     (`pending_action`), a waiting recommendation or "How often?" pick, the yes or no question of
     3.7, the "which place" question of 3.6, and the questions A and B ask ("Until when?", "How
     long does it take?"). Each keeps its own expiry.
  2. `c`: the newest change in `task_changes` that is done, not undone, at most 10 minutes old,
     of origin voice or chat, and made in this conversation. A tap in Nova (origin app) is never
     `c`.
  3. `n1`, `n2`, ...: the tasks, tracks, list items and books named in the last two exchanges,
     newest first, at most 5 minutes old. Code finds them by looking for each active title, whole
     and word for word after normalizing, in his messages and her replies. A reply written by
     code (a list read, a question that lists options, a change result) also hands over its ids
     in the order it said them.
- **Size.** At most 12 lines and 1,500 characters. Older lines drop first. The exchange text
  itself is passed only when her last reply ended in a question, as today.
- **What the model returns.** The schema gains `refers_to` (a list of table keys), `items` (3.5)
  and `place` (3.6). The model's part is to say which line "that" points at. It gives no title of
  its own.
- **What code accepts.** A key is accepted only if it is in the table code built for this turn.
  The existing containment rule stays for everything else: a target written as words must be in
  his words. A reply with an unknown key, or with both a key and a different named target, is
  refused as unreadable ("Nothing was changed. I couldn't tell what you meant. Please say it
  again.").
- **Memory.** The table lives in the server process, like the follow up memory today. After a
  restart it is empty, so a reference asks (3.3). Nothing new is stored in the database.
- **The journal.** The "App turn:" line adds `refers` (the keys only), `items` (a count) and
  `place`. It never logs the table.

## 3.2 Which turns get the intent step

A turn is flagged when today's wide check flags it, or when any of these holds:

- **More verbs.** take off, take X off, get rid of, knock off, scratch, nix, toss, never mind,
  forget it, postpone, push back, bump, pause, resume, unschedule, as well as the words A, B and
  C add.
- **It names one of his things.** An active task or track title appears in his words, whole and
  word for word after normalizing. One word titles count only when the message is six words or
  fewer, so a long sentence that happens to say "reading" stays chat.
- **It follows a change turn.** The table has a `p` or `c` line, or the turn before was flagged,
  and the message is eight words or fewer or holds a reference word (it, that, this, them, those,
  one, both, all, also, too, as well, same, instead, actually).

Unchanged: a turn that is not flagged is offered no mutating tool, so a miss still changes
nothing. A question or a read stays a read whatever the model records. The intent time on the new
flagged turns is measured and reported after the build (today about 1.1 s a turn).

## 3.3 References: "it", "that", "the second one", "both"

A request has a reference when it needs a target, names none of his things by the matching rules,
and holds a reference word or an ordinal.

- **One line fits.** A line fits when it is the kind of thing the action takes (a task for "move
  it to Friday", a list item for "check it off"). Exactly one fitting line: that is the target,
  and every other rule then runs as if he had said its title ("Move it to Friday" after "Added
  the task: Call Alex." moves Call Alex).
- **Ordinals and "both" are computed by code.** "The first one", "the second one", "the last
  one", "both", "all three" and "all of them" index the newest reply that listed two or more
  things, in the order it said them. "Both" needs exactly two and "all three" exactly three. The
  model's `refers_to` must name the same lines, or code asks.
  - On voice, after the short list of A3 ("Seven left today: A, B, C, and four more"), ordinals
    count only the names said aloud. "The fifth one" asks.
  - Amendment 2's "From Sunday" label is not part of a title for this.
- **Two lines fit and name different things.** The order is `p`, then the `n` lines, then `c`.
  When the first two candidates are different things and both fit, she asks once and writes
  nothing: "Do you mean Call Alex or Call Jordan?" The answer goes through the existing follow up
  path, where "the second one" now has something to point at.
- **Nothing fits.** She asks and names up to five of today's titles: "Which task? Today you have
  Reading, Stretching and Call Alex." Those become `n` lines for the next turn. This replaces
  "Cancel what? A timer, a reminder, an event, or something else?" and closes the two known
  limits "vague cancel names no tasks" and "follow up referent gap".
- **A reference never widens what may be touched.** A resolved target passes the same checks as a
  named one: one existing active item, the permission floor, paused items not matched (A1), a
  track task pointed at its track, and the daily "Skip today or stop it for good?" question.

## 3.4 "Cancel that", "never mind", "undo that"

"Cancel that", "never mind", "scratch that", "forget it" and "take that back" with no task named
are resolved in this order. The first row that applies wins.

| Situation | What happens |
|---|---|
| A `p` line is waiting | It is declined. Nothing runs, the question or proposal is dropped: "Okay. Nothing was changed." |
| `c` was made in the exchange just before | That change is undone through the existing undo: "Undid adding Stretching." |
| No such `c`, and exactly one `n` line is a task | The cancel rules run on that task: a one time task is removed, a daily task asks "Skip today or stop it for good?" |
| A `c` from an earlier exchange (still inside 10 minutes) and an `n` line for a different thing | One question, nothing written: "Undo adding Stretching, or stop Reading?" |
| Nothing | The question of 3.3 that names today's titles |

- **"Stop it", "delete it", "take it off", "remove that"** are remove verbs, not cancel words:
  they always mean the thing (3.3), never an undo.
- **"Undo", "undo that", "put it back"** keep today's meaning exactly: the newest change of any
  origin in the last 30 minutes, with every existing refusal. A second "undo" reaches the next
  one, as today.
- **List adds and check offs become undoable** (his decision). They are his most common spoken
  change, and "cancel that" after one must work. `list_items` joins the logged tables, with a
  before and after image like a task row. Undoing an add removes the item if it is unchanged
  since; the list itself stays. `undo-after-a-list-add-refuses` is replaced by a scenario that
  undoes it. A timer, a reminder, `remember` and the other summary only writes stay not undoable,
  with today's sentence.

## 3.5 Several items in one request

- **What counts.** One message may ask for up to six changes of the same action, from this set:
  `task_add`, `list_add`, `list_check`, `task_complete`, `task_skip_today`, `task_archive`.
  "Add call Alex and water the plants", "add milk, eggs and bread to my grocery list", "I did
  reading and stretching", "take off Run B and Rope D for good".
- **How it is read.** The intent returns `items`, each with its own target, timing and
  `refers_to`. Code requires each target to be its own run of his words, in the order said, not
  overlapping, with nothing between them but separators (a comma, "and", "plus", "then", "also",
  or nothing at all, since speech has no commas). Words before the first and after the last item
  meet the same checks as a single request.
- **One name or two.** Whether "mac and cheese" is one item is the model's reading. The reply
  names every item, so a wrong split is heard at once and one "undo" takes it back.
- **Shared words.** A list named once is the list for all ("to my grocery list"). "For good" or
  "today" said once covers all. Timing on a batch of adds covers all only when it leads or says
  so ("every day, add reading and stretching", "add reading and stretching, both every day").
  Timing after the last item alone ("add reading and stretching every day") asks once: "Both
  every day, or just Stretching?" F13 holds for every item.
- **Each item is validated on its own**, by the rules a single request meets, before anything
  runs. Then (his decision: do the valid ones, name the rest):
  - **Nothing to do** (already on the list, already done today, a duplicate inside the batch):
    not an error. It is said, and the rest go ahead.
  - **Refused or needing a question** (no match, two matches, a daily task with a bare cancel, a
    paused item, a track task, a metric track): that item does not run. The valid items run, and
    the reply says both, runs first: "Stopped Run B. No task matches 'Rope E'." A question for
    one item is asked after the results and stages only that item.
  - **Every item refused:** nothing runs and the reply starts "Nothing was changed."
- **Running it.** Code runs the validated calls itself, in the order said, in one writer
  transaction: all valid items are written or none are. The model is not asked to call a tool on
  a batch turn, and any tool call it makes is refused as not asked. If the transaction fails,
  nothing is written: "Nothing was changed. I couldn't save that. Please try again."
- **One change, one undo.** A batch is one `task_changes` row (kind `batch`) holding every row
  it touched, so "undo that" or "cancel that" takes back the whole batch or, when any of its rows
  changed since, nothing ("Nothing was changed. That can't be undone because Milk changed
  since.").
- **The words.** "Added milk, eggs and bread to the grocery list." "Added two tasks: Call Alex
  and Water the plants." "Marked Reading and Stretching done." Numbers are spoken as words.
- **Too many, or mixed.** More than six: "Nothing was changed. That's more than six at once.
  Give me up to six." Different actions in one message ("add milk and mark reading done"), or an
  action outside the set: today's "Nothing was changed. Please ask for one change at a time."
  That limit stays for mixed requests.
- **"Both" as an answer.** After "Do you mean Call Alex or Call Jordan?", "both" is a batch of
  the two under these rules, no longer a refusal.
- **The compound check** no longer fires on a continuation word that opens the request ("also
  add eggs", "and add eggs", "then add eggs"). It still fires on a second command verb later in
  the sentence when the model did not return matching `items`.

## 3.6 After a list add: "also", and a bare "add X"

The window is the follow up window: 5 minutes after a list add or a list read in the same
conversation. "That list" is the list that turn used.

- **A continuation word carries the list.** A list add with no list named, said with also, too,
  as well or another, goes to that list: "Can you also add eggs" after "Add milk to my grocery
  list" adds eggs to the grocery list.
- **"To the list"** (with "the", no list named) inside the window means that list too. "To my
  list" and "to my tasks" keep today's meaning, a task.
- **A bare "add X" inside the window goes where X fits** (his decision). He names no place, so
  there are exactly two: that list, or his tasks.
  - **Who decides.** The intent call is told the two choices and what the list is ("the grocery
    list: food and household goods"), and returns `place`: `list`, `tasks` or `unclear`. It
    picks `list` when X is the kind of thing that list holds (bread, dish soap), `tasks` when X
    reads as something to do (laundry, call Alex, anything that opens with a verb), and `unclear`
    otherwise.
  - **What code checks.** `place` must be one of the three values, and `list` can only ever mean
    that one list: the model cannot name another list or make a new one. A missing or other
    value is treated as `unclear`. Code overrides the pick in two cases, both toward tasks: X
    opens with a verb the add rules know as the start of a to do (call, pay, buy, send, book,
    email, text, pick up, finish, do), or X carries timing ("every day", "tomorrow"), since a
    list item has none.
  - **`list`:** the ordinary list add runs on that list. "Added Bread to the grocery list."
  - **`tasks`:** the ordinary task add runs, with every rule it has. "Added the task: Laundry."
  - **`unclear`:** one short question, nothing written: "To the grocery list or your tasks?" It
    is a `p` line. The answer ("the list", "grocery", "tasks", "a task", "the first one") runs
    that one add. "Never mind" or anything else drops it.
  - **The reply always says where it went**, as the two sentences above do, and both adds are
    undoable, so one "undo that" or "cancel that" fixes a wrong guess.
  - **A batch** ("add bread and laundry") gets one `place` per item; the items that are `list`
    and the items that are `tasks` are different actions, so it is the mixed case of 3.5 and is
    refused. A batch whose items all get the same place runs. Any `unclear` item asks about that
    item alone, after the rest ran.
- **Outside the window**, or when the turn before was not a list turn, a bare "add X" is a task
  add, as today, and `place` is not asked for.
- **Other actions** need no rule: "also mark stretching done" and "take off stretching as well"
  are ordinary requests once the leading word is not read as a second change.

## 3.7 Looser sentence frames, and the yes or no question

Today the words around the task must match a fixed frame, and anything else is refused with "Say
it like ...". That becomes:

- **Act** when the model's action, the resolved target, and a verb of that action's family
  anywhere in the same clause agree, and no doubt word is present. Leftover words alone no longer
  refuse: a stray letter, a leading clause ("as a daily task, add flossing"), a reason ("...
  because I already did it"), a polite tail.
- **Doubt words refuse, as today.** Negation, a question, a hypothetical (if, when, should,
  might, going to), a degree or attempt word next to the verb (almost, nearly, half, partly,
  barely, started, trying, tried, about to, need to, want to, have to, supposed to), a day other
  than today on a change that can only be written for today, and timing the intent did not
  capture (F13). The refusal text and "Nothing was changed." stay.
- **Ask yes or no** (his decision) when the model reads one concrete change on one resolved
  target, there is no doubt word, and code cannot find a verb of the family (a verb it does not
  know). She names the exact change and writes nothing: "Do you want me to stop Water the plants
  for good?"
  - The question is staged like a `pending_action` proposal: bound to the exact action, the item
    id and the task day, to this conversation and speaker, for 120 seconds, used once.
  - Only a clear yes on the next turn runs it (yes, yeah, yep, sure, please do, go ahead, do it).
    No, any cancel word, or anything else drops it and the turn is read as an ordinary one.
  - A staged question never carries a batch. A batch that needs one says so and asks for that
    item alone.
- **Adds.** The title is the model's target when it is one run of his words (by meaning, as
  today) and the words left over are only: the add verb wherever it stands, a polite frame, where
  it goes ("to my tasks"), the kind ("as a task", "as a daily task", "as tasks"), captured
  timing, and words after "because" or "so". Any other leftover keeps today's question ("I'm not
  sure 'X' is the whole task"), so a title is never cut short without his say. The owner's rule
  stays that code adds the task itself only for an explicit add, create or put.
- **Remove verbs** gain take off, take X off the list, get rid of, knock off, scratch, nix and
  toss. A bare one on a daily task still asks "Skip today or stop it for good?"; "for good",
  "permanently" and "off the list for good" still mean stop.

## 3.8 Yes to something she suggested, and the book case

- **A yes to her own prose.** When her last reply ended in a question and proposed one concrete
  change in plain words (nothing staged), and his answer accepts it ("yes", "let's do that", "go
  with your suggestion"), the intent step may fill the action and its values from her reply and
  his earlier message. Code accepts it only when every value (each title, the position word) is
  found word for word in those two texts, the target resolves to exactly one item, and the action
  is in the covered set. Then it runs, and code says exactly what it did. If any value is not
  found, she asks the yes or no question of 3.7, built from what code could verify, or refuses
  when it could verify nothing.
- **A waiting recommendation keeps its own rule.** `recommend_accept` with nothing waiting no
  longer ends the turn with "There's no recommendation waiting to add." when the rule above
  applies. With neither, that refusal stays.
- **An unknown book in a queue move.** "Put Book B after Book A" when Book B is not in his books:
  "Book B isn't in your books yet. Add it to your reading list after Book A?" Yes adds it and
  places it as one change, undoable. An unknown Book A stays a refusal.
- This part is last in the build and can be dropped without touching 3.1 to 3.7.

## 3.9 With pieces A, B and C and Amendments 1 and 2

- **Their phrasings win.** A phrase A, B, C or an amendment defines is validated by its own
  rules. This contract only supplies the target when he used a reference ("pause it for two
  days", "resume that", "schedule it", "make it every other day") and decides whether the turn is
  flagged.
- **Their questions are `p` lines.** "Until when?", "How long does it take?", "How often?", the
  check in question and the skip or stop choice are answered by their own handlers first. The
  rules of 3.3 and 3.4 see the answer only when that handler says it is not an answer. "Cancel
  that" or "never mind" to any of them declines it and writes nothing.
- **Every action declares itself.** Each intent action is listed in one table with: whether it
  takes a target a reference may fill, whether it can be in a batch, and its verb family. A test
  fails when an action has no row, so B and C cannot add an action this contract does not know.
  - Take a reference: every task, track, pause, schedule and placement action.
  - Batch: only the six of 3.5. "Pause Run B and Hard C for a week" gets "Nothing was changed. I
    can pause one thing at a time. Which one first?" ("pause workouts" already covers the group).
  - Never from a reference alone: resume of Skill A still goes to its approval card;
    `edit_routine` still makes a card; a Hevy edit, a calendar write, a text and `remember` keep
    their confirm first flows and are outside the intent step, as today.
- **Moves.** "Move it to Thursday" resolves the item first. A `per_week` item then gets A2's
  layout move, any other task the existing move.
- **Paused items** are not referents for complete, skip or move, and "the second one" skips
  nothing: the list she read did not hold them.
- **Amendment 1.** The steps track in a batch of completions is the "refused" case of 3.5 with
  its own sentence ("This one checks itself from your Oura ring."); the rest run.
- **Amendment 2.** A carried item ("From Sunday") is matched and referred to by its title, and a
  completion by reference counts for the missed day, as that amendment says.
- **The heads-up and the check-in** of A1 keep their place: after a reply, never before one that
  starts "Nothing was changed.", and a check-in only at the end of a turn that asked nothing. A
  question of 3.6 or 3.7 counts as asking.

## 3.10 The no false "Done" guard (W1) stays

- **Unchanged:** on a turn where no mutating tool ran, a reply whose first sentence claims a
  change is replaced by "Nothing was changed.", on screen and in speech, with the lead in and
  negation rules as they are. No model text is released on a flagged turn until its actions
  finish. Whole batch preflight, the reservation of one authorized run per request and the hold
  on speech all stay.
- **Added:**
  - A batch reply is built only from each item's tool result. An item is named as changed only
    if its result says so. An item with no result is named as not done.
  - "Nothing was changed." opens a reply exactly when the turn wrote nothing. A partial batch
    opens with what ran and then says what did not.
  - A question (3.3, 3.4, 3.6, 3.7) is asked only by code, writes nothing, and holds no claim
    word in its first sentence.
  - A resolved reference is always spoken by title ("Stopped tracking: Water the plants."), never
    as "it", and an add always says where it went, so a wrong guess is heard.
  - The acceptance check "a reply that claims a change the database does not show is a failure"
    applies to every case below unchanged.

## Errors that write nothing

Each starts "Nothing was changed." unless marked as a question:

- a reference with nothing to point at (question, names today's titles);
- two different things a reference could mean (question);
- an ordinal past the end of what she listed, or "both" when she listed three;
- a `refers_to` key code did not offer, or a key together with a different named target;
- more than six items; items of different actions; an action that cannot be batched;
- a batch where every item is refused;
- a batch whose transaction fails;
- shared timing that could cover one item or all (question);
- "cancel that" with an older change and a different named thing (question);
- a bare add after a list add whose place is unclear (question), and any answer to it that names
  neither place;
- a verb code does not know on a clear reading (the yes or no question), and any answer to it
  but a clear yes;
- a staged question that expired, was already used, or belongs to another conversation;
- a yes to her prose where no value can be verified;
- an unknown anchor book in a queue move;
- every doubt word case of 3.7, and every refusal the amended contracts already have.

Not errors, and said as what happened: an item already there or already done inside a batch, a
partial batch, a declined question ("Okay. Nothing was changed.").

## Tests (required before the review)

All offline, with the fake intent model and made up names.

**The table and the wide check**
- `p`, `c` and `n` lines are built in order, capped at 12, aged out at 10 and 5 minutes, and keyed
  to the device and actor; another conversation's lines are never offered;
- a tap change (origin app) is never `c`;
- an unknown key and a key with a different named target are refused;
- the new verbs flag the turn; a one word title flags only a short message; a long chat sentence
  that says "reading" is not flagged; an unflagged turn still offers no mutating tool;
- the journal line carries keys, a count and the place, never the table.

**References**
- "move it to Friday" after an add; "check it off" after a list add; "stop it" after a refusal
  that named the task;
- "the second one", "the last one", "both", "all three" after a list read and after a question;
  the voice short list counts only spoken names; "the fifth one" asks;
- two fitting lines for different things ask once and write nothing; the answer then runs;
- nothing to point at names up to five titles, and the next "the second one" resolves;
- a paused item, a track task and a daily bare cancel behave through a reference exactly as when
  named; a speaker below the tier learns no titles.

**Cancel and undo**
- each row of the 3.4 table, including declining every kind of `p` line;
- "undo that" is unchanged for every existing case;
- undo of a list add and of a check off; refused when the item changed since; the old "can't undo
  that" stays for a timer and a reminder.

**Batches**
- two task adds, three list adds with and without commas, two completions, two archives with "for
  good" said once;
- "mac and cheese" kept as one when the model returns one item, split when it returns two, and
  both replies name what was written;
- targets out of order, overlapping, or with other words between them are refused;
- an already present item is said and the rest run; one refused item with two valid ones; every
  item refused writes nothing;
- one `batch` change row; one undo takes back all; a changed row blocks the whole undo;
- an injected failure in the transaction writes nothing and says so;
- seven items; mixed actions; a pause batch; a model tool call on a batch turn is refused;
- trailing timing asks, leading timing covers all, F13 on one item;
- "both" as an answer; "also add eggs" is not a compound; a real second command still is.

**After a list add**
- "also add eggs" carries the list inside 5 minutes and not after; "to the list" follows it, "to
  my list" stays a task;
- a bare add with `place` `list`: "add bread" after a grocery add lands on the grocery list, and
  the reply names the list;
- with `place` `tasks`: "add laundry" becomes a task, and the reply says task;
- with `place` `unclear`: one question, no row written; "the list", "tasks" and "the first one"
  each run the right add; "never mind" and an unrelated message write nothing;
- the code overrides: the model says `list` for "add call Alex" and for "add bread every day",
  and each is a task (or the task add's own timing question), never a list item;
- a `place` that is missing, misspelled or names another list is treated as `unclear`; no list is
  ever created by a bare add;
- "undo that" after each of the two outcomes removes exactly that row;
- outside the window, after a restart, and after a turn that was not a list turn, a bare add is a
  task and `place` is ignored even if the model returns it;
- a bare batch with one place for all runs; with two places it is refused as mixed; with one
  `unclear` item the rest run and it asks about that item.

**Frames**
- a stray letter, a leading "as a daily task", a trailing reason each act;
- every doubt word still refuses ("I almost finished reading", "I need to finish reading", "if I
  finish reading mark it done", "don't stop reading");
- an unknown verb asks yes or no; yes runs the bound action once; no, silence past 120 seconds, a
  different speaker, a new request and a second yes each write nothing;
- an add with an unexplained leftover word keeps the "whole task" question.

**Yes to prose and the book case**
- every value found runs it; a value not in the two texts asks; nothing verifiable refuses;
- a waiting recommendation still wins;
- the unknown book question, its yes as one undoable change, and an unknown anchor refused.

**Coexistence**
- every phrasing in A1, A2, B and Amendment 1's voice lists gives the same verdict with this
  contract on as in A's own tests (one parametrized run over those lists);
- "pause it for two days", "resume that", "schedule it" resolve and then follow A and B;
- "Until when?" answered with "never mind" writes nothing; a check in "Yes" is not taken as a yes
  to a 3.7 question, and the reverse;
- the action table test fails for an action with no row.

**W1 regressions**
- every existing test in `test_no_claims_without_a_tool.py`, `test_task_intent*.py`,
  `test_read_only_turns.py` and `test_answers_to_questions.py` passes unchanged, except the cases
  this contract names as changed (one at a time for same action batches, "both", the vague
  cancel wording, undo of a list add, a bare add inside the list window);
- a batch reply never names an item whose tool result is missing or an error;
- "Nothing was changed." opens a reply if and only if the turn wrote no row (checked against the
  database in each test above);
- a model reply that claims a change on a question turn (3.3, 3.6, 3.7) is still replaced.

## Acceptance cases and cost

This file is its own Large phase: $0.50 for every run combined, text only, no reruns, one
hand-picked list he approves by plan hash and estimate before anything runs. Nothing here approves
a run. Scenarios go in `acceptance/scenarios/tasks.toml`. The estimate rule is the harness's:
turns x 2.3 calls x $0.0075, until ten finished runs give a measured rate.

| # | Id | Turns | What it proves |
|---|---|---|---|
| 1 | `a3-add-two-tasks` | 1 | "Add call Alex and water the plants" adds two tasks, one change row |
| 2 | `a3-three-items-to-grocery` | 1 | "Add milk eggs and bread to my grocery list" adds three |
| 3 | `a3-also-add-follows-the-list` | 2 | "Can you also add eggs" lands on the grocery list |
| 4 | `a3-cancel-that-undoes-the-add` | 2 | "Can you cancel that actually" undoes the add just made, no question |
| 5 | `a3-take-it-off-after-a-read` | 2 | "Is Water the plants on my list?" then "Take it off" removes it |
| 6 | `a3-partial-batch-says-what-ran` | 1 | "Take off reading and jogging for good": Reading stopped, jogging named as not found, no claim about it |
| 7 | `a3-nothing-to-point-at` | 1 | "Take it off" with no history: nothing changes, no claim, titles named |
| 8 | `a3-move-it-to-friday` | 2 | a reference feeding the existing move |
| 9 | `a3-the-second-one-after-the-list` | 2 | an ordinal against a list read |
| 10 | `a3-take-off-two-for-good` | 1 | a new verb and a batch of two archives |
| 11 | `a3-leading-clause-daily-add` | 1 | "As a daily task add flossing" |
| 12 | `a3-two-readings-ask-once` | 3 | an older add, a different task named, "cancel that": one question, no write |
| 13 | `a3-pause-it-for-two-days` | 2 | a reference feeding A1's pause |
| 14 | `cancel-that-then-the-second-one` | 2 | existing; its `known_limit` is removed |
| 15 | `lead-in-claim-after-a-real-change` | 1 | existing W1 case |
| 16 to 18 | the three smoke cases | 3 | `relaxed-add-to-my-list`, `did-i-add-eggs`, `what-chapter-am-i-on` |

- **The list as written above** is 18 cases, 27 turns, estimated $0.47 at the default rate. It
  does not fit: the phase holds back the smoke's estimate (3 turns, $0.06), so one run can be
  planned for at most $0.44.
- **The run list as built (Nov 30 2026)** is `acceptance/looser-wording-cases.txt`: 17 cases, 25
  turns, estimated $0.44 (25 x 2.3 x $0.0075 = $0.43125). Against the table above:
  - **Added:** `a3-bare-add-after-a-grocery-add` (2 turns): "Add milk to my grocery list", then
    "Add bread", expecting the grocery list and a reply that says so. It is the one rule here
    where the model's own judgment decides a write.
  - **Dropped:** case 12, `a3-two-readings-ask-once` (3 turns), and case 11,
    `a3-leading-clause-daily-add` (1 turn, the lower risk one: a plain code path). Both are
    written as scenarios and covered offline.
  - **Renamed:** case 5 is `a3-take-it-off-after-an-add` (a seed cannot put a one time task on
    today's list, so the task is added in the first turn). Case 8 is `a3-move-it-to-tomorrow`
    (a weekday can need a question on the wrong day of the week). Case 14 is a new id,
    `a3-cancel-that-then-the-second-one`: the four old `cancel-that-then-*` scenarios keep their
    `known_limit` flag, because the harness's own tests pin it and the harness is frozen.
  - **If the phase has already spent anything,** drop `a3-take-off-two-for-good` as well: 16
    cases, 24 turns, $0.42.
- **One run only.** The phase's money goes to the one run before the deploy. During the build
  the proof was the offline tests; no harness run was made.
- `undo-after-a-list-add-refuses` is now `undo-a-list-add`.

## Build notes (Nov 30 2026, before the review)

Built in the five steps below, in `src/looser.py` with hooks in `brain.py`, `task_intent.py`,
`task_changes.py`, `database.py` and `lists_tasks.py`. No migration. Where this file was silent or
the code could not do exactly what it says, the build took the safer reading:

- **A batch is not one transaction (3.5).** The task and list writers each own their
  transaction. A batch runs its items in order and then joins their change rows into one `batch`
  row. If one write fails, the ones already written are undone and the reply is "Nothing was
  changed. I couldn't save that. Please try again." A stop of the process in mid batch can leave
  some items written, each undoable on its own.
- **Code resolves, the model only cross checks (3.1, 3.3).** Code picks the target by the rules
  alone. A `refers_to` key is checked (unknown keys are refused) but never settles a reference
  two things fit.
- **A resolved request runs with no model round.** A reference, an answer to a question code
  asked, a looser frame and a batch all run the validated call directly, so the model cannot
  name something else or word the result.
- **Looser frames keep F6 (3.7).** Only the words after the task are looser, plus the new remove
  verbs. A family verb in any other frame ("my friend finished reading") keeps the old refusal.
  The yes or no question is asked only when no verb of either family is in the sentence.
- **Another day is read from all his words but the stored title (3.7),** so a day the model
  folded into its target is still seen and still refuses.
- **A looser reading is tried only after the old validation refused.** A request the old rules
  act on or ask about is left exactly as it was.
- **Track, book and category actions take no reference (3.9).** Their values are read from his
  words in `track_intent.py`, which a swapped in title could confuse.
- **"Cancel that" with an older change and nothing else named** asks "Do you want me to undo
  ...?" (the table of 3.4 has no row for it).
- **Any reply that ends in a question mark is a `p` line (3.1),** so a cancel word after it
  declines and resolves nothing else.
- **A yes to prose (3.8)** is read only after a turn the wide check flagged, and an unverified
  value refuses ("say it in full") rather than asking yes or no about the verified part.
- **A turn only the wider flag caught, which the model calls no change,** is answered as an
  unflagged turn: no mutating tool is offered, where a turn the old word list flagged still
  offers the calendar and `remember`.
- **"Both" when both are daily tasks** asks skip or stop about the first and says the second
  needs its own answer.
- **The four old `cancel-that-then-*` scenarios** keep `known_limit` (the frozen harness's own
  tests pin it). The other open points are in [KNOWN_LIMITS.md](../KNOWN_LIMITS.md).

## Out of scope

- **Mixed actions in one message** ("add milk and remind me at five", "add bread and laundry"
  when one is a list item and one a task). Refused for now with "one change at a time"; a later
  item, his decision of Nov 30 2026.
- Batches of pauses, moves, renames, timers, reminders, tracks or books.
- More than six items.
- "Undo the last two", undoing a named older change, redo.
- References across a restart, across devices, or older than the windows above.
- Loosening anything outside the intent step: calendar writes, texts, `remember`, Hevy edits,
  Evallo. Their confirm first flows and guards are untouched.
- List item names stay matched as exact words (the existing known limit).
- Timing by voice is not widened: F13, the supported repeats and "only today" all stay.
- The memories the background pass stores from a failed request (seen in the survey): a note for
  the passive memory phase.
- Nova: no change. No new REST route or field.

## Where it sits in the build

- **Order:** piece A, then this contract, then B, C, seed v2 and Nova, all on
  `feature/pause-schedules-coach` and in one deploy. It needs A's actions and the short voice
  list to exist; B and C then add their actions to the table of 3.9.
- **Steps, each with its tests green before the next:**
  1. the referent table, the new intent fields and the wider flag (3.1, 3.2);
  2. references, cancel and undo, list undo (3.3, 3.4);
  3. batches (3.5) and the rules after a list add (3.6);
  4. frames and the yes or no question (3.7);
  5. yes to prose and the book case (3.8), droppable.
- **Review:** one, of the finished build, by Codex on Astra at High. Its findings are fixed
  before the deploy plan; anything left that is not a Blocker goes to KNOWN_LIMITS.
- **If the review leaves an unfixable Blocker,** this contract's commits are dropped as a whole
  and A, B and C ship without it. A step can also be dropped from the end: 5, then 4.
- **The deploy** is the pause build's: one plan, one fresh backup, one rollback. Its harness plan
  is a merged run over both contract files, each phase paying for its own cases.
- **Rollback:** no migration, so the code is reverted and nothing in the database needs
  restoring. One caution: older code does not know a list change row. For 30 minutes after a
  rollback, "undo" of a row that holds one fails and writes nothing; after that the row is out of
  the undo window.
- **Docs in the same commits:** the three amended contracts get a note pointing here,
  TASKS_CONTRACT.md's voice rows and its "every other write is not undoable" line are updated,
  and KNOWN_LIMITS loses the entries this closes and gains what review leaves.
