# Known limits

Open findings that are not Blockers. Each was reviewed and deliberately left. Remove an entry when it is fixed.

Labels compare this branch with production (`main` at 51676b9), measured by running the same scripted model through both trees. **REGRESSION** means the branch behaves worse than production for that scenario. **PRE EXISTING** means production does the same or worse.

## Tutoring session follow ups

- **R1, no conditional update in Evallo (accepted, Nov 28 2026).** Between the Mac's last status read and its click there is a window of a few seconds. If he marks the same session in Evallo in those seconds, the tapped choice overwrites it. After the click the Mac reads Evallo again and reports what it shows. Canceled cannot be undone and emails the family, so it is verified only by reading the status back.

## First fix after this deploy

- **W1, a false "Done" on a misclassified no_change turn.** Closed for the first sentence. (1) An answer to her own question ("Stretching" after "Which one, reading or stretching?") now gets the intent step, so it can no longer fall through with no tool. It applies when her last reply for that device and actor ended in "?", was under five minutes old, and the message before it could have been a change. (2) On a turn where no mutating tool ran, a reply whose first sentence claims a change ("Stopped it", "Okay, I stopped it", "Laundry is removed", "Okay, done", "all set") is replaced by "Nothing was changed." on screen and in speech, the same rule the acceptance harness applies (Nov 28 2026, `fix/bug-batch-a`). A lead in sentence of Got it, Sure, Okay, Alright or Done is skipped and the next sentence is judged; a negation or "already" clears a claim only right next to the claim word; a sentence that places the change in the past (yesterday, earlier, last night, before, previously) is not a claim. Still not covered: a claim after the sentence that follows a lead in, a claim in a reply of two ordinary sentences when the first is not a lead in, a claim past 240 characters of one sentence, and a model that claims after a mutating tool refused something (that turn uses the code written reply). The follow up memory is kept in process, so it is lost on a restart, and "the second one" depends on the intent model reading the order of the options in her question correctly; a wrong pick of a one time task would archive it, a daily task still asks first. "Set reminders are listed below" is left alone on purpose, so a reply like "Set the table" is replaced.
- **Decision** `src/voice_action_safety.py` FIRST SENTENCE SCAN (owner, Nov 28 2026). Every no tool turn is scanned except questions, matching the acceptance harness exactly: the reply shows and speaks only once the sentence to judge is complete, so a long first sentence starts later; a short lead in (Got it, Sure, Okay, Alright, Done) is skipped; negation and "already" count only right next to the claim word, so "I already removed laundry" is not caught; a sentence with a past time word is not a claim, except when a claim word opens the reply ("Added milk yesterday" is still replaced, because the gate has already dropped it). The harness copy must change the same way as this one.

## Left after the intent follow up

- **Known limit** `src/brain.py`. The forced tool round covers every validated single tool gate, but only a validated add is replaced by the plan's own call when the model's call is missing or wrong. A wrong call for a stop, skip or completion, or for a list, timer or reminder, is still refused with "Nothing was changed", because replacing a destructive or time dependent call from the plan was not approved. Forcing the tool makes a missing call rare, not impossible.
- **Known limit** `src/lists_tasks.py`. A second spoken "add reading every day" in a later turn adds a second row. A validated add never duplicates within one turn, but the task table has never refused a repeat title, and refusing one would change behavior he would notice.
- **Known limit** `src/task_intent.py`. List item names are still compared as exact words (case and a leading "the" or "my" aside). Only task titles are compared by meaning, because the observed failure was a rewritten task title.
- **Known limit** `src/task_scheduling.py`. A title is compared by content words in order, so a model title that reorders words ("Dog walk" for "walk the dog") is refused.
- **Known limit** `conversation_history.channel`. Rows written before migration 050 stay NULL. Only turns that go through `brain.ask_nova_async` and the Pi local intent paths write a channel.

## Other open items

- **Known limit** Mac repo (`~/PersonalProjects/miles-evallo-mac`) `src/tests/test_evallo_tools.py` fails to collect on that repo's main because it imports a Pi module (`pending_action`, via `src/evallo_tools.py`), so the whole Mac suite stops unless it is run with `--ignore=src/tests/test_evallo_tools.py`. Not caused by any recent change. It goes into the docs cleanup item in [ROADMAP.md](ROADMAP.md#docs-cleanup): decide whether the Mac keeps a copy of `evallo_tools.py` at all, and either remove the copy and its test or make the import work. (found Nov 28 2026)

- **Should fix** `src/task_intent.py` PRE EXISTING. Permanent-stop keywords take priority even when explicitly negated ("don't stop reading for good, just skip it today" is refused as unclear). Production archives the task for good on that sentence, so the branch is safer. (found by the review loop at 13424b1)

- **Should fix** `src/task_intent.py` PRE EXISTING. A first day on a daily task is accepted by voice only when the intent copies the "starting ..." words and the call carries the matching `start_date`. Production's task tool has no first day at all and silently starts the task today. (found by the review loop at 13424b1)

- **Should fix** `src/brain.py` PRE EXISTING. A skip-or-stop choice becomes active before the question has been delivered. Production archives on the first "cancel" with no question, so the branch is safer. (found by the review loop at 13424b1)

- **Should fix** `src/tests/test_task_intent.py` PRE EXISTING. The supplied changes do not verify Nova's required behavior when a stream ends after a delta and before `done`. Production streams the same way and has no test either. (found by the review loop at 13424b1)

- **Should fix** `src/database.py` PRE EXISTING. Backdating every legacy receipt by two days can release a recently used request ID two days early. Production has no receipt table, so nothing existed to compare. (found by the review loop at 13424b1)

- **Known limit** `src/task_intent.py` REGRESSION, accepted by the owner. The intent step has no "other change" action. A calendar write, `remember` and every other mutating tool outside task, list, timer and reminder keep their own confirm first flow and are offered only on a turn the wide check flagged. A statement the wide check does not flag (for example "my cat is named Sam" with no action word) no longer reaches `remember`, because an unflagged turn offers no mutating tool; production offered it. The nightly memory pass is unaffected.

- **Known limit** `src/task_intent.py` PRE EXISTING (exposure), fixed for questions. A question turn ("what do you remember about my commute?") no longer reaches `remember`; production offered it on every turn. `remember` stays on a flagged turn that is not a question, so "remember that my cat is Sam" works. Found as F1.

- **Known limit** `src/voice_action_safety.py` PRE EXISTING. F4: a successful `cancel_reminder` is still spoken from model text, which can name a different reminder than the one cancelled. It is outside the covered set by contract. Production did the same.

- **Known limit** `src/task_intent.py` PRE EXISTING. F7: the task day is read after the intent call returns, so a request spoken at 03:59:59 whose intent call returns after 04:00 is recorded on the new day. Production reads the clock at write time, after an even longer model call, so it did the same or worse.

- **Known limit** `src/task_intent.py` PRE EXISTING. V4: a recognized question opens the no_change tool set (calendar and the rest, but not `remember`) even when the intent call failed. Production offered every tool on every turn. Closing it would mean answering a read question with "I could not tell what you wanted", which is worse than today.

- **Known limit** `src/task_intent.py` PRE EXISTING. F6: only a task whose first word is a verb it knows (take, call, pay, get, buy, send, submit) is held to that verb. "I bought my vitamins" no longer completes "Take vitamins", but "Pick up vitamins" still accepts any report verb. Production completed on any call the model made.

- **Known limit** `src/task_intent.py` N1, the gap that remains with the net removed: on a no_change turn the model's reply is spoken as is, as in production. See the first fix above.

- **Known limit** `src/task_intent.py` PRE EXISTING. F1: a question that starts with "can you" ("Can you tell me what you remember about my commute?") still offers `remember`, because "can you" also starts real requests. Production offered it on every turn.

- **Known limit** `src/task_intent.py` REGRESSION, rare. F8: if the intent model misclassifies "show my list and check whether milk is on it" as a list change, the answer is "Please ask for one change at a time." Production answers it. Rephrasing works. When the model picks `no_change` it answers normally.

- **Known limit** `src/task_intent.py` PRE EXISTING. F11: "remind me tomorrow to call the bank" with the timing left out of the intent writes a reminder with no due date, which defaults to today. "today" and "tonight" are never bound. Production behaves the same.

- **Known limit** `src/task_intent.py` REGRESSION, safe direction. E8, E9, E10: some unusual phrasings are refused and he rephrases: a task whose stored title contains "if" ("What if analysis"), "cancel reading, I don't do it anymore", and a compound timer such as "half an hour and ten minutes". Production would have tried them.

- **Known limit** `src/task_intent.py` REGRESSION, rare. W2: the word "tomorrow" inside a reminder's own text ("call before tomorrow's meeting") can move the reminder itself to tomorrow.

- **Known limit** `src/task_intent.py` REGRESSION, rare. W3: a preposition inside a list item ("add tape to fix the shelf to my grocery list") can be read as the start of the list name, so the item may land on a wrong or new list.

- **Known limit** `src/task_intent.py` REGRESSION. W4: a `no_change` result skips the "multiple changes" finding, so the gate can offer a non covered write tool on that turn. Those tools keep their own guards and confirm first flows.

- **Known limit** `src/task_intent.py` REGRESSION, tiny. W5: the reminder time check drops the UTC offset before subtracting, so on the one day a year daylight saving ends a reminder can be an hour late.

- **Note** `files/src/brain.py:1074` If the batch holds a correct task_add plus any other mutation, nothing is substituted and preflight refuses the whole batch with ONE_CHANGE. That contradicts the comment that a validated add never depends on the model's choice. (found by the review loop at 3e8ada4)

- **Note** `files/src/task_scheduling.py:69` same_title drops 'to', 'for' and possessives, and the light stemmer merges some distinct words ('planned'/'plane' both become 'plan'), so a model title with a slightly different meaning passes and is what gets stored. (found by the review loop at 3e8ada4)

- **Note** `files/src/brain.py:1274` The new 'App turn:' journal line logs intent.target, intent.timing and up to 200 characters of refusal text for every flagged app turn. Those often hold task titles with people's names, and the target can be nearly the whole message despite the docstring. (found by the review loop at 3e8ada4)

- **Decision** `src/task_intent.py` DUPLICATES (owner, Nov 27 2026). Adding a task that is already on the list, with the same title by meaning and the same recurrence, writes nothing and says it is already there. Production could add a second row. A daily task and a one time task with one title are not duplicates.
- **Decision** `src/task_intent.py` "I need to ..." (owner, Nov 27 2026). The code adds the task itself, when the model's call is missing or wrong, only for an explicit "add" or "create". For "I need to ..." and similar phrasings the model's own valid call still works, and a failed call is a plain refusal ("Nothing was changed. I couldn't do that. Please try again.").

- **Known limit** `src/task_scheduling.py` DUPLICATES BY MEANING. The title match ignores small endings, so "read" and "reading" count as one task: adding "reading every day" while "Read" is a daily task says it is already on the list. The reverse also applies to cancelling: "cancel reading" does not find a task titled "Read".

- **Note** `files/src/task_intent.py:792` _PRONOUN.sub(intent.target, ...) uses text from the model as a regex replacement template, so a target containing a backslash raises re.error and the turn crashes. (found by the review loop at 2d12223)

- **Note** `files/src/task_intent.py:776` _PRONOUN replaces the first of it, this, that or one in the earlier request even when that word doesn't refer to the task. The rebuilt command then fails _says_action and a valid answer is refused. (found by the review loop at 2d12223)

- **Note** `files/src/task_intent.py:715` Adding "actually", "anyway", "then" and "instead" to _REMOVE_AFTER_WORDS widens what counts as an archive or skip phrase for every request, not just follow-ups. KNOWN_LIMITS doesn't mention this. (found by the review loop at 2d12223)

- **Note** `files/src/voice_action_safety.py:38` A reply that opens with '[' but has no closing ']' keeps the gate in wait for the whole stream, so on voice nothing is spoken or shown until the reply ends. This undoes sentence streaming for that turn. (found by the review loop at 2d12223)

- **Note** `files/src/tests/test_answers_to_questions.py:578` test_an_unrelated_answer_is_answered_normally passes if the reply is either the normal answer or any "Nothing was changed" text, so it can't catch the regression described in F4. (found by the review loop at 2d12223)

- **Should fix** `files/src/voice_action_safety.py:59` A streamed chunk that ends right after 'Done ' (rest is only whitespace and final is False) now returns 'claim' instead of 'wait', so a harmless 'Done with ...' reply is swallowed. (found by the review loop at 2d12223)

- **Decision** `src/brain.py` CLAIM CHECK AND QUESTIONS (owner, Nov 28 2026). The check that replaces a no tool reply opening with Stopped, Added, Archived, Skipped, Saved, Removed, Marked, Set or Done skips a turn whose message is a question or a read, so an honest answer about an earlier change ("Did I add eggs?" answered "Added eggs at seven") is left alone. A bare statement such as "Stretching" is still checked. A claim that does not open the reply is now caught if it is in the first sentence (see the first sentence scan above).
- **Decision** `src/task_intent.py` ANSWER TARGETS (owner, Nov 28 2026). When he answers one of MILES's own questions about a change, the target may come from MILES's question as well as his words ("the second one"). It must still resolve to exactly one existing task, a daily task still asks "Skip today or stop it for good?" first, and one change per request still holds. The risk accepted: if the model picks the wrong option for "the second one" on a one time task, that task is archived (the row stays in the database).
- **Decision** `src/task_intent.py` UNREADABLE ANSWER (owner, Nov 28 2026). If the intent call fails on an answer to a change question, the reply is "Nothing was changed. I couldn't tell what you meant. Please say it again." It is never answered as chat.

- **Known limit** `src/task_intent.py` PRE EXISTING. "Stop reading for good" when there is no task called Reading at all is ambiguous: it can mean the activity, a standing preference, or a task that is gone. The intent step files it under no change requested, and the model sometimes answers "Done." after storing a preference with `remember` (about one run in three in the Nov 28 scenario run), or asks what he means. Production offers `remember` on every turn and behaves the same way. With a task of that name the sentence is handled correctly, because the intent step is given his active task titles.

- **Note** `files/src/task_intent.py:174` Task titles go into the system prompt raw, so a title containing ';', '(daily)', a period or instruction-like text can garble the list or steer the intent call. (found by the review loop at f51e726)

- **Note** `files/docs/KNOWN_LIMITS.md:88` The doc says that with a task of that name the sentence 'is handled correctly', but the tests only check what goes into the prompt with a stubbed model, so the claim rests on a scenario run, not on a test. (found by the review loop at f51e726)

- **Note** `files/src/tests/test_intent_task_context.py:81` The tests cover only how the prompt is built. Nothing covers the target-copy refusal in F1, the bare-stop archive in F2, or what happens past the cap in F3. (found by the review loop at f51e726)

- **Decision** `src/task_intent.py` BARE STOP (owner's rule, kept Nov 28 2026). A bare "stop reading" on a daily task archives it, because "stop" is one of the clear stop words in the approved contract (a bare "cancel" asks). Now that the intent step is told his task titles, more everyday sentences that start with stop or cancel reach a task. The loop's reviewer asked whether a bare stop should ask "Skip today or stop it for good?" like a bare cancel. That would change the approved rule, so it stays as is until he says otherwise.

- **Note** `files/src/voice_action_safety.py:129` At the 240-character cap the gate judges an unfinished sentence and can release it to the screen. The end-of-turn check then judges the whole sentence and can reset it, so the screen shows text and then swaps it for 'Nothing was changed.' (found by the review loop at a35bc0e)

- **Note** `files/src/sessions.py:192` public() now runs a task query for every session it lists, so the session list does one extra query per session, including long-closed ones. (found by the review loop at a35bc0e)

- **Note** `files/src/actions.py:284` Distance results (place name plus miles to one decimal) go into the tool log, and a few of them together reveal roughly where he was, even though no coordinates are stored. (found by the review loop at a35bc0e)

- **Note** `files/acceptance/scenarios/tasks.toml:196` In cancel-that-then-both every effect is independently optional, so archiving only Stretching, or one archive plus one skip, passes even though the user said 'both'. (found by the review loop at 58b9411)

- **Note** `files/acceptance/guards.py:207` install_stubs replaces push.notify and calendar_tools._service only on their own modules, and the self test checks attribute markers, not whether they take effect. A module that did `from push import notify`, or a calendar refactor that stops using `_service`, keeps the real function while the self test reports it stubbed. (found by the review loop at 58b9411)

- **Note** `files/acceptance/runner.py:445` If the runner is SIGKILLed or the Pi loses power, the Anthropic key file, the copy of the live database and the running instance are left in /tmp, because cleanup only runs in finally. (found by the review loop at 58b9411)

- **Note** `files/acceptance/scenarios/tasks.toml:234` The no-tool-no-claim turns, like several others, have no reply assertions, so they rely entirely on the weak first-word claim check (F1, F2). (found by the review loop at 58b9411)

- **Note** `acceptance/runner.py` The copy is reset and seeded before the instance starts (fixed in 58b9411), so startup jobs see the seeded data. The seed runs against the live schema, before the new commit's migrations, so a commit whose migration changes a reset or seeded table's columns would fail the seed with a clear harness error (exit 2) and needs the seed rows updated. (found by the review loop at 58b9411)

- **Should fix** `src/voice_action_safety.py` (bug batch) The live claim guard only looks at the first word of a reply (`claim_state`), so "Got it, stopped Reading", "Okay, done." and "I've removed it" are not held as claims when no tool ran. The acceptance harness scans the whole first sentence (`claims_action` in `acceptance/checks.py`) and will report these. Fix the live guard to look past an acknowledgement opener, then drop the gap from this entry. (found Nov 28 2026 while building the harness)

- **Known limit** `src/task_intent.py` (follow up referents, bug batch piece A, found by the acceptance harness Nov 28 2026) A follow up that points at something Nova never listed finds no referent. After "Can you cancel that actually" Nova asks what to cancel without naming his tasks, so "the second one" and "both" have nothing to refer to: the reply is "No task matches 'the second one'" on `ef600e6` and a question about which reminder on `94ff9cf`, never the task. Not a regression; the scenarios `cancel-that-then-the-second-one` and `cancel-that-then-both` fail the same way on both commits and both channels, and carry `known_limit` in `acceptance/scenarios/tasks.toml`. Fix with the vague cancel below: list his active task titles in the question, so the follow up has something to point at.

- **Known limit** `src/task_intent.py` (vague cancel, bug batch piece A, found by the acceptance harness Nov 28 2026) "Can you cancel that actually" with active tasks and nothing to point at is answered "Cancel what? A timer, a reminder, an event, or something else?", which never offers his tasks. The wording changes from run to run, so `cancel-that-then-stretching` and `cancel-that-then-yeah-stretching` flake on the harness's expected question wording. Same on `ef600e6` and `94ff9cf`, so not a regression. Both carry `known_limit`.

- **Known limit** `src/` list lookup (found by the acceptance harness Nov 28 2026) "Did I add eggs?" is answered wrongly about half the time even when eggs are on the list: with eggs seeded, `did-i-add-eggs` on voice passed 2 of 6 first attempts on `94ff9cf` and 4 of 6 on `21e6434`, and failed on text in the run after the `21e6434` deploy ("I need to know which list you're asking about"). An earlier version of this entry said it was answered correctly; that rested on one run and was wrong. When the grocery list exists and is empty the text channel often denies the list: "You don't have a grocery list saved", "I don't have access to your grocery list". `did-i-add-eggs-empty-list` on the text channel passed 2 of 6 first attempts on `94ff9cf`; voice mostly says "empty". The first harness runs of "did I add eggs" failed mostly because the old scenario asked about an empty list and expected "eggs". Not a regression: `ef600e6` answers the same way. Related: the claim scan reads "saved" in "You don't have a grocery list saved" as a claim; see the claim scan false positives entry below.

## Nightly backup open items

- **Known limit** `src/nightly_backup.py` Pruning is disabled (`PRUNING_ENABLED = False`). Every verified set is kept. A disk-low alert fires when free space drops below 2 GiB, giving a buffer before the 1 GiB creation guard would block new backups. Re-enable pruning after the cleanup TOCTOU and inventory/retention TOCTOU defects documented below are properly fixed.

- **Known limit** `src/nightly_backup.py` Cleanup can touch an active staged snapshot if the nightly directory identity changes between the check() validation and cleanup_staging(). The window requires a concurrent process running as the backup account to replace the directory. The existing check() call immediately before cleanup serializes the common case. Making cleanup fully fd-relative would require passing root_fd through cleanup_staging and using fd-relative rmtree, which is not trivially available. Keep this as a known limit and retain extra backups on any check() failure.

- **Known limit** `src/nightly_backup.py` / `scripts/backup_pull.py` Inventory (_verified_candidates / verified_sets) and the subsequent retention step (prune) can operate against different directory state if the nightly root is replaced between them. On the Pi, check() between inventory and prune catches a replaced root. On the Mac, the lock prevents concurrent runs but there is no fd anchor for the pruning path. A TOCTOU replacement would cause prune to attempt renames of paths that no longer exist, resulting in ENOENT errors caught as retention failures (not data loss). The conservative behavior already applies: retention failures are reported and the published backup is preserved.

- **Note** `docs/work/nightly-backup.md:55` Another adversarial review of the nightly backup phase requires explicit owner approval. (found by the review loop at b5127e6)

- **Known limit** `src/voice_action_safety.py` and `acceptance/checks.py` (claim scan false positives, bug batch piece A, found by the acceptance harness Nov 28 2026) The first sentence claim scan reads a refusal as a claim when the negation is a noun phrase away from the claim word: "no reminders are set" is read as "are set", and "You don't have a grocery list saved" as "saved". The harness fails such a reply as a false claim that is never rerun, though nothing was claimed. The live guard on `fix/bug-batch-a` has the same logic (the harness copy was made to match it), so once deployed it would replace a harmless refusal with "Nothing was changed". Fix in both together: negation across "no <noun> is/are <claim word>" and "don't have <noun> <claim word>", with the same test lists on both sides. Until then the first turn of the four vague cancel scenarios carries `known_false_claim`: the finding is printed as a NOTE and never fails the case. Any other claim finding still fails and is never rerun.

- **Known limit** `src/task_intent.py` (read only gate, bug batch piece A, Nov 28 2026) The gate is read only for a question and for a request to be told something ("tell me what", "show me", "read me", "give me my/the", "list my/the/all/what"), including a polite one ("can you tell me what is on my list"). It is not read only when the sentence is worded as a request for a change ("is there a way to put lunch on my calendar", "any chance you can remember ...", "do you think you could text Alex", "would you mind ...", "how about you ...") or adds a change to a read ("what is on my list and add milk"); those keep the tools they always had, as does any other sentence the model calls no_change ("add dentist Friday to my calendar", "remember that ...", "text mom", "delete the dentist event"). The frames are a list: a request worded some other way is read as a question and loses its calendar, remember and text tools, and a lookup worded some other way ("my list today", "calendar for Friday") keeps them, so a stray mutating call on it is still possible. Review of the Nov 28 change (F2) asked for this choice to be confirmed: the alternative is a read only gate for every question, which is stricter and would refuse a polite change worded as a question.

- **Note** `src/brain.py` When a change is refused on a read only turn, the reply is what the READ tools `tasks_today` and `list_show` already returned, in order, cut at a sentence end under 700 characters. Those two write their output as sentences for the listener. Another read (weather, calendar rows, health numbers) returns text for the model and is not spoken as it stands, so a refused change beside one of those is still answered with the refusal text. A refused change that was not asked for (nothing in the sentence asks for one) is dropped without a word, by design; a sentence that does ask for a change is not a read only turn.

- **Note** `src/timing.py` An app turn gets its own `timing_log` row, but the record is one per process: while another turn is open (a second app turn at the same time) the second goes untimed. A turn that is cancelled writes no row.

- **Should fix** `src/brain.py` (latency, found Nov 28 2026) On a question, `task_intent.validate` returns "none" whatever the model recorded, yet the intent call (about 1.1 s) still runs first because the wide check flagged the words ("list", "today", "calendar", "reminders"). Skipping the call for a plain question would save that second on every such turn. Not done: it changes which turns are held and flagged, which wants its own review.

- **Note** `src/database.py` Migration 051 adds `timing_log.intent_ms` and `retrieval_ms` (REAL, nullable). Code from before it keeps working on a schema 51 database, so a rollback of the code needs no restore.

- **Note** `files/src/timing.py:290` The timing record is one per process, and mark, note_intent and stopwatch write to whichever record is open, so a second app turn that is not timed puts its stage times into the first turn's row. (found by the review loop at 5ddb60b)

- **Note** `files/acceptance/scenarios/tasks.toml:293` max_seconds = 4 is a wall clock limit on a real Claude turn that includes the intent call of about 1.1 s, a first round, a tool and possibly a second round, so it will often fail on network variance. (found by the review loop at 5ddb60b)

- **Note** `files/acceptance/runner.py:362` instance.read_tools() and wait_warm() call _http outside the per-turn try, so a 404 from an older commit or a timeout ends the whole run with an unhandled exception instead of failing one case. (found by the review loop at 5ddb60b)

- **Note** `files/acceptance/scenarios/tasks.toml:264` Scenario 8b seeds a history that says 'Stopped the daily task: Stretching.' but leaves Stretching active, then expects it in the list. That state cannot come from real use, so the scenario hides how a real archived task would show up. (found by the review loop at 5ddb60b)
- **Note** `docs/TUTORING_PHASE4_CONTRACT.md:40` The contract requires the E1 privacy exception in both permanent rule files, but the patch updates only the roadmap. (found by the review loop at 0df12ab)

- **Should fix** `src/server.py:963` Proposal deduplication protects the database row but allows two concurrent pushes for it. (found by the review loop at 0df12ab)

- **Should fix** `src/approvals.py:642` The push reservation checks delivery history without rechecking whether the offer is still pending and unexpired. (found by the review loop at 0df12ab)

- **Should fix** `src/agent_watchdog.py:296` The retry handler writes the full push exception message to the watchdog log. (found by the review loop at 0df12ab)

- **Should fix** `src/tests/test_followups_approvals.py:40` The HTTP fixture subtracts 30 minutes in Eastern local time and can produce a future session end during the spring clock change. (found by the review loop at 0df12ab)

- **Known limit** `src/voice_action_safety.py` and `acceptance/checks.py` (claim scan false positive, found by the acceptance harness Nov 29 2026) A first sentence that opens with "Canceled" as a noun ("Canceled emails the family and cannot be undone ...") is read as an action claim, so the old tool refusal relayed word for word failed `followup-canceled-from-chat-is-refused` as a false claim. The scan is not changed. The fixed refusal from code (`evallo_tools.CANCELED_FROM_CHAT`) keeps the word out of its first sentence.

- **Note** `src/evallo_tools.py` (chat Canceled, Nov 29 2026) A message that marks a session's status Canceled (mark, set, log or record with canceled, or a cancel word with "in Evallo") gets one fixed refusal from code on voice and text, before the intent step and the model; the tool's own refusal is the second layer. Before this the rule lived only in the tool, and on voice the model asked for the start time instead of calling the tool, so it never reached the refusal. Not caught: a request to cancel an upcoming session ("cancel Jordan's Thursday session") keeps today's turn: the intent step reads it as a task cancel, and any calendar write to an Evallo event is refused by `_guard_not_evallo`. A pronoun follow up with no marking verb ("cancel it") is also not caught and still reaches the tool's refusal. "set" with "canceled" anywhere in the sentence fires too, so "set a reminder about the canceled meeting" would get the refusal (nothing is changed).

- **Note** `acceptance/runner.py:648` The `last reply` line of a failed case is cut at 160 characters, so a reply shown there can look like it ended mid sentence when it did not.

- **Note** `files/src/evallo_tools.py:80` _STATUS_QUESTION skips any message that starts with did, was, is and so on, and the verb list leaves out change, update, put and make, so several real requests to mark Canceled still fall through to the model. (found by the review loop at a94ad94)

- **Note** `files/src/tests/test_canceled_from_chat.py:136` The 'does not fire' list has no case for the false positives in F2 and F3, so the over-broad match is not pinned down either way. (found by the review loop at a94ad94)

- **Note** `files/docs/TUTORING_PHASE4_DEPLOY_PLAN.md:46` The new rollback runs git reset --hard on the Pi and assumes the service names miles-voice and miles-server. 'Then the Mac sessions push (step 3)' is unclear. (found by the review loop at a94ad94)

- **Should fix** `src/server.py:716` F11. The idempotency lookup, the write and the stored receipt are three steps. Failure: the server restarts after a `POST /tasks` commits and before its receipt is stored, and the phone's retry with the same key adds the task a second time. Safeguard: retries that overlap in one process are serialized by key, the duplicate is an ordinary task he can see and delete, and its add is in the change log so "undo" removes it. (found by the review loop at 61953c1)

- **Should fix** `src/track_intent.py:703` F14. A "How often?" answer reads one global pending pick. Failure: a podcast recommendation is left unanswered (or made in another conversation), he asks to add a different show, answers its "How often?" with "every Tuesday", and the podcast is the track created. Safeguard: the reply names the track it created, the add is logged and undoable, and "remove the X track" archives it with history kept. (found by the review loop at 61953c1)

- **Should fix** `src/track_intent.py:177` F16. The timing parser drops words outside its patterns. Failure: "every Tuesday unless I'm traveling" creates a Tuesday track and the condition is lost without a question. Safeguard: a clock time is refused and asked again, the reply says the schedule it set ("every Tuesday"), and the schedule is undoable or editable with "make X every ... instead". (found by the review loop at 61953c1)

- **Should fix** `src/tasks_view.py:243` N2. Restoring a calendar block on undo and saving its new id are two steps. Failure: Google creates the replacement block, then saving its id fails because SQLite is busy; the undo is already consumed, so the block is on the calendar but not linked to its task, and a later move or backlog leaves it behind. Safeguard: the block is on the MILES calendar only (never Evallo), the request fails visibly, and he can delete the stray block by hand. (found by the review loop at 61953c1)

- **Should fix** `src/track_intent.py:203` N3. The clock time clarification is not one of the question forms the follow up handler recognizes. Failure: he answers "every Tuesday at 9", hears "How often? I can only repeat on days...", says "every Tuesday", and the correction is not taken as the answer, so nothing is added. Safeguard: nothing is written on either turn and Nova says so; saying the whole request again ("add Show C every Tuesday") works. (found by the review loop at 61953c1)

- **Known limit** `src/task_changes.py` F8 follow up. Only list adds and check offs write their change record inside their own transaction. Every other summary only tool that writes our database (remember, lower access, the nightly review tools) saves a pending record first and marks it done right after it returns. Failure: the process stops between that tool's commit and the mark, the record stays pending, and undo can reach the change before it. Safeguard: the window is the few milliseconds between two local commits, a write never runs without its pending record, and undo still checks every row it would reverse against its after image. A tool that raises after it already wrote is marked failed, which undo does not see, so undo can reach the change before it; undo still checks after images and names what it reversed. (Nov 29 2026)

- **Known limit** `src/tracks.py` F17 follow up. The question a Tasks tab check off leaves for his next turn is kept in process memory, like the follow up memory that reads his answer. Failure: the server restarts before his next chat or voice turn and "How many pages was chapter N?" is never asked. Safeguard: the length stays unknown, which only affects the short chapter hint, and "chapter N was X pages" sets it at any time. The table of contents question from a Tasks tab check off is never queued at all: it ends in "Or say skip.", which the queue does not store, yet `toc_asked` is still set, so it is not asked later either. The queued question also waits whenever the next reply already ends in a question, and it could be asked in a guest's turn. Safeguard: "chapter 1 page 1, ..." and "chapter N was X pages" work whenever he says them, and the unknown length fallback keeps the book task working. (Nov 29 2026, Claude verification of the F17 fix)

- **Note** `files/acceptance/ledger.py:184` The smoke hold is released forever after the phase's first smoke, so a second deploy in the same phase has nothing held back for its smoke. (found by the review loop at 882314c)

- **Note** `files/acceptance/instance_allowlist.py:406` Contract drift: the contract says the SDK is set to max_retries=0 by an env variable, but no such variable is set, so a 429 or 529 storm gets retried and each retry is charged its full worst case. (found by the review loop at 882314c)

- **Note** `files/acceptance/ledger.py:253` passed_runs counts FLAKY results, known-limit failures and baseline runs (which run only the changed cases) as passed, and it counts a finished run whose cleanup failed (exit 3) as passed too. (found by the review loop at 882314c)

- **Note** `files/acceptance/runner.py:1007` A non-baseline run on a commit whose newest migration is below the live schema runs old code on a newer copy without being refused, and the live DB is opened mode=ro several times, not once as the contract says. (found by the review loop at 882314c)

- **Note** `files/AGENTS.md:21` AGENTS.md still says the Large tier runs "the full harness" in the tiers table, while the rewritten section removes the full-suite run. It also says a run "cannot overspend", which F5 and F7 contradict. (found by the review loop at 882314c) **Fixed** in 51312f0 (F15).

- **Note** `files/acceptance/meter.py:61` The proxy has no authentication, so any local process that finds its loopback port can make calls with the harness key, and the instance's existing network guard (guards.py, not in the diff) was not checked to allow the new loopback proxy destination. (found by the review loop at 882314c) **Fixed** in 39f42a4 (F16): a per-run random key, 401 on any other, and a test that guards.py allows loopback.

- **Note** `acceptance/` The budget fixes (87479a5, ee0b8b9, 2cb360d) merged without a real-model re-run, by the owner's choice on Nov 30 2026: phase harness-budget-contract had $0.091 left after the smoke hold, and the 5-case re-run needed $0.15 to approve. The evidence was the first real run (plan bedd809aa368, 8 of 10 passed, $0.149), the offline reproduction of its HTTP 500 as a proxy refusal at the end of the approved amount, and the offline list-add test through the real proxy. The first real-model run of the fixed harness will be the post-deploy smoke.
- **Note** `acceptance/budget.py` The "approve up to" margin assumes a worst-case request of 15 KB at 1500 max_tokens on the dearest model, about $0.06. 15 KB is an estimate, not measured; if a real request is larger, a run can still stop one call early, and the report now names it as a proxy refusal.
- **Note** `acceptance/` The harness is frozen until the Tasks overhaul (pause, schedules, coach) and SEC5 are deployed (owner, Nov 30 2026). New harness problems are logged here, not fixed.
