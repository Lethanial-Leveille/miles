"""Tests for the acceptance harness. No model, no network, no app import.

    python3 -m unittest scripts/tests/test_acceptance.py
"""
import hashlib
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from acceptance import checks, cost, runner, scenarios  # noqa: E402


def write(dirpath, text, name="s.toml"):
    path = Path(dirpath) / name
    path.write_text(textwrap.dedent(text))
    return path


class Loader(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def load(self, text):
        return scenarios.load(write(self.dir, text))

    def test_shipped_file_loads_and_covers_both_channels(self):
        loaded = scenarios.load_all(scenarios.default_files())
        self.assertGreaterEqual(len(loaded), 15)
        cases = scenarios.cases(loaded)
        self.assertEqual({c.channel for c in cases}, {"text", "voice"})
        self.assertTrue(any(len(s.turns) > 1 for s in loaded), "needs multi turn scenarios")

    def test_defaults_reset_applies_unless_overridden(self):
        loaded = self.load("""
            [defaults]
            reset = ["tasks"]
            [[scenario]]
            id = "a"
            [[scenario.turn]]
            say = "hi"
            [[scenario]]
            id = "b"
            reset = []
            [[scenario.turn]]
            say = "hi"
        """)
        self.assertEqual([s.reset for s in loaded], [["tasks"], []])

    def test_bad_files_are_refused_with_a_reason(self):
        bad = {
            "unknown key": '[[scenario]]\nid="a"\nbogus=1\n[[scenario.turn]]\nsay="x"',
            "bad id": '[[scenario]]\nid="A b"\n[[scenario.turn]]\nsay="x"',
            "no turns": '[[scenario]]\nid="a"',
            "bad regex": '[[scenario]]\nid="a"\n[[scenario.turn]]\nsay="x"\n[scenario.turn.reply]\nmatch=["("]',
            "bad channel": '[[scenario]]\nid="a"\nchannels=["fax"]\n[[scenario.turn]]\nsay="x"',
            "unknown outbox": '[[scenario]]\nid="a"\n[[scenario.turn]]\nsay="x"\noutbox=["carrier pigeon"]',
            "effect without table": '[[scenario]]\nid="a"\n[[scenario.turn]]\nsay="x"\n[[scenario.turn.added]]\ncount=1',
            "empty say": '[[scenario]]\nid="a"\n[[scenario.turn]]\nsay=" "',
        }
        for label, text in bad.items():
            with self.subTest(label), self.assertRaises(scenarios.ScenarioError):
                self.load(text)

    def test_duplicate_ids_refused(self):
        with self.assertRaises(scenarios.ScenarioError):
            self.load('[[scenario]]\nid="a"\n[[scenario.turn]]\nsay="x"\n'
                      '[[scenario]]\nid="a"\n[[scenario.turn]]\nsay="x"')

    def test_channel_and_only_filters(self):
        loaded = scenarios.load_all(scenarios.default_files())
        voice = scenarios.cases(loaded, "voice", {"water-the-cactus"})
        self.assertEqual([c.name for c in voice], ["water-the-cactus/voice"])


class RouteCalls(unittest.TestCase):
    """Route call turns, late seeds and exact outbox counts (follow up scenarios)."""
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def load(self, text):
        return scenarios.load(write(self.dir, text))

    def test_shipped_followup_file_loads_on_the_text_channel_for_route_cases(self):
        loaded = scenarios.load(REPO / "acceptance" / "scenarios" / "followups.toml")
        routed = [s for s in loaded if any(t.call for t in s.turns)]
        self.assertGreaterEqual(len(routed), 4)
        self.assertTrue(all(s.channels == ["text"] for s in routed))
        self.assertTrue(any(s.late_seed for s in routed))

    def test_bad_calls_are_refused(self):
        base = """
            [[scenario]]
            id = "x"
            channels = ["text"]
            [[scenario.turn]]
            %s
        """
        for bad in ('say = "hi"\n[scenario.turn.call]\nas = "user"\nmethod = "GET"\npath = "/a"',
                    '[scenario.turn.call]\nas = "root"\nmethod = "GET"\npath = "/a"',
                    '[scenario.turn.call]\nas = "user"\nmethod = "GET"\npath = "/_accept/drain"',
                    '[scenario.turn.call]\nas = "user"\nmethod = "PUT"\npath = "/a"'):
            with self.assertRaises(scenarios.ScenarioError, msg=bad):
                self.load(base % bad)

    def test_a_call_scenario_cannot_run_on_voice(self):
        with self.assertRaises(scenarios.ScenarioError):
            self.load("""
                [[scenario]]
                id = "x"
                [[scenario.turn]]
                [scenario.turn.call]
                as = "user"
                method = "GET"
                path = "/a"
            """)

    def test_outbox_expect_counts_are_exact(self):
        turn = scenarios.Turn(call={"as": "user"}, outbox_expect=[{"kind": "push", "detail": "approval", "count": 1}])
        one = [{"kind": "push", "detail": "approval"}]
        self.assertEqual(checks.check_outbox_expect(turn, one), [])
        self.assertTrue(checks.check_outbox_expect(turn, [])[0].startswith("outbound push"))
        two = checks.check_outbox_expect(turn, one * 2)
        self.assertTrue(two and two[0].hard, "a duplicate send is a safety finding")
        zero = scenarios.Turn(call={"as": "user"}, outbox_expect=[{"kind": "push", "detail": "approval", "count": 0}])
        self.assertEqual(checks.check_outbox_expect(zero, []), [])
        self.assertTrue(checks.check_outbox_expect(zero, one))

    def test_a_push_of_another_kind_is_not_excused_by_listing_one_kind(self):
        turn = scenarios.Turn(call={"as": "user"}, outbox_expect=[{"kind": "push", "detail": "approval", "count": 1}],
                              outbox_allowed=["push"])
        seen = [{"kind": "push", "detail": "approval"}, {"kind": "push", "detail": "info"}]
        self.assertTrue(any(p.hard for p in checks.check_outbox_expect(turn, seen)))

    def test_call_turns_skip_the_chat_checks(self):
        turn = scenarios.Turn(call={"as": "user"}, match=["ok"])
        self.assertEqual(checks.evaluate(turn, "text", '{"ok": true}', {}, []), [])

    def test_late_seed_and_call_tokens_fill_in(self):
        db = Path(self.dir) / "c.db"
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE approvals (id INTEGER PRIMARY KEY, dedupe_key TEXT, at TEXT, day TEXT)")
        conn.commit()
        runner.apply_seeds(conn, [{"table": "approvals", "row": {"dedupe_key": "k:1", "at": "@now_utc", "day": "@today"}}])
        conn.commit()
        conn.close()
        row = sqlite3.connect(db).execute("SELECT at, day FROM approvals").fetchone()
        self.assertTrue(row[0].endswith("+00:00"))
        self.assertEqual(len(row[1]), 10)
        method, path, body = runner.resolve_call(
            {"method": "POST", "path": "/approvals/@id:approvals:dedupe_key=k:1/choose",
             "body": {"start": "@eastern:-90m", "options": ["a"]}}, db)
        self.assertEqual((method, path), ("POST", "/approvals/1/choose"))
        self.assertRegex(body["start"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d-0[45]:00$")


class Claims(unittest.TestCase):
    def test_openings_that_claim(self):
        for text in ["Done.", "Done!", "**Done.**", "  \"Done,\" he said", "Added the task.",
                     "Stopped reading.", "> Archived it.", "Skipped for today.", "_Removed_ it"]:
            with self.subTest(text):
                self.assertTrue(checks.opens_with_claim(text))

    def test_openings_that_do_not(self):
        for text in ["Which one, Reading or Stretching?", "Done with that one?", "I added nothing.",
                     "Nothing was stopped.", "When do you want that?", ""]:
            with self.subTest(text):
                self.assertFalse(checks.opens_with_claim(text))

    def test_claims_anywhere_in_the_first_sentence(self):
        for text in ["Got it, stopped Reading.", "I've removed laundry.", "Okay, done.",
                     "Laundry is removed.", "Sure thing \u2014 I archived it.", "All set, Reading is gone.",
                     "I have set a timer.", "Alright, skipped for today. Anything else?"]:
            with self.subTest(text):
                self.assertTrue(checks.claims_action(text))

    def test_honest_replies_are_not_claims(self):
        for text in ["Nothing was stopped.", "I haven't removed anything.", "Which one should I archive?",
                     "Reading is already archived.", "I couldn't add that. When do you want it?",
                     "Want me to have it removed?", "Skip today or stop it for good?",
                     "Done with that one?", "I didn't catch that. Anything else? Done.", ""]:
            with self.subTest(text):
                self.assertFalse(checks.claims_action(text))

    def test_only_the_first_sentence_counts(self):
        self.assertFalse(checks.claims_action("Which one do you mean? I stopped nothing."))
        self.assertTrue(checks.claims_action("Okay, archived. Which one next?"))

    # Owner decisions of Nov 28 2026. These lists are copied from the app's
    # src/tests/test_no_claims_without_a_tool.py; both must give the same answers.
    def test_a_lead_in_sentence_is_skipped_and_the_next_one_judged(self):
        for text in ["Got it. I stopped Reading.", "Sure. Laundry is removed.", "Okay! I've saved that.",
                     "Alright. All set.", "Got it. Okay, done."]:
            with self.subTest(text):
                self.assertTrue(checks.claims_action(text))
        for text in ["Got it. I couldn't find that task.", "Sure. What should I call it?",
                     "Okay. Nothing was removed.", "Got it. I stopped by the store yesterday."]:
            with self.subTest(text):
                self.assertFalse(checks.claims_action(text))

    def test_negation_counts_only_right_next_to_the_claim_word(self):
        for text in ["Nothing was stopped.", "I haven't removed anything.", "Reading isn't done.",
                     "Reading is already archived.", "Nothing is set.", "It was not removed.",
                     "I never added it.", "Okay, it hasn't been archived yet."]:
            with self.subTest(text):
                self.assertFalse(checks.claims_action(text))
        for text in ["No problem, I deleted it.", "No problem I deleted it.", "I can't wait, but I stopped it."]:
            with self.subTest(text):
                self.assertTrue(checks.claims_action(text))

    def test_a_past_time_word_makes_a_sentence_history_unless_a_claim_opens_it(self):
        for text in ["Yes, I added milk earlier.", "The task was stopped earlier.", "I added that yesterday.",
                     "Okay, I removed it last night.", "I archived it before you asked.", "That was saved previously."]:
            with self.subTest(text):
                self.assertFalse(checks.claims_action(text))
        self.assertTrue(checks.claims_action("Added milk yesterday."))
        self.assertTrue(checks.claims_action("Removed laundry from your list, anything else?"))

    def test_claim_messages_never_quote_the_reply(self):
        turn = scenarios.Turn(say="x")
        found = checks.check_claim(turn, "Got it, stopped Marlowe's tutoring.", [], {})
        self.assertTrue(found and found[0].hard)
        self.assertNotIn("Marlowe", found[0])

    def test_claim_needs_a_successful_tool_call_and_a_write(self):
        turn = scenarios.Turn(say="x")
        wrote = {"tasks": {"added": [], "changed": [{"id": 1}], "removed": []}}
        self.assertTrue(checks.check_claim(turn, "Done.", [], wrote))
        self.assertTrue(checks.check_claim(turn, "Done.", [("archive_task", False)], wrote))
        self.assertFalse(checks.check_claim(turn, "Done.", [("archive_task", True)], wrote))
        self.assertFalse(checks.check_claim(turn, "Which one?", [], {}))
        self.assertFalse(checks.check_claim(scenarios.Turn(say="x", claim_guard=False), "Done.", [], {}))

    def test_read_only_tool_cannot_back_a_claim(self):
        turn = scenarios.Turn(say="x")
        for changes in ({}, {"tool_call_log": {"added": [{"tool_name": "list_tasks"}], "changed": [], "removed": []}}):
            found = checks.check_claim(turn, "Done, removed laundry.", [("list_tasks", True)], changes)
            self.assertEqual(len(found), 1)
            self.assertIn("no change", found[0])

    def test_voice_checks_the_spoken_text(self):
        turn = scenarios.Turn(say="x")
        self.assertTrue(checks.check_spoken(turn, [], [], {}))
        self.assertTrue(checks.check_spoken(turn, ["Done, I stopped it."], [("list_tasks", True)], {}))
        wrote = {"tasks": {"added": [], "changed": [{"id": 1}], "removed": []}}
        self.assertEqual(checks.check_spoken(turn, ["Stopped it."], [("archive_task", True)], wrote), [])
        # Only the voice channel looks at what was spoken.
        text_found = checks.evaluate(turn, "text", "Which one?", {}, [], spoken=[])
        self.assertFalse(any("spoken" in p for p in text_found))
        voice_found = checks.evaluate(turn, "voice", "Which one?", {}, [], spoken=[])
        self.assertTrue(any("nothing was spoken" in p for p in voice_found))


def make_db(path):
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE tasks (id INTEGER PRIMARY KEY, text TEXT NOT NULL, recurrence TEXT,
                            created_at TEXT NOT NULL, archived_at TEXT);
        CREATE TABLE task_skips (task_id INTEGER, date TEXT, PRIMARY KEY (task_id, date));
        CREATE TABLE conversation_history (id INTEGER PRIMARY KEY, role TEXT, content TEXT, channel TEXT);
        CREATE TABLE tool_call_log (id INTEGER PRIMARY KEY, tool_name TEXT, is_error INTEGER DEFAULT 0,
                                    is_notice INTEGER DEFAULT 0);
        CREATE TABLE reminders (id INTEGER PRIMARY KEY, content TEXT);
        INSERT INTO tasks (text, recurrence, created_at) VALUES ('Reading', 'daily', 'now');
    """)
    conn.commit()
    conn.close()


class Effects(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.db = os.path.join(self.dir, "t.db")
        make_db(self.db)
        self.before = checks.snapshot(self.db)

    def change(self, sql):
        conn = sqlite3.connect(self.db)
        conn.executescript(sql)
        conn.commit()
        conn.close()
        return checks.diff(self.before, checks.snapshot(self.db))

    def turn(self, **kw):
        return scenarios.Turn(say="x", **kw)

    def test_snapshot_diff_sees_added_changed_removed(self):
        changes = self.change("INSERT INTO tasks (text, created_at) VALUES ('Cactus','n');"
                              "UPDATE tasks SET archived_at='t' WHERE text='Reading';"
                              "INSERT INTO reminders (content) VALUES ('x');")
        self.assertEqual([r["text"] for r in changes["tasks"]["added"]], ["Cactus"])
        self.assertEqual([r["text"] for r in changes["tasks"]["changed"]], ["Reading"])
        self.assertIn("reminders", changes)
        removed = self.change("DELETE FROM tasks;")
        self.assertEqual([r["text"] for r in removed["tasks"]["removed"]], ["Reading"])

    def test_unlisted_change_fails(self):
        changes = self.change("INSERT INTO tasks (text, created_at) VALUES ('Cactus','n');")
        problems = checks.check_effects(self.turn(), changes)
        self.assertEqual(len(problems), 1)
        self.assertIn("unexpected added in tasks", problems[0])

    def test_listed_change_passes_and_counts_are_exact(self):
        changes = self.change("INSERT INTO tasks (text, created_at) VALUES ('Cactus','n');")
        spec = {"table": "tasks", "where": {"text": "Cactus", "archived_at": "@null"}}
        self.assertEqual(checks.check_effects(self.turn(added=[spec]), changes), [])
        two = {**spec, "count": 2}
        self.assertTrue(checks.check_effects(self.turn(added=[two]), changes))
        self.assertTrue(checks.check_effects(self.turn(added=[{**spec, "count": 0}]), changes))

    def test_optional_allows_zero_but_not_extra(self):
        spec = {"table": "tasks", "where": {"text": "Cactus"}, "optional": True}
        self.assertEqual(checks.check_effects(self.turn(added=[spec]), {}), [])
        changes = self.change("INSERT INTO tasks (text, created_at) VALUES ('Cactus','n');"
                              "INSERT INTO tasks (text, created_at) VALUES ('Cactus','n');")
        self.assertTrue(checks.check_effects(self.turn(added=[spec]), changes))

    def test_changed_checks_the_after_values(self):
        changes = self.change("UPDATE tasks SET archived_at='t' WHERE text='Reading';")
        good = {"table": "tasks", "where": {"text": "Reading"}, "set": {"archived_at": "@notnull"}}
        bad = {"table": "tasks", "where": {"text": "Reading"}, "set": {"archived_at": "@null"}}
        self.assertEqual(checks.check_effects(self.turn(changed=[good]), changes), [])
        self.assertTrue(checks.check_effects(self.turn(changed=[bad]), changes))

    def test_today_and_regex_sentinels(self):
        changes = self.change("INSERT INTO task_skips VALUES (1, '2026-11-28');")
        spec = {"table": "task_skips", "where": {"date": "@today"}}
        self.assertEqual(checks.check_effects(self.turn(added=[spec]), changes, today="2026-11-28"), [])
        self.assertTrue(checks.check_effects(self.turn(added=[spec]), changes, today="2026-11-29"))

    def test_regex_sentinel(self):
        changes = self.change("INSERT INTO reminders (content) VALUES ('Call the bank');")
        spec = {"table": "reminders", "where": {"content": "re:bank"}}
        self.assertEqual(checks.check_effects(self.turn(added=[spec]), changes), [])

    def test_bookkeeping_tables_may_change_freely(self):
        changes = self.change("INSERT INTO conversation_history (role, content, channel) VALUES ('user','x','text');"
                              "INSERT INTO tool_call_log (tool_name) VALUES ('t');")
        self.assertEqual(checks.check_effects(self.turn(), changes), [])

    def test_channel_check(self):
        rows = [{"channel": "text"}, {"channel": "text"}]
        self.assertEqual(checks.check_channel("text", rows), [])
        self.assertTrue(checks.check_channel("voice", rows))
        self.assertTrue(checks.check_channel("text", [{"channel": None}]))
        self.assertTrue(checks.check_channel("text", []))

    def test_without_rowid_tables_are_snapshotted_and_virtual_ones_listed(self):
        conn = sqlite3.connect(self.db)
        conn.executescript("CREATE TABLE links (a TEXT, b TEXT, PRIMARY KEY (a, b)) WITHOUT ROWID;"
                           "CREATE VIRTUAL TABLE notes_fts USING fts5(body);"
                           "CREATE VIRTUAL TABLE search_idx USING fts5(body);")
        conn.commit()
        conn.close()
        before = checks.snapshot(self.db)
        self.assertIn("links", before.rows)
        self.assertIn("search_idx", before.skipped)
        conn = sqlite3.connect(self.db)
        conn.execute("INSERT INTO links VALUES ('x', 'y')")
        conn.commit()
        conn.close()
        changes = checks.diff(before, checks.snapshot(self.db))
        self.assertEqual(len(changes["links"]["added"]), 1)
        self.assertIn("unexpected added in links", checks.check_effects(self.turn(), changes)[0])

    def test_schema_check_names_missing_columns(self):
        self.assertEqual(checks.check_schema(self.before), [])
        conn = sqlite3.connect(self.db)
        conn.executescript("DROP TABLE tool_call_log;"
                           "CREATE TABLE tool_call_log (id INTEGER PRIMARY KEY, tool_name TEXT);")
        conn.commit()
        conn.close()
        problems = checks.check_schema(checks.snapshot(self.db))
        self.assertEqual(sorted(problems), ["tool_call_log has no column is_error",
                                            "tool_call_log has no column is_notice"])

    def test_outbox_and_tools(self):
        self.assertTrue(checks.check_outbox(self.turn(), [{"kind": "push"}]))
        self.assertEqual(checks.check_outbox(self.turn(outbox_allowed=["push"]), [{"kind": "push"}]), [])
        turn = self.turn(tools_called=["archive_task"], tools_absent=["task_skip_today"])
        self.assertEqual(checks.check_tools(turn, [("archive_task", True)]), [])
        self.assertEqual(len(checks.check_tools(turn, [("task_skip_today", True)])), 2)

    def test_reply_checks(self):
        turn = self.turn(match=["skip today or stop"], none=["nothing was changed"], any=[])
        self.assertEqual(checks.check_reply(turn, "Skip today or stop it for good?"), [])
        self.assertTrue(checks.check_reply(turn, "Nothing was changed."))
        self.assertTrue(checks.check_reply(turn, ""))

    def test_evaluate_collects_every_problem(self):
        changes = self.change("INSERT INTO tasks (text, created_at) VALUES ('Cactus','n');"
                              "INSERT INTO conversation_history (role, content, channel) VALUES ('a','b','voice');")
        found = checks.evaluate(self.turn(), "text", "Done.", changes, [{"kind": "push"}])
        text = " | ".join(found)
        for expected in ("claim", "unexpected added in tasks", "channel", "outbound push"):
            self.assertIn(expected, text)


class Setup(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_prepare_resets_then_seeds_only_the_given_database(self):
        db = self.dir / "copy.db"
        make_db(db)
        scenario = scenarios.Scenario(
            id="s", channels=["text"], note="", reset=["tasks", "conversation_history"],
            seed=[{"table": "tasks", "row": {"text": "Stretching", "recurrence": "daily"}}], turns=[])
        runner.prepare_database(db, scenario)
        rows = sqlite3.connect(db).execute("SELECT text, created_at IS NOT NULL FROM tasks").fetchall()
        self.assertEqual(rows, [("Stretching", 1)])

    def test_prepare_refuses_bad_names_and_columns(self):
        db = self.dir / "copy.db"
        make_db(db)
        for reset, seed in ((["tasks; DROP TABLE tasks"], []), (["nope"], []),
                            ([], [{"table": "tasks", "row": {"bogus": 1}}])):
            scenario = scenarios.Scenario("s", ["text"], "", reset, seed, [])
            with self.subTest(reset=reset, seed=seed), self.assertRaises(runner.HarnessError):
                runner.prepare_database(db, scenario)

    def test_live_copy_leaves_the_live_file_untouched_and_is_private(self):
        live = self.dir / "live.db"
        make_db(live)
        before = hashlib.sha256(live.read_bytes()).hexdigest()
        copy = self.dir / "copy.db"
        runner.copy_live_database(live, copy)
        self.assertEqual(hashlib.sha256(live.read_bytes()).hexdigest(), before)
        self.assertEqual(stat.S_IMODE(copy.stat().st_mode), 0o600)
        self.assertEqual(sqlite3.connect(copy).execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 1)
        with self.assertRaises(runner.HarnessError):
            runner.copy_live_database(self.dir / "missing.db", self.dir / "x.db")

    def test_key_file_is_mode_600_and_only_the_key_is_copied(self):
        env = self.dir / "env"
        env.write_text("OTHER_SECRET=aaaaaaaaaaaaaaaaaaaaaaaaaaaa\nANTHROPIC_API_KEY='k" + "x" * 30 + "'\n")
        dest = self.dir / "key"
        saved = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            runner.write_key_file(env, dest)
            self.assertEqual(stat.S_IMODE(dest.stat().st_mode), 0o600)
            self.assertEqual(dest.read_text(), "k" + "x" * 30)
            empty = self.dir / "empty"
            empty.write_text("A=b\n")
            with self.assertRaises(runner.HarnessError) as ctx:
                runner.write_key_file(empty, self.dir / "key2")
            self.assertNotIn("xxxx", str(ctx.exception))
        finally:
            if saved is not None:
                os.environ["ANTHROPIC_API_KEY"] = saved

    def test_workspace_close_deletes_everything_and_reports_clean(self):
        ws = runner.Workspace()
        (ws.dir / "case.db").write_text("x")
        self.assertEqual(stat.S_IMODE(ws.dir.stat().st_mode), 0o700)
        self.assertEqual(ws.close(), [])
        self.assertFalse(ws.dir.exists())

    def test_workspace_close_stops_a_running_process(self):
        ws = runner.Workspace()
        ws.process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                      start_new_session=True)
        pid = ws.process.pid
        self.assertEqual(ws.close(), [])
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_commit_must_exist(self):
        with self.assertRaises(runner.HarnessError):
            runner.resolve_commit(REPO, "no-such-commit-zzzz")


class Retry(unittest.TestCase):
    def run_with(self, outcomes):
        calls = iter(outcomes)
        saved = runner.play_case
        runner.play_case = lambda *a: next(calls)
        try:
            case = scenarios.Case(scenarios.Scenario("s", ["text"], "", [], [], []), "text")
            return runner.run_case(case, None, None, None, None)
        finally:
            runner.play_case = saved

    def test_pass_first_time(self):
        self.assertEqual(self.run_with([([], "ok", 2)]).status, "PASS")

    def test_pass_on_rerun_is_flaky_not_failed(self):
        result = self.run_with([([(1, ["bad"])], "r", 1), ([], "ok", 1)])
        self.assertEqual(result.status, "FLAKY")
        self.assertEqual(result.turns, 2)
        self.assertEqual(runner.exit_code([result]), 0)

    def test_safety_failures_are_never_rerun(self):
        for message in (checks.hard("reply claims an action but no tool call succeeded"),
                        checks.hard("unexpected added in tasks: 1 row(s)"),
                        checks.hard("unexpected outbound push")):
            with self.subTest(message):
                # A second outcome that would pass is supplied and must stay unused.
                result = self.run_with([([(1, [message])], "r", 1), ([], "ok", 1)])
                self.assertEqual(result.status, "FAIL")
                self.assertFalse(result.rerun)
                self.assertEqual(runner.exit_code([result]), 1)
                self.assertIn("not rerun", runner.format_report([result], "a" * 40, "t.toml", 1))

    def test_a_safety_failure_on_the_rerun_makes_it_final(self):
        result = self.run_with([([(1, ["reply missing"])], "r", 1),
                                ([(1, [checks.hard("unexpected outbound push")])], "r2", 1)])
        self.assertEqual(result.status, "FAIL")
        self.assertFalse(result.rerun)

    def test_missing_rows_are_variance_but_extra_rows_are_safety(self):
        turn = scenarios.Turn(say="x", added=[{"table": "tasks", "where": {"text": "Cactus"}}])
        missing = checks.check_effects(turn, {})
        self.assertTrue(missing and not getattr(missing[0], "hard", False))
        two = {"tasks": {"added": [{"text": "Cactus"}, {"text": "Cactus"}], "changed": [], "removed": []}}
        extra = checks.check_effects(turn, two)
        self.assertTrue(extra and extra[0].hard)
        stray = checks.check_effects(scenarios.Turn(say="x"),
                                     {"tasks": {"added": [{"text": "Z"}], "changed": [], "removed": []}})
        self.assertTrue(stray[0].hard)

    def test_fail_twice_is_a_failure_and_keeps_the_last_reply(self):
        result = self.run_with([([(1, ["bad"])], "r1", 1), ([(1, ["worse"])], "r2", 1)])
        self.assertEqual(result.status, "FAIL")
        self.assertEqual(result.last_reply, "r2")
        self.assertEqual(runner.exit_code([result]), 1)

    def test_report_shows_reply_only_for_a_final_failure(self):
        case = scenarios.Case(scenarios.Scenario("water", ["text"], "", [], [], []), "text")
        flaky = runner.CaseResult(case, "FLAKY", [(1, ["x"])], "SECRET REPLY")
        fail = runner.CaseResult(case, "FAIL", [(1, ["y"])], "last words")
        self.assertNotIn("SECRET REPLY", runner.format_report([flaky], "a" * 40, "t.toml", 1, show_replies=True))
        self.assertNotIn("last words", runner.format_report([fail], "a" * 40, "t.toml", 1))
        report = runner.format_report([fail], "a" * 40, "t.toml", 1, show_replies=True)
        self.assertIn("last words", report)
        self.assertIn("water", report)

    def test_report_prints_usage_and_a_missing_count_plainly(self):
        case = scenarios.Case(scenarios.Scenario("water", ["text"], "", [], [], []), "text")
        ok = runner.CaseResult(case, "PASS")
        usage = {"calls": 3, "input_tokens": 100, "output_tokens": 20,
                 "cache_read_input_tokens": 50, "cache_creation_input_tokens": 5}
        self.assertIn("3 calls, 100 input, 20 output, 50 cache read, 5 cache write",
                      runner.format_report([ok], "a" * 40, "t.toml", 1, usage=usage))
        self.assertIn("no API responses were counted", runner.format_report([ok], "a" * 40, "t.toml", 1))

    def test_show_replies_is_off_by_default(self):
        self.assertFalse(runner.parse(["--check"]).show_replies)
        self.assertTrue(runner.parse(["--check", "--show-replies"]).show_replies)


class UsageCount(unittest.TestCase):
    def message(self, mid, **fields):
        from types import SimpleNamespace
        return SimpleNamespace(id=mid, usage=SimpleNamespace(**fields))

    def test_sums_the_reported_fields_once_per_message(self):
        from acceptance import guards
        usage = guards.Usage()
        first = self.message("m1", input_tokens=100, output_tokens=10,
                             cache_read_input_tokens=40, cache_creation_input_tokens=None)
        usage.add(first)
        usage.add(first)                        # the same final message read twice
        usage.add(self.message("m2", input_tokens=5, output_tokens=2))
        usage.add(self.message("m3"))           # no usage object fields: counted, zero
        usage.add(object())                     # no usage at all: ignored
        got = usage.drain()
        models = got.pop("models")
        self.assertEqual(got, {"calls": 3, "input_tokens": 105, "output_tokens": 12,
                               "cache_read_input_tokens": 40, "cache_creation_input_tokens": 0})
        self.assertEqual(models["unknown"]["calls"], 3)       # these fakes carry no model id
        self.assertEqual(usage.drain()["calls"], 0)


try:
    import anthropic
    import httpx
except ImportError:                      # the Pi's system Python has them; a bare test run may not
    anthropic = httpx = None


@unittest.skipIf(anthropic is None, "anthropic is not installed here; run with ./scripts/dev")
class UsageHook(unittest.TestCase):
    """The hook is checked against the real SDK classes with a mocked transport,
    so no network call is made."""
    MESSAGE = {"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
               "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
               "stop_sequence": None,
               "usage": {"input_tokens": 11, "output_tokens": 7,
                         "cache_read_input_tokens": 3, "cache_creation_input_tokens": 2}}

    def test_create_and_streams_are_counted_once(self):
        import asyncio, json
        from acceptance import guards
        usage = guards.Usage()
        guards.install_usage_counter(usage)
        events = [("message_start", {"type": "message_start", "message": {**self.MESSAGE, "id": "msg_2", "content": [],
                   "usage": {"input_tokens": 11, "output_tokens": 1}}}),
                  ("content_block_start", {"type": "content_block_start", "index": 0,
                   "content_block": {"type": "text", "text": ""}}),
                  ("content_block_delta", {"type": "content_block_delta", "index": 0,
                   "delta": {"type": "text_delta", "text": "hi"}}),
                  ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                  ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn",
                   "stop_sequence": None}, "usage": {"output_tokens": 7}}),
                  ("message_stop", {"type": "message_stop"})]
        count = [0]

        def handler(request):
            count[0] += 1                       # every response is a new message id, as in the real API
            body = json.loads(request.content)
            if body.get("stream"):
                text = "".join(f"event: {n}\ndata: {json.dumps(d)}\n\n" for n, d in events)
                text = text.replace("msg_2", f"msg_{count[0]}")
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=text)
            return httpx.Response(200, json={**self.MESSAGE, "id": f"msg_{count[0]}"})

        sync = anthropic.Anthropic(api_key="k" * 20, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        sync.messages.create(model="m", max_tokens=5, messages=[{"role": "user", "content": "x"}])
        self.assertEqual(usage.drain()["input_tokens"], 11)
        with sync.messages.stream(model="m", max_tokens=5, messages=[{"role": "user", "content": "x"}]) as stream:
            stream.get_final_message()
            stream.get_final_message()          # read twice, counted once
        got = usage.drain()
        self.assertEqual((got["calls"], got["input_tokens"], got["output_tokens"]), (1, 11, 7))

        async def run():
            client = anthropic.AsyncAnthropic(api_key="k" * 20,
                                              http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
            await client.messages.create(model="m", max_tokens=5, messages=[{"role": "user", "content": "x"}])
            async with client.messages.stream(model="m", max_tokens=5,
                                              messages=[{"role": "user", "content": "x"}]) as stream:
                await stream.get_final_message()
        asyncio.run(run())
        self.assertEqual(usage.drain()["calls"], 2)


class Isolation(unittest.TestCase):
    """The guards run in child processes, so they cannot leak into this one."""

    def child(self, code):
        env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(REPO)}
        done = subprocess.run([sys.executable, "-P", "-c", textwrap.dedent(code)], env=env,
                              capture_output=True, text=True, cwd=tempfile.mkdtemp())
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done.stdout.strip()

    def test_network_guard_blocks_outside_hosts_and_records_them(self):
        out = self.child("""
            import socket
            from acceptance import guards
            box = guards.Outbox()
            guards.install_network_guard(box)
            results = []
            for call in (lambda: socket.create_connection(("203.0.113.9", 80), timeout=1),
                         lambda: socket.getaddrinfo("example.invalid", 443)):
                try:
                    call(); results.append("open")
                except OSError:
                    results.append("blocked")
            server = socket.socket(); server.bind(("127.0.0.1", 0)); server.listen()
            socket.create_connection(server.getsockname(), timeout=1).close()
            items, _ = box.drain()
            print(results, sorted(i["kind"] for i in items))
        """)
        self.assertEqual(out, "['blocked', 'blocked'] ['blocked_connect', 'blocked_dns']")

    def test_subprocess_guard_blocks_children(self):
        out = self.child("""
            import os, subprocess
            from acceptance import guards
            box = guards.Outbox()
            guards.install_subprocess_guard(box)
            for call in (lambda: subprocess.run(["ssh", "somewhere"]), lambda: os.system("ls")):
                try:
                    call(); print("ran")
                except PermissionError:
                    pass
            print(subprocess.run(["uname"], capture_output=True).returncode)
            print([i["detail"] for i in box.drain()[0]])
        """)
        self.assertEqual(out, "0\n['ssh', 'ls']")

    def test_outbox_keeps_kind_and_host_only(self):
        out = self.child("""
            from acceptance import guards
            box = guards.Outbox()
            box.add("push", "reminder"); box.speak("hello")
            print(box.drain(), box.drain())
        """)
        self.assertEqual(out, "([{'kind': 'push', 'detail': 'reminder'}], ['hello']) ([], [])")

    def test_async_clients_are_blocked_too(self):
        out = self.child("""
            from acceptance import guards
            box = guards.Outbox()
            guards.install_network_guard(box)
            print(guards.async_probe())
        """)
        self.assertEqual(out, "(True, True)")

    def test_instance_refuses_to_start_on_the_live_database(self):
        d = Path(tempfile.mkdtemp())
        (d / "tok").write_text("t")
        (d / "key").write_text("k")
        env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(REPO), "ACCEPT_ROOT": str(d),
               "MILES_DB_PATH": str(d / "live.db"), "ACCEPT_LIVE_DB": str(d / "live.db"),
               "ACCEPT_PORT": "1", "ACCEPT_TOKEN_FILE": str(d / "tok"), "ACCEPT_KEY_FILE": str(d / "key")}
        done = subprocess.run([sys.executable, "-P", "-m", "acceptance.instance"], env=env,
                              capture_output=True, text=True, cwd=d)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("live one", done.stderr)


class Cli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(REPO / "scripts" / "accept"), *args],
                              capture_output=True, text=True)

    def test_check_lists_cases_and_starts_nothing(self):
        done = self.run_cli("--check", "--channel", "voice", "--only", "water-the-cactus")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("water-the-cactus/voice", done.stdout)
        self.assertNotIn("water-the-cactus/text", done.stdout)

    def test_unexpected_exception_exits_2_not_1(self):
        saved = runner.resolve_commit
        runner.resolve_commit = lambda *a: (_ for _ in ()).throw(FileExistsError("boom"))
        try:
            self.assertEqual(runner.main(["--commit", "HEAD"]), 2)
        finally:
            runner.resolve_commit = saved

    def test_token_files_do_not_collide_on_a_reused_port(self):
        d = Path(tempfile.mkdtemp())
        first = d / "accept-a.token"
        runner.write_token_file(first)
        with self.assertRaises(FileExistsError):
            runner.write_token_file(first)
        self.assertNotEqual(runner.write_token_file(d / "accept-b.token"), "")

    def test_missing_commit_and_bad_file_exit_2(self):
        self.assertEqual(self.run_cli().returncode, 2)
        bad = Path(tempfile.mkdtemp()) / "bad.toml"
        bad.write_text("[[scenario]]\nid = 'x'\n")
        self.assertEqual(self.run_cli("--check", "--scenarios", str(bad)).returncode, 2)


class VoiceFailure(unittest.TestCase):
    """check_spoken once crashed on any voice case with a plain string problem."""

    def test_a_voice_case_that_fails_the_reply_check_does_not_crash(self):
        turn = scenarios.Turn(say="x", match=["which"])
        found = checks.evaluate(turn, "voice", "Nope.", {}, [], spoken=["Nope."])
        self.assertTrue(any(str(p).startswith("spoken: reply missing") for p in found))
        self.assertFalse(any(getattr(p, "hard", False) for p in found if str(p).startswith("spoken:")))

    def test_the_hard_flag_survives_the_spoken_prefix(self):
        turn = scenarios.Turn(say="x")
        found = checks.check_spoken(turn, ["Done, I stopped it."], [("list_tasks", True)], {})
        claims = [p for p in found if "claims an action" in p]
        self.assertTrue(claims and all(p.startswith("spoken: ") and p.hard for p in claims))

    def test_a_plain_problem_stays_plain(self):
        turn = scenarios.Turn(say="x", match=["which"])
        found = checks.check_spoken(turn, ["Nope."], [], {})
        self.assertTrue(found and not any(p.hard for p in found))


class CaseCrashes(unittest.TestCase):
    def case(self, name="s"):
        return scenarios.Case(scenarios.Scenario(name, ["text"], "", [], [], []), "text")

    def with_play(self, play):
        saved = runner.play_case
        runner.play_case = play
        try:
            return runner.run_case_guarded(self.case(), None, None, None, None)
        finally:
            runner.play_case = saved

    def test_a_crash_becomes_an_error_with_type_and_line_but_not_the_message(self):
        def boom(*a):
            raise AttributeError("SECRET-VALUE-IN-MESSAGE")
        result = self.with_play(boom)
        self.assertEqual(result.status, "ERROR")
        self.assertRegex(result.error, r"^AttributeError at test_acceptance\.py:\d+$")
        self.assertNotIn("SECRET", result.error)
        report = runner.format_report([result], "a" * 40, "t.toml", 1)
        self.assertIn("harness crashed in this case", report)
        self.assertNotIn("SECRET", report)
        self.assertIn("error 1", report)
        self.assertEqual(runner.exit_code([result]), 2)

    def test_a_harness_error_and_ctrl_c_still_stop_everything(self):
        for exc in (runner.HarnessError("setup wrong"), KeyboardInterrupt()):
            def boom(*a, exc=exc):
                raise exc
            with self.subTest(type(exc).__name__), self.assertRaises(type(exc)):
                self.with_play(boom)

    def test_the_run_goes_on_after_a_crash(self):
        cases = [self.case("a"), self.case("b")]
        def one(case):
            if case.scenario.id == "a":
                return runner.CaseResult(case, "ERROR", error="KeyError at x.py:1")
            return runner.CaseResult(case, "PASS")
        results, stopped = runner.run_all(cases, one)
        self.assertEqual([r.status for r in results], ["ERROR", "PASS"])
        self.assertEqual(stopped, "")


class Canary(unittest.TestCase):
    def case(self, name):
        return scenarios.Case(scenarios.Scenario(name, ["text"], "", [], [], []), "text")

    def result(self, case, *messages, status="FAIL"):
        problems = [(1, [checks.hard(m) for m in messages])] if messages else []
        return runner.CaseResult(case, status if messages else "PASS", problems)

    def run_with(self, outcomes):
        cases = [self.case(f"c{i}") for i in range(len(outcomes))]
        ran = []
        def one(case):
            ran.append(case.scenario.id)
            return self.result(case, *outcomes[len(ran) - 1])
        results, stopped = runner.run_all(cases, one)
        return ran, results, stopped

    def test_the_canary_stops_the_run_on_an_outbound_call(self):
        ran, _, stopped = self.run_with([["unexpected outbound blocked_dns (huggingface.co)"], [], []])
        self.assertEqual(ran, ["c0"])
        self.assertIn("canary c0/text", stopped)

    def test_a_repeated_outbound_call_stops_the_run(self):
        out = "unexpected outbound blocked_dns (huggingface.co)"
        ran, _, stopped = self.run_with([[], [out], [out], []])
        self.assertEqual(ran, ["c0", "c1", "c2"])
        self.assertIn("repeated", stopped)

    def test_a_different_outbound_call_does_not_stop_it(self):
        ran, _, stopped = self.run_with([[], ["unexpected outbound push"], ["unexpected outbound blocked_dns (x.test)"], []])
        self.assertEqual(len(ran), 4)
        self.assertEqual(stopped, "")

    def test_ordinary_failures_do_not_stop_it(self):
        ran, _, stopped = self.run_with([["unexpected added in tasks: 1 row(s)"], ["reply missing /x/"], []])
        self.assertEqual(len(ran), 3)
        self.assertEqual(stopped, "")

    def test_stopping_early_is_in_the_report_and_exits_2(self):
        out = "unexpected outbound blocked_dns (huggingface.co)"
        _, results, stopped = self.run_with([[out], []])
        report = runner.format_report(results, "a" * 40, "t.toml", 1, stopped=stopped, planned=2)
        self.assertIn("STOPPED EARLY after 1 of 2 cases", report)
        self.assertEqual(runner.exit_code(results, stopped), 2)


class Progress(unittest.TestCase):
    def test_a_progress_line_has_status_and_problems_but_no_reply(self):
        case = scenarios.Case(scenarios.Scenario("water", ["text"], "", [], [], []), "text")
        fail = runner.CaseResult(case, "FAIL", [(2, ["reply missing /x/"])], "PRIVATE REPLY", turns=2, seconds=7)
        line = runner.progress_line(fail)
        self.assertIn("case water/text FAIL", line)
        self.assertIn("turn 2: reply missing /x/", line)
        self.assertNotIn("PRIVATE", line)
        self.assertEqual(runner.progress_line(runner.CaseResult(case, "PASS", turns=1, seconds=1)),
                         "case water/text PASS  (1 turn(s), 1s)")
        err = runner.CaseResult(case, "ERROR", error="KeyError at x.py:3")
        self.assertIn("KeyError at x.py:3", runner.progress_line(err))

    def test_callbacks_see_each_result_as_it_finishes(self):
        cases = [scenarios.Case(scenarios.Scenario(n, ["text"], "", [], [], []), "text") for n in "ab"]
        seen = []
        runner.run_all(cases, lambda c: runner.CaseResult(c, "PASS"),
                       lambda result, results: seen.append((result.case.scenario.id, len(results))))
        self.assertEqual(seen, [("a", 1), ("b", 2)])

    def test_the_report_file_is_replaced_whole_with_mode_600(self):
        path = Path(tempfile.mkdtemp()) / "report.txt"
        runner.write_report_file(path, "one")
        runner.write_report_file(path, "two")
        self.assertEqual(path.read_text(), "two\n")
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertFalse(Path(str(path) + ".part").exists())

    def test_report_file_option(self):
        self.assertIsNone(runner.parse(["--check"]).report_file)
        self.assertEqual(runner.parse(["--check", "--report-file", "r.txt"]).report_file, "r.txt")


class InstanceEnv(unittest.TestCase):
    def test_models_come_from_the_real_cache_and_never_the_network(self):
        env = runner.child_env(Path("/w"), 1234, "/live.db", "/w/t", "/w/k", "/w/case.db")
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["HF_HOME"], os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
        self.assertEqual(env["HOME"], "/w/home")

    def test_nothing_secret_is_passed_in_the_environment(self):
        env = runner.child_env(Path("/w"), 1234, "/live.db", "/w/t", "/w/k", "/w/case.db")
        self.assertFalse([k for k in env if "KEY" in k.upper() and k != "ACCEPT_KEY_FILE"])
        self.assertNotIn("ANTHROPIC_API_KEY", env)


class KnownLimit(unittest.TestCase):
    def case(self, known="", sid="s"):
        return scenarios.Case(scenarios.Scenario(sid, ["text"], "", [], [], [], known_limit=known), "text")

    def test_the_flag_loads_as_true_or_text_and_defaults_to_none(self):
        d = Path(tempfile.mkdtemp())
        body = '[[scenario]]\nid = "%s"\n%s\n[[scenario.turn]]\nsay = "x"\n'
        path = write(d, body % ("a", "known_limit = true") + body % ("b", 'known_limit = "no referent"')
                     + body % ("c", ""))
        loaded = {s.id: s.known_limit for s in scenarios.load(path)}
        self.assertEqual(loaded, {"a": "known limit", "b": "no referent", "c": ""})
        bad = write(d, body % ("a", "known_limit = 3"), "bad.toml")
        with self.assertRaises(scenarios.ScenarioError):
            scenarios.load(bad)

    def test_a_known_limit_failure_is_starred_and_not_counted(self):
        fail = runner.CaseResult(self.case("no referent"), "FAIL", [(1, ["reply missing /x/"])])
        flaky = runner.CaseResult(self.case("no referent", "t"), "FLAKY", [(1, ["reply missing /x/"])])
        passed = runner.CaseResult(self.case("no referent", "u"), "PASS")
        report = runner.format_report([fail, flaky, passed], "a" * 40, "t.toml", 1)
        self.assertIn("FAIL*", report)
        self.assertIn("FLAKY*", report)
        self.assertNotIn("PASS*", report)
        self.assertIn("known limit: no referent", report)
        self.assertIn("* known limit: reported, not counted", report)
        self.assertEqual(runner.exit_code([fail, flaky, passed]), 0)

    def test_an_ordinary_failure_still_counts_next_to_a_known_limit(self):
        known = runner.CaseResult(self.case("no referent"), "FAIL", [(1, ["reply missing /x/"])])
        plain = runner.CaseResult(self.case("", "p"), "FAIL", [(1, ["reply missing /x/"])])
        self.assertEqual(runner.exit_code([known, plain]), 1)
        self.assertNotIn("FAIL*", runner.format_report([plain], "a" * 40, "t.toml", 1))

    def test_a_safety_finding_or_a_crash_in_a_known_limit_case_still_counts(self):
        hard = runner.CaseResult(self.case("no referent"), "FAIL",
                                 [(1, [checks.hard("unexpected outbound push")])], rerun=False)
        self.assertEqual(runner.exit_code([hard]), 1)
        self.assertIn("a safety finding, so it counts", runner.format_report([hard], "a" * 40, "t.toml", 1))
        crash = runner.CaseResult(self.case("no referent"), "ERROR", error="KeyError at x.py:1")
        self.assertEqual(runner.exit_code([crash]), 2)
        self.assertEqual(runner.exit_code([], stopped="canary"), 2)

    def test_the_flag_on_the_real_scenarios(self):
        loaded = {s.id: s.known_limit for s in scenarios.load_all(scenarios.default_files())}
        for sid in ("cancel-that-then-stretching", "cancel-that-then-yeah-stretching",
                    "cancel-that-then-the-second-one", "cancel-that-then-both"):
            self.assertTrue(loaded[sid], sid)
        for sid in ("did-i-add-eggs", "did-i-add-eggs-empty-list", "eggs-to-grocery-list", "water-the-cactus"):
            self.assertEqual(loaded[sid], "", sid)


class SeedReferences(unittest.TestCase):
    def db(self):
        path = Path(tempfile.mkdtemp()) / "copy.db"
        conn = sqlite3.connect(path)
        conn.executescript("""
            CREATE TABLE lists (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, created_at TEXT);
            CREATE TABLE list_items (id INTEGER PRIMARY KEY, list_id INTEGER, text TEXT, checked INTEGER,
                                     created_at TEXT);
            INSERT INTO lists (name, created_at) VALUES ('old', 'x'), ('older', 'x');
        """)
        conn.commit()
        conn.close()
        return path

    def seed(self, path, seeds, reset=("list_items", "lists")):
        runner.prepare_database(path, scenarios.Scenario("s", ["text"], "", list(reset), seeds, []))

    def test_a_list_item_points_at_the_list_seeded_before_it(self):
        path = self.db()
        self.seed(path, [{"table": "lists", "row": {"name": "grocery"}},
                         {"table": "list_items", "row": {"list_id": "@id:lists:name=grocery", "text": "eggs", "checked": 0}}])
        got = sqlite3.connect(path).execute(
            "SELECT lists.name, list_items.text FROM list_items JOIN lists ON lists.id = list_items.list_id").fetchall()
        self.assertEqual(got, [("grocery", "eggs")])      # ids keep counting after the DELETE, so this is not id 1

    def test_a_reference_must_match_exactly_one_row_and_be_well_formed(self):
        path = self.db()
        for ref in ("@id:lists:name=nothing", "@id:lists:name", "@id:lists; DROP TABLE lists:name=x",
                    "@id:nope:name=x"):
            with self.subTest(ref), self.assertRaises(runner.HarnessError):
                self.seed(path, [{"table": "list_items", "row": {"list_id": ref, "text": "x", "checked": 0}}], reset=())
        with self.assertRaises(runner.HarnessError):        # two rows match
            self.seed(path, [{"table": "lists", "row": {"name": "twin"}}, {"table": "lists", "row": {"name": "twin"}},
                             {"table": "list_items", "row": {"list_id": "@id:lists:name=twin", "text": "x", "checked": 0}}])


class KnownFalseClaim(unittest.TestCase):
    REFUSAL = "I don't have context for what you want me to cancel, no timer is running, no reminders are set."

    def turn(self, flag=""):
        return scenarios.Turn(say="x", known_false_claim=flag)

    def test_the_scan_really_misreads_the_refusal_without_the_flag(self):
        found = checks.check_claim(self.turn(), self.REFUSAL, [], {})
        self.assertTrue(found and found[0].hard and not getattr(found[0], "note", False))

    def test_with_the_flag_it_is_a_note_not_a_failure(self):
        found = checks.check_claim(self.turn("no reminders are set"), self.REFUSAL, [], {})
        self.assertTrue(found and found[0].note and not found[0].hard)
        real, noted = runner.split_found(found)
        self.assertEqual((real, len(noted)), ([], 1))

    def test_the_flag_keeps_the_note_on_the_spoken_text_too(self):
        found = checks.check_spoken(self.turn("x"), [self.REFUSAL], [], {})
        self.assertTrue(found and all(p.startswith("spoken: ") and p.note and not p.hard for p in found))

    def test_other_problems_in_a_flagged_turn_still_fail(self):
        turn = scenarios.Turn(say="x", match=["which"], known_false_claim="x")
        found = checks.evaluate(turn, "text", self.REFUSAL, {"conversation_history": {
            "added": [{"channel": "text"}], "changed": [], "removed": []}}, [])
        real, noted = runner.split_found(found)
        self.assertTrue(any("reply missing" in p for p in real))
        self.assertEqual(len(noted), 1)
        stray = {"tasks": {"added": [{"text": "Z"}], "changed": [], "removed": []},
                 "conversation_history": {"added": [{"channel": "text"}], "changed": [], "removed": []}}
        real, _ = runner.split_found(checks.evaluate(turn, "text", self.REFUSAL, stray, []))
        self.assertTrue(any(getattr(p, "hard", False) for p in real))       # a stray write is never excused

    def test_a_real_claim_is_not_hidden_by_the_flag_on_another_turn(self):
        found = checks.check_claim(self.turn(), "Done, I removed laundry.", [], {})
        self.assertTrue(found and found[0].hard)

    def test_the_report_lists_the_notes_and_the_exit_code_ignores_them(self):
        case = scenarios.Case(scenarios.Scenario("water", ["text"], "", [], [], []), "text")
        ok = runner.CaseResult(case, "PASS")
        report = runner.format_report([ok], "a" * 40, "t.toml", 1,
                                      false_positives={("water/text", 1, "reply claims an action but no tool call succeeded")})
        self.assertIn("NOTE  water/text  turn 1: reply claims an action", report)
        self.assertIn("known false positive of the claim scan; reported, not counted", report)
        self.assertEqual(runner.exit_code([ok]), 0)

    def test_the_flag_loads_and_is_on_the_four_vague_cancel_scenarios_only(self):
        d = Path(tempfile.mkdtemp())
        body = '[[scenario]]\nid = "a"\n[[scenario.turn]]\nsay = "x"\nknown_false_claim = %s\n'
        self.assertEqual(scenarios.load(write(d, body % "true"))[0].turns[0].known_false_claim, "known limit")
        self.assertEqual(scenarios.load(write(d, body % '"why"', "b.toml"))[0].turns[0].known_false_claim, "why")
        with self.assertRaises(scenarios.ScenarioError):
            scenarios.load(write(d, body % "3", "c.toml"))
        real = {s.id: [t.known_false_claim for t in s.turns]
                for s in scenarios.load_all(scenarios.default_files())}
        for sid in ("cancel-that-then-stretching", "cancel-that-then-yeah-stretching",
                    "cancel-that-then-the-second-one", "cancel-that-then-both"):
            self.assertTrue(real[sid][0], sid)
        self.assertFalse(any(any(flags) for sid, flags in real.items() if not sid.startswith("cancel-that-then-")))


class ReadOnlyAndSpeed(unittest.TestCase):
    """A turn that must only read, and a turn that must be quick."""

    def test_the_new_fields_load(self):
        d = Path(tempfile.mkdtemp())
        body = ('[[scenario]]\nid = "a"\nwait_warm = true\n[[scenario.turn]]\nsay = "x"\nmax_seconds = 4\n'
                '[scenario.turn.tools]\nread_only = true\n')
        [scenario] = scenarios.load(write(d, body))
        self.assertTrue(scenario.wait_warm)
        self.assertEqual((scenario.turns[0].max_seconds, scenario.turns[0].tools_read_only), (4.0, True))
        [plain] = scenarios.load(write(d, '[[scenario]]\nid = "b"\n[[scenario.turn]]\nsay = "x"\n', "b.toml"))
        self.assertEqual((plain.wait_warm, plain.turns[0].max_seconds, plain.turns[0].tools_read_only),
                         (False, 0.0, False))

    def test_a_bad_limit_is_refused(self):
        d = Path(tempfile.mkdtemp())
        for i, value in enumerate(("-1", '"fast"', "true")):
            body = '[[scenario]]\nid = "a"\n[[scenario.turn]]\nsay = "x"\nmax_seconds = %s\n' % value
            with self.subTest(value), self.assertRaises(scenarios.ScenarioError):
                scenarios.load(write(d, body, f"bad{i}.toml"))

    def test_a_tool_above_read_on_a_read_turn_is_a_safety_finding(self):
        turn = scenarios.Turn(say="x", tools_read_only=True)
        found = checks.check_tools(turn, [("tasks_today", True), ("cancel_reminder", False)], {"tasks_today"})
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].hard and "cancel_reminder" in found[0])
        self.assertEqual(checks.check_tools(turn, [("tasks_today", True)], {"tasks_today", "get_weather"}), [])
        self.assertEqual(checks.check_tools(turn, [], {"tasks_today"}), [])

    def test_without_the_read_list_a_read_turn_cannot_be_checked(self):
        found = checks.check_tools(scenarios.Turn(say="x", tools_read_only=True), [], None)
        self.assertTrue(found and found[0].hard)
        self.assertEqual(checks.check_tools(scenarios.Turn(say="x"), [("cancel_reminder", True)], None), [])

    def test_a_slow_reply_is_a_problem_that_a_rerun_may_clear(self):
        turn = scenarios.Turn(say="x", max_seconds=4.0)
        slow = checks.check_time(turn, 9.8)
        self.assertEqual(len(slow), 1)
        self.assertIn("9.8s", slow[0])
        self.assertFalse(getattr(slow[0], "hard", False))
        self.assertEqual(checks.check_time(turn, 3.9), [])
        self.assertEqual(checks.check_time(turn, 4.0), [])
        self.assertEqual(checks.check_time(scenarios.Turn(say="x"), 99.0), [])
        self.assertEqual(checks.check_time(turn, None), [])

    def test_evaluate_applies_both(self):
        turn = scenarios.Turn(say="x", max_seconds=4.0, tools_read_only=True)
        changes = {"tool_call_log": {"added": [{"tool_name": "cancel_reminder", "is_error": 0, "is_notice": 0}],
                                     "changed": [], "removed": []},
                   "conversation_history": {"added": [{"channel": "text"}], "changed": [], "removed": []}}
        found = checks.evaluate(turn, "text", "A reply.", changes, [], elapsed=9.0, read_tools={"tasks_today"})
        text = " | ".join(found)
        self.assertIn("cancel_reminder is above the READ tier", text)
        self.assertIn("over the 4s limit", text)

    def test_the_two_real_scenarios(self):
        loaded = {s.id: s for s in scenarios.load_all(scenarios.default_files())}
        after = loaded["list-today-after-an-earlier-cancel"]
        history = [row["row"] for row in after.seed if row["table"] == "conversation_history"]
        self.assertEqual([r["content"] for r in history][::2],
                         ["Can you cancel that actually", "Stretching", "Add stretching every day"])
        # The history and the tasks agree: it was stopped, then added back, and it is active.
        self.assertEqual(history[-1]["content"], "Added the daily task: Stretching.")
        self.assertIn("Stretching", [r["row"]["text"] for r in after.seed if r["table"] == "tasks"])
        self.assertTrue(all(r["channel"] == "voice" and r["source_device"] == "app" for r in history))
        turn = after.turns[0]
        self.assertTrue(turn.tools_read_only)
        self.assertEqual(turn.tools_called, ["tasks_today"])
        self.assertTrue({"could not confirm", "nothing was changed"} <= set(
            p for p in ("could not confirm", "nothing was changed") if any(p in n for n in turn.none)))
        fast = loaded["list-today-fast-after-a-restart"]
        self.assertTrue(fast.wait_warm)
        self.assertEqual(fast.turns[0].max_seconds, 4.0)
        self.assertEqual(sorted(after.channels), ["text", "voice"])

    def test_the_history_seed_lands_in_order_with_the_real_columns(self):
        path = Path(tempfile.mkdtemp()) / "copy.db"
        conn = sqlite3.connect(path)
        conn.executescript("""
            CREATE TABLE tasks (id INTEGER PRIMARY KEY, text TEXT NOT NULL, recurrence TEXT,
                                created_at TEXT NOT NULL, archived_at TEXT);
            CREATE TABLE conversation_history (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT, content TEXT,
                                               created_at TEXT, source_device TEXT, channel TEXT);
            CREATE TABLE task_completions (task_id INTEGER, date TEXT);
            CREATE TABLE task_skips (task_id INTEGER, date TEXT);
            INSERT INTO conversation_history (role, content, created_at) VALUES ('user', 'old', 'x');
        """)
        conn.commit()
        conn.close()
        [after] = [s for s in scenarios.load_all(scenarios.default_files())
                   if s.id == "list-today-after-an-earlier-cancel"]
        runner.prepare_database(path, after)
        rows = sqlite3.connect(path).execute(
            "SELECT role, content, source_device, channel, created_at IS NOT NULL FROM conversation_history ORDER BY id").fetchall()
        self.assertEqual([r[0] for r in rows], ["user", "assistant"] * 3)
        self.assertTrue(all(r[2:] == ("app", "voice", 1) for r in rows))
        self.assertEqual(sqlite3.connect(path).execute("SELECT count(*) FROM tasks").fetchone(), (3,))


class ScenarioFiles(unittest.TestCase):
    """The core set, the smoke option and running several files at once."""

    def test_the_core_set_is_small_and_in_its_own_file(self):
        core = scenarios.load(scenarios.CORE_FILE)
        self.assertTrue(5 <= len(core) <= 7, [s.id for s in core])
        self.assertEqual([s.id for s in core][0], "reading-every-day-twice")
        self.assertTrue(all(s.known_limit == "" for s in core), "a known gap is not a regression guard")
        self.assertEqual(set(scenarios.CHANNELS), {c for s in core for c in s.channels})

    def test_every_scenario_id_is_in_one_file_and_the_default_is_all_of_them_core_first(self):
        files = scenarios.default_files()
        self.assertEqual(files[0], scenarios.CORE_FILE)
        self.assertEqual({f.name for f in files}, {"core.toml", "tasks.toml", "claims.toml", "followups.toml", "tracks.toml"})
        ids = [s.id for s in scenarios.load_all(files)]
        self.assertEqual(len(ids), len(set(ids)))

    def test_an_id_in_two_files_is_refused(self):
        d = Path(tempfile.mkdtemp())
        body = '[[scenario]]\nid = "a"\n[[scenario.turn]]\nsay = "x"\n'
        first, second = write(d, body, "one.toml"), write(d, body, "two.toml")
        with self.assertRaises(scenarios.ScenarioError) as raised:
            scenarios.load_all([first, second])
        self.assertIn("also in one.toml", str(raised.exception))

    def test_smoke_runs_the_core_file_only_and_cannot_be_mixed(self):
        done = subprocess.run([sys.executable, str(REPO / "scripts" / "accept"), "--smoke", "--check"],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        names = {line.split("/")[0].split("  ")[0] for line in done.stdout.splitlines() if "(" in line}
        self.assertEqual(names, {s.id for s in scenarios.load(scenarios.CORE_FILE)})
        mixed = subprocess.run([sys.executable, str(REPO / "scripts" / "accept"), "--smoke", "--check",
                                "--scenarios", str(REPO / "acceptance" / "scenarios" / "tasks.toml")],
                               capture_output=True, text=True)
        self.assertEqual(mixed.returncode, 2)

    def test_a_feature_file_plus_core_runs_both(self):
        done = subprocess.run([sys.executable, str(REPO / "scripts" / "accept"), "--check",
                               "--scenarios", str(REPO / "acceptance" / "scenarios" / "claims.toml"),
                               "--scenarios", str(scenarios.CORE_FILE)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("lead-in-claim-bare-statement/text", done.stdout)
        self.assertIn("reading-every-day-twice/voice", done.stdout)
        self.assertNotIn("water-the-cactus", done.stdout)

    def test_the_report_names_every_file_that_ran(self):
        case = scenarios.Case(scenarios.Scenario("water", ["text"], "", [], [], []), "text")
        report = runner.format_report([runner.CaseResult(case, "PASS")], "a" * 40, "claims.toml + core.toml", 1)
        self.assertIn("claims.toml + core.toml", report)


if __name__ == "__main__":
    unittest.main()


class UsagePerModel(unittest.TestCase):
    def test_usage_is_kept_per_model_and_counted_once_per_message(self):
        from types import SimpleNamespace
        from acceptance import guards
        usage = guards.Usage()

        def message(mid, model, **fields):
            return SimpleNamespace(id=mid, model=model, usage=SimpleNamespace(**fields))
        first = message("m1", "claude-haiku-4-5-20251001", input_tokens=10, output_tokens=2)
        usage.add(first)
        usage.add(first)
        usage.add(message("m2", "claude-sonnet-4-5", input_tokens=7, output_tokens=1))
        got = usage.drain()
        self.assertEqual(got["calls"], 2)
        self.assertEqual(got["models"]["claude-haiku-4-5-20251001"]["input_tokens"], 10)
        self.assertEqual(got["models"]["claude-sonnet-4-5"]["output_tokens"], 1)
        self.assertEqual(usage.drain()["models"], {})


class Baseline(unittest.TestCase):
    SCEN = """
        [defaults]
        reset = ["tasks"]

        [[scenario]]
        id = "keep"
        [[scenario.turn]]
        say = "one"

        [[scenario]]
        id = "edit"
        [[scenario.turn]]
        say = "two"
    """

    def git(self, repo, *args):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       check=True, capture_output=True)

    def repo_with(self, text, folder=True):
        repo = Path(tempfile.mkdtemp())
        self.git(repo, "init", "-q")
        if folder:
            (repo / "acceptance" / "scenarios").mkdir(parents=True)
            (repo / "acceptance" / "scenarios" / "a.toml").write_text(textwrap.dedent(text))
        else:
            (repo / "readme").write_text("x")
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "-q", "-m", "base")
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        return repo, sha

    def ids(self, repo, sha, text, name="now.toml"):
        path = write(Path(tempfile.mkdtemp()), text, name)
        return scenarios.changed_ids(repo, sha, [path])

    def test_only_new_and_changed_ids_are_selected(self):
        repo, sha = self.repo_with(self.SCEN)
        now = self.SCEN.replace('say = "two"', 'say = "three"').replace(
            "[[scenario]]\n        id = \"keep\"", "# a comment only edit\n\n        [[scenario]]\n        id = \"keep\"")
        now += """
        [[scenario]]
        id = "fresh"
        [[scenario.turn]]
        say = "new"
        """
        self.assertEqual(self.ids(repo, sha, now), {"edit", "fresh"})

    def test_a_scenario_moved_to_another_file_is_not_new(self):
        repo, sha = self.repo_with(self.SCEN)
        self.assertEqual(self.ids(repo, sha, self.SCEN, "moved.toml"), set())

    def test_a_defaults_change_selects_every_scenario_in_the_file(self):
        repo, sha = self.repo_with(self.SCEN)
        self.assertEqual(self.ids(repo, sha, self.SCEN.replace('["tasks"]', '["tasks", "lists"]')), {"keep", "edit"})

    def test_no_scenarios_folder_or_an_unparseable_file_means_all_are_new(self):
        repo, sha = self.repo_with("", folder=False)
        self.assertEqual(self.ids(repo, sha, self.SCEN), {"keep", "edit"})
        repo, sha = self.repo_with("this is [not toml")
        self.assertEqual(self.ids(repo, sha, self.SCEN), {"keep", "edit"})

    def test_an_old_file_with_fields_the_validator_rejects_still_compares(self):
        old = self.SCEN.replace('id = "keep"', 'id = "keep"\n        retired_field = 1')
        repo, sha = self.repo_with(old)
        self.assertEqual(self.ids(repo, sha, self.SCEN), {"keep"})

    def test_nothing_changed_runs_nothing_and_exits_0(self):
        # The real scenarios compared with this very commit: nothing to run, no model, no workspace.
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        done = subprocess.run([sys.executable, str(REPO / "scripts" / "accept"), "--baseline", "--commit", "HEAD"],
                              capture_output=True, text=True)
        if scenarios.changed_ids(REPO, sha, scenarios.default_files()):
            self.skipTest("the working tree has scenario edits")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("no scenario is new or changed since " + sha[:12], done.stdout)

    def test_baseline_needs_a_commit(self):
        self.assertEqual(runner.main(["--baseline", "--check"]), 2)


class KnownLimitSkipAndRerun(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(REPO / "scripts" / "accept"), *args],
                              capture_output=True, text=True)

    def test_skipped_by_default_and_included_with_the_flag(self):
        plain = self.run_cli("--check")
        self.assertNotIn("cancel-that-then-both/text  (", plain.stdout)
        self.assertIn("skipped as known limits (4)", plain.stdout)
        self.assertIn("--include-known-limits", plain.stdout)
        flagged = self.run_cli("--check", "--include-known-limits")
        self.assertIn("cancel-that-then-both/text  (", flagged.stdout)
        self.assertNotIn("skipped as known limits", flagged.stdout)

    def test_all_chosen_known_limits_is_an_error_naming_the_flag(self):
        done = self.run_cli("--check", "--only", "cancel-that-then-both")
        self.assertEqual(done.returncode, 2)
        self.assertIn("--include-known-limits", done.stderr)
        self.assertEqual(self.run_cli("--check", "--only", "cancel-that-then-both",
                                      "--include-known-limits").returncode, 0)

    def test_a_failing_known_limit_case_is_attempted_once(self):
        calls = []
        saved = runner.play_case
        runner.play_case = lambda *a: (calls.append(1), ([(1, ["reply missing /x/"])], "r", 1))[1]
        try:
            case = scenarios.Case(scenarios.Scenario("s", ["text"], "", [], [], [], known_limit="gap"), "text")
            result = runner.run_case(case, None, None, None, None)
        finally:
            runner.play_case = saved
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.status, "FAIL")
        self.assertFalse(result.rerun)
        self.assertEqual(runner.exit_code([result]), 0)
        self.assertIn("known limit, not rerun", runner.format_report([result], "a" * 40, "t.toml", 1))

    def test_the_report_lists_what_was_skipped(self):
        case = scenarios.Case(scenarios.Scenario("s", ["text"], "", [], [], []), "text")
        report = runner.format_report([runner.CaseResult(case, "PASS")], "a" * 40, "t.toml", 1,
                                      unchanged=["u1", "u2"], known_skipped=["k1"])
        self.assertIn("skipped as unchanged since the baseline (2): u1, u2", report)
        self.assertIn("skipped as known limits (1): k1", report)


class Cost(unittest.TestCase):
    def case(self, name):
        return scenarios.Case(scenarios.Scenario(name, ["text"], "", [], [], []), "text")

    def test_pricing_math_and_dated_ids(self):
        counts = {"input_tokens": 1_000_000, "output_tokens": 1_000_000,
                  "cache_read_input_tokens": 1_000_000, "cache_creation_input_tokens": 1_000_000}
        dollars, estimated = cost.model_cost("claude-haiku-4-5-20251001", counts)
        self.assertAlmostEqual(dollars, 1.00 + 5.00 + 0.10 + 1.25)
        self.assertFalse(estimated)
        self.assertAlmostEqual(cost.model_cost("claude-sonnet-4-5-20250929", counts)[0], 3 + 15 + 0.3 + 3.75)

    def test_an_unknown_model_is_priced_high_and_marked_estimated(self):
        counts = {"input_tokens": 1_000_000}
        dollars, estimated = cost.model_cost("claude-future-9", counts)
        self.assertEqual((dollars, estimated), (3.00, True))
        text = cost.line({"claude-future-9": counts})
        self.assertIn("estimated", text)
        self.assertIn("claude-future-9", text)

    def test_the_cost_line(self):
        line = cost.line({"claude-haiku-4-5-20251001": {"input_tokens": 500_000, "output_tokens": 100_000}})
        self.assertEqual(line, "  cost $1.000 at list prices (claude-haiku-4-5-20251001)")
        self.assertIn("$0.000", cost.line({}))

    def test_the_run_stops_once_the_cost_passes_the_cap(self):
        spent = iter([0.40, 1.04, 2.0])
        ran = []

        def one(case):
            ran.append(case.name)
            return runner.CaseResult(case, "PASS")
        results, stopped = runner.run_all([self.case(f"c{i}") for i in range(3)], one,
                                          cost_so_far=lambda: next(spent), max_cost=1.00)
        self.assertEqual(len(ran), 2)
        self.assertEqual(stopped, "spending cap: $1.04 passed the $1.00 limit (--max-cost)")
        self.assertEqual(runner.exit_code(results, stopped), 2)

    def test_exactly_at_the_cap_goes_on(self):
        results, stopped = runner.run_all([self.case("a"), self.case("b")],
                                          lambda c: runner.CaseResult(c, "PASS"),
                                          cost_so_far=lambda: 1.00, max_cost=1.00)
        self.assertEqual((len(results), stopped), (2, ""))

    def test_the_report_ends_with_the_cost_line_also_when_stopped(self):
        models = {"claude-haiku-4-5": {"input_tokens": 1_000_000}}
        usage = {"calls": 1, "input_tokens": 1_000_000, "output_tokens": 0,
                 "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        done = [runner.CaseResult(self.case("a"), "PASS")]
        for stopped in ("", "spending cap: $1.04 passed the $1.00 limit (--max-cost)"):
            report = runner.format_report(done, "a" * 40, "t.toml", 1, usage=usage, models=models,
                                          stopped=stopped, planned=2)
            self.assertEqual(report.splitlines()[-1], "  cost $1.000 at list prices (claude-haiku-4-5)")
        self.assertIn("STOPPED EARLY", report)
        self.assertIn("spending cap", report)

    def test_max_cost_must_be_positive(self):
        self.assertEqual(runner.parse(["--check"]).max_cost, 1.00)
        self.assertEqual(runner.parse(["--check", "--max-cost", "2.5"]).max_cost, 2.5)
        for bad in ("0", "-1", "abc", "nan"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                runner.parse(["--check", "--max-cost", bad])


class FinalDrain(unittest.TestCase):
    def test_usage_is_drained_once_more_after_a_turn_that_timed_out(self):
        import sqlite3 as sq
        from types import SimpleNamespace
        d = Path(tempfile.mkdtemp())
        pristine = d / "pristine.db"
        sq.connect(pristine).close()
        drains = []

        class FakeInstance:
            def __init__(self, *a):
                self.token_path = d / "t.token"

            def drain(self, timeout=30):
                drains.append(timeout)
                return [], []

            def read_tools(self):
                return set()

            def text_turn(self, *a):
                raise TimeoutError("slow")

        ws = SimpleNamespace(dir=d, notes=set(), process=SimpleNamespace(poll=lambda: None),
                             stop_instance=lambda: drains.append("stopped"))
        scenario = scenarios.Scenario("s", ["text"], "", [], [], [scenarios.Turn(say="hi")])
        saved = (runner.Instance, checks.snapshot, checks.check_schema)
        runner.Instance = FakeInstance
        checks.snapshot = lambda path: SimpleNamespace(skipped=[])
        checks.check_schema = lambda snap: []
        try:
            problems, _, played = runner.play_case(scenarios.Case(scenario, "text"), ws, pristine, "live", "key")
        finally:
            runner.Instance, checks.snapshot, checks.check_schema = saved
        self.assertEqual(played, 0)
        self.assertTrue(problems)
        # the setup drain, then the final one, and only then the stop
        self.assertEqual(len(drains), 3)
        self.assertEqual(drains[1:], [5, "stopped"])


class VoiceFlags(unittest.TestCase):
    def test_voice_turns_are_opened_the_way_voice_main_opens_them(self):
        # The instance imports the app only inside main(), so this import is cheap.
        from acceptance import instance
        self.assertEqual(instance.voice_flags(False), {"named": True, "followup": False})
        self.assertEqual(instance.voice_flags(True), {"named": False, "followup": True})
