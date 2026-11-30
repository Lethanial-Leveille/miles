"""Tests for the review findings F1, F3, F5, F6, F7, F8 and F9 of the budget harness."""
import contextlib
import io
import os
import sqlite3
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_acceptance_budget import (CONTRACT, DUMMY, FAKE_KEY, Offline, ProxyBase, fresh_hash, git, make_repo,  # noqa: E402
                                    message_json, post, real_ids, run_main, sse)

from acceptance import budget, instance_allowlist, ledger, meter, prices, runner  # noqa: E402


class StateFolder(ProxyBase):
    """F1: the ledger and the plans cannot be moved from the command line."""

    def test_there_is_no_state_dir_option(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            runner.parse(["--state-dir", str(self.dir), "--ledger"])

    def test_the_ledger_path_is_in_the_ledger_plan_and_footer_output(self):
        run_main("--ledger-init", "--state-dir", str(self.state))
        _, out, _ = run_main("--ledger", "--state-dir", str(self.state))
        self.assertIn(f"ledger: {self.ledger_path}", out)
        repo, sha = make_repo()
        smoke = budget.read_smoke_ids()
        ids = smoke + real_ids(7, skip=smoke)
        code, out, err = run_main("--plan", "--contract", CONTRACT, "--commit", sha, "--repo", str(repo),
                                  "--state-dir", str(self.state), "--only", ",".join(ids))
        self.assertEqual(code, 0, err)
        self.assertIn(f"ledger: {self.ledger_path}", out)
        conn = ledger.connect(self.ledger_path)
        saved, budget.STATE_DIR = budget.STATE_DIR, self.state
        try:
            footer = runner._footer("a" * 12, {"phase": "demo", "budget_micro": 300_000, "smoke_hold_micro": 0},
                                    meter.Meter(FAKE_KEY, conn, 1, 1), conn)
        finally:
            budget.STATE_DIR = saved
        self.assertIn(f"  ledger: {self.ledger_path}", footer)


class Drain(ProxyBase):
    """F5: calls still out are settled, or charged their worst case, before the connection closes."""

    def test_drain_waits_for_a_slow_call_and_records_its_real_cost(self):
        def slow(n):
            time.sleep(0.4)
            return 200, "application/json", message_json()
        self.start_proxy(slow)
        thread = threading.Thread(target=post, args=(self.url, self.body()))
        thread.start()
        time.sleep(0.1)
        self.assertGreater(self.meter.inflight, 0)
        self.meter.drain(timeout=10)
        self.assertEqual(self.meter.inflight, 0)
        self.assertEqual(self.spent(), 200)                    # 100 input + 20 output tokens, real usage
        thread.join()

    def test_a_call_that_never_settles_is_charged_its_worst_case_once(self):
        gate = threading.Event()
        self.addCleanup(gate.set)

        def stuck(n):
            gate.wait(5)
            return 200, "application/json", message_json()
        self.start_proxy(stuck)
        thread = threading.Thread(target=post, args=(self.url, self.body(max_tokens=100)))
        thread.start()
        time.sleep(0.2)
        worst = self.meter.inflight
        self.assertGreater(worst, 0)
        self.meter.drain(timeout=0.2)
        self.assertEqual(self.spent(), worst)
        self.assertEqual(self.meter.no_usage_calls, 1)
        gate.set()
        thread.join()
        time.sleep(0.3)
        self.assertEqual(self.spent(), worst)                  # the late answer is not charged again

    def test_drain_with_nothing_out_returns_at_once(self):
        self.start_proxy(lambda n: (200, "application/json", message_json()))
        started = time.monotonic()
        self.meter.drain(timeout=10)
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(self.spent(), 0)


class KeyShape(ProxyBase):
    """F6: a malformed key never reaches an error text."""

    def test_a_key_file_with_more_than_one_key_is_refused_without_showing_it(self):
        folder = self.dir / "cfg"
        folder.mkdir()
        os.chmod(folder, 0o700)
        for text in (FAKE_KEY + "\n# second line\n", FAKE_KEY + " extra\n", "sk-ant-a b\n", "sk-ant-\n"):
            with self.subTest(text[:12]):
                path = folder / "accept.key"
                path.write_text(text)
                os.chmod(path, 0o600)
                with self.assertRaises(budget.Refusal) as raised:
                    budget.load_key(path)
                self.assertNotIn("FAKE", str(raised.exception))

    def test_a_bad_header_value_is_a_502_charged_the_worst_case_and_never_printed(self):
        self.start_proxy(lambda n: (200, "application/json", message_json()))
        self.meter._key = "sk-ant-SECRETPART\nsecond"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            status, body = post(self.url, self.body())
        self.assertEqual(status, 502)
        self.assertEqual(self.upstream.requests, [])
        self.assertEqual(self.meter.no_usage_calls, 1)
        self.assertNotIn("SECRETPART", err.getvalue() + body.decode())

    def test_the_server_logs_only_the_exception_type(self):
        err = io.StringIO()
        try:
            raise ValueError("Invalid header value sk-ant-SECRETPART")
        except ValueError:
            with contextlib.redirect_stderr(err):
                meter._Server.handle_error(None, None, ("127.0.0.1", 1))
        self.assertIn("ValueError", err.getvalue())
        self.assertNotIn("SECRETPART", err.getvalue())


class CacheWrites(ProxyBase):
    """F7: the worst case covers cache writes and one hour writes are priced."""

    def test_the_worst_case_covers_every_token_written_to_a_one_hour_cache(self):
        rates = prices.lookup(prices.load(), "claude-haiku-4-5")
        size = 300_000
        tokens = -(-size // 3)
        one_hour = prices.tokens_cost(rates, {"cache_creation_input_tokens": tokens,
                                              prices.CACHE_1H_FIELD: tokens, "output_tokens": 100})
        five_minute = prices.tokens_cost(rates, {"cache_creation_input_tokens": tokens, "output_tokens": 100})
        self.assertGreaterEqual(prices.worst_case(rates, size, 100), one_hour)
        self.assertGreaterEqual(prices.worst_case(rates, size, 100), five_minute)

    def test_one_hour_cache_writes_cost_twice_the_input_price(self):
        rates = prices.lookup(prices.load(), "claude-haiku-4-5")
        written = {"cache_creation_input_tokens": 1000}
        self.assertEqual(prices.tokens_cost(rates, written), 1250)
        self.assertEqual(prices.tokens_cost(rates, {**written, prices.CACHE_1H_FIELD: 1000}), 2000)
        self.assertEqual(prices.tokens_cost(rates, {**written, prices.CACHE_1H_FIELD: 400}), 1250 + 300)
        self.assertEqual(prices.tokens_cost(rates, {**written, prices.CACHE_1H_FIELD: 9999}), 2000)

    def test_the_proxy_charges_one_hour_writes_from_a_plain_response(self):
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                 "cache_creation_input_tokens": 1000,
                 "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 1000}}
        self.start_proxy(lambda n: (200, "application/json", message_json(usage=usage)))
        post(self.url, self.body())
        self.assertEqual(self.spent(), 2000)

    def test_the_proxy_charges_one_hour_writes_from_a_stream(self):
        events = [
            {"type": "message_start", "message": {"usage": {
                "input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 1000,
                "cache_creation": {"ephemeral_1h_input_tokens": 1000}}}},
            {"type": "message_delta", "usage": {"output_tokens": 0}},
            {"type": "message_stop"},
        ]
        self.start_proxy(lambda n: (200, "text/event-stream", sse(events)))
        post(self.url, self.body(stream=True))
        self.assertEqual(self.spent(), 2000)
        self.assertEqual(self.meter.no_usage_calls, 0)


class ContractPath(ProxyBase):
    """F8: only docs/work/<name>.md is a contract, and a phase keeps its contract."""

    def test_only_docs_work_markdown_is_a_contract(self):
        repo, _ = make_repo(extra={"README.md": "Small tier\n"})
        (repo / "docs" / "other").mkdir()
        (repo / "docs" / "other" / "demo-contract.md").write_text("Small tier\n")
        (repo / "docs" / "work" / "sub").mkdir()
        (repo / "docs" / "work" / "sub" / "x.md").write_text("Small tier\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "more")
        sha = git(repo, "rev-parse", "HEAD")
        for bad in ("README.md", "docs/other/demo-contract.md", "docs/work/sub/x.md",
                    "./docs/work/demo-contract.md"):
            with self.subTest(bad), self.assertRaises(budget.Refusal):
                budget.read_contract(repo, sha, bad)
        self.assertEqual(budget.read_contract(repo, sha, CONTRACT)[0], "demo-contract")

    def test_a_phase_recorded_with_another_contract_path_is_refused(self):
        conn = self.new_ledger()
        ledger.start_run(conn, phase="demo-contract", contract_path="docs/other/demo-contract.md",
                         contract_sha="c" * 64, tier="Medium", budget_micro=300_000, plan_hash=fresh_hash(),
                         commit="b" * 40, tree="t" * 40, channel="text", kind="full", estimate_micro=1,
                         cases_total=3, smoke_hold_micro=0, now=self.now)
        with self.assertRaises(budget.Refusal):
            runner._check_tier(conn, "demo-contract", "Medium", CONTRACT)
        runner._check_tier(conn, "demo-contract", "Medium", "docs/other/demo-contract.md")


class RunCap(ProxyBase):
    """F4: a run stops at its approved amount, and a full run never uses the smoke hold."""

    def ok(self, n):
        return 200, "application/json", message_json()

    def test_the_run_stops_when_spent_plus_the_next_worst_case_passes_the_approved_amount(self):
        self.start_proxy(self.ok, approved_micro=1_000)
        statuses = [post(self.url, self.body(max_tokens=100))[0] for _ in range(4)]
        self.assertEqual(statuses, [200, 200, 200, 400])
        self.assertEqual(len(self.upstream.requests), 3)
        self.assertEqual(self.meter.stop_reason, "approved")
        self.assertLessEqual(self.spent(), 1_000)

    def test_a_full_run_cannot_use_the_smoke_hold(self):
        self.start_proxy(self.ok, smoke_hold_micro=299_900)
        status, _ = post(self.url, self.body(max_tokens=100))
        self.assertEqual(status, 400)
        self.assertEqual(self.meter.stop_reason, "budget")
        self.assertEqual(self.upstream.requests, [])

    def test_a_smoke_run_may_use_the_hold(self):
        self.start_proxy(self.ok, kind="smoke", smoke_hold_micro=299_900)
        status, _ = post(self.url, self.body(max_tokens=100))
        self.assertEqual(status, 200)

    def test_the_headroom_docstring_names_the_hold(self):
        self.assertIn("smoke hold is subtracted", ledger.headroom.__doc__)


SECOND = "docs/work/second-contract.md"


class MergedDeploy(Offline):
    """F10: a batched deploy is one approved run on the merged tree."""

    def setUp(self):
        super().setUp()
        self.repo, self.sha = make_repo(migrations=(1, 2, 5), extra={SECOND: "Large tier. Second.\n"})
        self.tree = budget.tree_of(self.repo, self.sha)
        self.conn = self.new_ledger()
        self.checkout = self.dir / "live" / "miles"
        subprocess.run(["git", "clone", "-q", str(self.repo), str(self.checkout)], check=True, capture_output=True)
        self.live_db = self.dir / "live.db"
        c = sqlite3.connect(self.live_db)
        c.execute("CREATE TABLE schema_version (version INTEGER)")
        c.execute("INSERT INTO schema_version VALUES (5)")
        c.commit()
        c.close()
        self.batch = budget.read_contracts(self.repo, self.sha, [CONTRACT, SECOND], True)[0]

    def passed_run(self, phase, tree=None):
        run = ledger.start_run(
            self.conn, phase=phase, contract_path=f"{CONTRACT},{SECOND}", contract_sha="c" * 64, tier="Large",
            budget_micro=500_000, plan_hash=fresh_hash(), commit=self.sha, tree=tree or self.tree,
            channel="text", kind="full", estimate_micro=1000, cases_total=3, smoke_hold_micro=0, now=self.now,
            covers=["demo-contract", "second-contract"])
        ledger.finish_run(self.conn, run, "finished", 3, 3, now=self.now)

    def smoke_plan(self, *contracts, merged=True):
        argv = ["--plan", "--smoke", "--commit", self.sha, "--repo", str(self.repo), "--state-dir", str(self.state),
                "--live-checkout", str(self.checkout), "--live-db", str(self.live_db)]
        for c in contracts:
            argv += ["--contract", c]
        return run_main(*argv, *(["--merged"] if merged else []))

    def test_the_phase_is_the_largest_tier_and_the_covered_phases_are_listed(self):
        phase, tier, paths, _, covers = budget.read_contracts(self.repo, self.sha, [SECOND, CONTRACT], True)
        self.assertEqual(tier, "Large")
        self.assertTrue(phase.startswith("batch-"))
        self.assertEqual(covers, ["demo-contract", "second-contract"])
        self.assertEqual(paths, f"{CONTRACT},{SECOND}")
        self.assertEqual(phase, self.batch)                          # the order given does not matter

    def test_several_contracts_need_merged(self):
        with self.assertRaises(budget.Refusal):
            budget.read_contracts(self.repo, self.sha, [CONTRACT, SECOND], False)

    def test_a_merged_plan_is_written_with_its_tier_and_cover(self):
        smoke = budget.read_smoke_ids()
        ids = smoke + real_ids(12, skip=smoke)                       # Large: 15 to 18 cases
        code, out, err = run_main("--plan", "--merged", "--contract", CONTRACT, "--contract", SECOND,
                                  "--commit", self.sha, "--repo", str(self.repo), "--state-dir", str(self.state),
                                  "--only", ",".join(ids), "--size-ok")
        self.assertEqual(code, 0, err)
        self.assertIn(f"phase {self.batch}", out)
        self.assertIn("Large tier", out)
        self.assertIn("demo-contract, second-contract", out)
        plan = budget.read_plan(out.split()[1], self.state / "plans")
        self.assertEqual((plan["merged"], plan["tier"], plan["budget_micro"]), (True, "Large", 500_000))

    def test_the_ledger_records_the_covered_phases(self):
        self.passed_run(self.batch)
        row = self.conn.execute("SELECT covers FROM runs").fetchone()
        self.assertEqual(row["covers"], "demo-contract,second-contract")

    def test_the_smoke_is_allowed_on_the_merged_tree_after_a_passed_merged_run(self):
        self.passed_run(self.batch)
        code, out, err = self.smoke_plan(CONTRACT, SECOND)
        self.assertEqual(code, 0, err)
        self.assertIn(f"phase {self.batch}", out)

    def test_the_smoke_is_refused_on_a_tree_tested_only_in_a_single_phase(self):
        self.passed_run("demo-contract")
        code, _, err = self.smoke_plan(CONTRACT, SECOND)             # the merged phase has no passed run
        self.assertEqual(code, 2)
        self.assertIn("deployed code differs", err)

    def test_a_merged_run_that_did_not_pass_does_not_allow_the_smoke(self):
        run = ledger.start_run(
            self.conn, phase=self.batch, contract_path=f"{CONTRACT},{SECOND}", contract_sha="c" * 64, tier="Large",
            budget_micro=500_000, plan_hash=fresh_hash(), commit=self.sha, tree=self.tree, channel="text",
            kind="full", estimate_micro=1000, cases_total=3, smoke_hold_micro=0, now=self.now)
        ledger.finish_run(self.conn, run, "finished", 3, 2, now=self.now)
        code, _, err = self.smoke_plan(CONTRACT, SECOND)
        self.assertEqual(code, 2)
        self.assertIn("deployed code differs", err)


class ProxyAuth(ProxyBase):
    """F16: only the run's own instance can use the proxy."""

    def ok(self, n):
        return 200, "application/json", message_json()

    def test_a_wrong_or_missing_key_is_refused_with_401_and_nothing_is_sent_or_charged(self):
        self.start_proxy(self.ok)
        wrong = "sk-ant-harness-" + "00" * 32
        for key in (wrong, FAKE_KEY, "sk-ant-harness-dummy", ""):
            with self.subTest(len(key)):
                status, body = post(self.url, self.body(), key=key)
                self.assertEqual(status, 401)
                self.assertNotIn(DUMMY.encode(), body)
                self.assertNotIn(key.encode() or b"\0", body)
        self.assertEqual(self.upstream.requests, [])
        self.assertEqual(self.spent(), 0)
        self.assertEqual(self.meter.stop_reason, "")
        self.assertEqual(post(self.url, self.body())[0], 200)             # the right key still works

    def test_the_proxy_prints_nothing_for_a_refused_key(self):
        self.start_proxy(self.ok)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            post(self.url, self.body(), key="sk-ant-harness-" + "11" * 32)
            post(self.url, self.body())
        self.assertNotIn("11" * 32, out.getvalue() + err.getvalue())
        self.assertNotIn(DUMMY, out.getvalue() + err.getvalue())

    def test_a_token_is_32_random_bytes_in_hex_and_new_each_time(self):
        a, b = meter.new_token(), meter.new_token()
        self.assertNotEqual(a, b)
        self.assertRegex(a, r"^sk-ant-harness-[0-9a-f]{64}$")

    def test_the_env_check_takes_only_the_new_shape(self):
        base = instance_allowlist.instance_env(self.dir, 1, "/l", "/t", "/c", "http://127.0.0.1:9", meter.new_token())
        instance_allowlist.check(base)
        for bad in ("sk-ant-harness-dummy", FAKE_KEY, "sk-ant-harness-" + "AB" * 32, "sk-ant-harness-" + "ab" * 31):
            with self.subTest(len(bad)), self.assertRaises(instance_allowlist.EnvError) as raised:
                instance_allowlist.check({**base, "ANTHROPIC_API_KEY": bad})
            self.assertNotIn(bad, str(raised.exception))
        with self.assertRaises(instance_allowlist.EnvError):
            instance_allowlist.check({**base, "OTHER_API_KEY": meter.new_token()})

    def test_the_instances_network_guard_allows_the_loopback_proxy_and_refuses_the_rest(self):
        self.start_proxy(self.ok)
        port = int(self.url.rsplit(":", 1)[1])
        code = (
            "import socket, sys\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})\n"
            "from acceptance import guards\n"
            "box = guards.Outbox()\n"
            "guards.install_network_guard(box)\n"
            f"socket.create_connection(('127.0.0.1', {port}), timeout=3).close()\n"
            "try:\n"
            "    socket.create_connection(('203.0.113.1', 9), timeout=1)\n"
            "except OSError:\n"
            "    print('outside refused')\n"
        )
        done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("outside refused", done.stdout)


class LiveCheckoutLocks(ProxyBase):
    """F9: git on the live checkout takes no optional locks."""

    def test_every_git_call_has_no_optional_locks_and_the_index_is_untouched(self):
        repo, _ = make_repo()
        calls = []
        real = subprocess.run

        def spy(args, **kw):
            calls.append((args, kw.get("env") or {}))
            return real(args, **kw)
        budget.subprocess.run = spy
        try:
            budget.live_checkout(repo)
        finally:
            budget.subprocess.run = real
        self.assertTrue(calls)
        for args, env in calls:
            self.assertIn("--no-optional-locks", args)
            self.assertEqual(env.get("GIT_OPTIONAL_LOCKS"), "0")
        index = repo / ".git" / "index"
        os.utime(repo / "src" / "database.py")                  # stale stat data: a plain status would rewrite the index
        before = (index.read_bytes(), index.stat().st_mtime_ns)
        budget.live_checkout(repo)
        self.assertEqual((index.read_bytes(), index.stat().st_mtime_ns), before)


if __name__ == "__main__":
    unittest.main()
