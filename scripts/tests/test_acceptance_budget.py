"""Tests for the harness budgets: the metering proxy, the ledger, phases, plans,
estimates, case lists, the smoke checks, isolation, the key and exit codes.

All offline. Every test runs with non-loopback sockets failing (see offline.py),
so a stray call breaks the test instead of spending money. Keys here are fakes.

    .venv/bin/python -m pytest -q scripts/tests/test_acceptance_budget.py
"""
import contextlib
import http.client
import io
import json
import logging
import os
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from acceptance import budget, instance_allowlist, ledger, meter, prices, runner, scenarios  # noqa: E402
from offline import NetworkUsedInTest, offline_sockets  # noqa: E402

FAKE_KEY = "sk-ant-FAKE-harness-key-0123456789abcdef"
DUMMY = "sk-ant-harness-" + "ab" * 32       # a fixed run token, in the shape meter.new_token() makes
CONTRACT = "docs/work/demo-contract.md"


_HASHES = iter(range(1, 10**9))


def fresh_hash():
    """A new 12 hex plan hash per call: a plan can only start one run."""
    return f"{next(_HASHES):012x}"


class Offline(unittest.TestCase):
    """Base class: no network, a scratch folder, and a ledger."""

    def setUp(self):
        stack = contextlib.ExitStack()
        stack.enter_context(offline_sockets())
        self.addCleanup(stack.close)
        self.dir = Path(tempfile.mkdtemp())
        os.chmod(self.dir, 0o700)
        self.state = self.dir / "state"
        self.ledger_path = self.state / "accept-ledger.db"
        self.now = 1_800_000_000.0

    def new_ledger(self):
        ledger.init(self.ledger_path)
        return ledger.connect(self.ledger_path)

    def start(self, conn, phase="demo", tier="Medium", estimate=100_000, kind="full", hold=0, pid=None,
              now=None, budget_micro=None):
        return ledger.start_run(
            conn, phase=phase, contract_path=f"docs/work/{phase}.md", contract_sha="c" * 64, tier=tier,
            budget_micro=budget_micro or budget.BUDGET_MICRO[tier], plan_hash=fresh_hash(), commit="b" * 40,
            tree="t" * 40, channel="text", kind=kind, estimate_micro=estimate, cases_total=3,
            smoke_hold_micro=hold, pid=pid, now=now or self.now)


def git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def make_repo(contract="Medium tier. Demo.\n", migrations=(1, 2, 5), extra=None):
    repo = Path(tempfile.mkdtemp())
    git(repo, "init", "-q")
    (repo / "docs" / "work").mkdir(parents=True)
    (repo / "docs" / "work" / "demo-contract.md").write_text(contract)
    (repo / "src").mkdir()
    lines = "".join(f"    ({v}, _migration_{v:03d}_x),\n" for v in migrations)
    (repo / "src" / "database.py").write_text(f"MIGRATIONS = [\n{lines}]\n")
    for name, text in (extra or {}).items():
        (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "c")
    return repo, git(repo, "rev-parse", "HEAD")


# ── a fake upstream API on loopback ──

class FakeUpstream:
    def __init__(self, responder):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                outer.requests.append({"headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
                status, ctype, data = responder(len(outer.requests))
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def message_json(model="claude-haiku-4-5", usage=None):
    usage = usage or {"input_tokens": 100, "output_tokens": 20,
                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    return json.dumps({"id": "msg_1", "type": "message", "model": model, "usage": usage}).encode()


def sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def post(url, body, key=DUMMY):
    request = urllib.request.Request(url + "/v1/messages", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "x-api-key": key,
                                              "authorization": "Bearer " + key, "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


class ProxyBase(Offline):
    def start_proxy(self, responder, budget_micro=300_000, estimate=100_000, kind="full", **meter_kw):
        self.conn = self.new_ledger()
        self.run_id = self.start(self.conn, estimate=estimate, kind=kind)
        self.upstream = FakeUpstream(responder)
        self.addCleanup(self.upstream.close)
        self.run_conn = ledger.connect(self.ledger_path, threads=True)
        self.meter = meter.Meter(FAKE_KEY, self.run_conn, self.run_id, budget_micro, upstream=self.upstream.url,
                                **{"token": DUMMY, **meter_kw})
        self.addCleanup(self.meter.stop)
        self.url = self.meter.start()
        return self.meter

    def body(self, model="claude-haiku-4-5", max_tokens=100, **more):
        return {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": "hi"}], **more}

    def spent(self):
        return ledger.run_row(self.conn, self.run_id)["spent_micro"]


class Proxy(ProxyBase):
    def test_the_network_really_fails_in_these_tests(self):
        with self.assertRaises(NetworkUsedInTest):
            socket.create_connection(("203.0.113.9", 80), timeout=1)

    def test_a_call_over_the_cap_is_refused_before_forwarding(self):
        self.start_proxy(lambda n: (200, "application/json", message_json()), budget_micro=300_000)
        status, body = post(self.url, self.body(max_tokens=200_000))      # worst case $1.00 at the output price
        self.assertEqual(status, 400)
        self.assertEqual(self.upstream.requests, [])
        self.assertEqual(self.meter.stop_reason, "budget")
        self.assertEqual(self.spent(), 0)

    def test_the_cap_counts_what_other_runs_hold_and_what_this_one_spent(self):
        self.start_proxy(lambda n: (200, "application/json", message_json()), budget_micro=300_000, estimate=10_000)
        other = self.start(self.conn, estimate=250_000, pid=os.getpid())   # a second open run's reservation
        self.assertTrue(other)
        status, _ = post(self.url, self.body(max_tokens=10_000))           # worst case about $0.05 > $0.04 left
        self.assertEqual(status, 400)
        self.assertEqual(self.meter.stop_reason, "budget")

    def test_an_unknown_model_is_refused_and_stops_the_run(self):
        self.start_proxy(lambda n: (200, "application/json", message_json()))
        status, body = post(self.url, self.body(model="claude-mystery-9"))
        self.assertEqual(status, 400)
        self.assertEqual(self.upstream.requests, [])
        self.assertEqual(self.meter.stop_reason, "model")
        self.assertNotIn(FAKE_KEY.encode(), body)

    def test_a_missing_max_tokens_is_refused_without_stopping_the_run(self):
        self.start_proxy(lambda n: (200, "application/json", message_json()))
        status, _ = post(self.url, {"model": "claude-haiku-4-5", "messages": []})
        self.assertEqual(status, 400)
        self.assertEqual(self.upstream.requests, [])
        self.assertEqual(self.meter.stop_reason, "")

    def test_a_plain_response_is_charged_its_real_usage_with_cache_tokens(self):
        usage = {"input_tokens": 1000, "output_tokens": 50, "cache_read_input_tokens": 2000,
                 "cache_creation_input_tokens": 400}
        self.start_proxy(lambda n: (200, "application/json", message_json(usage=usage)))
        status, _ = post(self.url, self.body())
        self.assertEqual(status, 200)
        self.assertEqual(self.spent(), 1950)       # 1000*1 + 50*5 + 2000*0.1 + 400*1.25 microdollars
        self.assertEqual(self.meter.no_usage_calls, 0)
        self.assertEqual(self.meter.models["claude-haiku-4-5"]["cache_read_input_tokens"], 2000)

    def test_streaming_usage_is_counted(self):
        events = [
            {"type": "message_start", "message": {"id": "m", "model": "claude-haiku-4-5", "usage": {
                "input_tokens": 1000, "output_tokens": 1, "cache_read_input_tokens": 2000,
                "cache_creation_input_tokens": 400}}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 50}},
            {"type": "message_stop"},
        ]
        self.start_proxy(lambda n: (200, "text/event-stream", sse(events)))
        status, body = post(self.url, self.body(stream=True))
        self.assertEqual(status, 200)
        self.assertIn(b"message_stop", body)       # the stream reached the instance untouched
        self.assertEqual(self.spent(), 1950)
        self.assertEqual(self.meter.no_usage_calls, 0)

    def test_an_error_without_usage_is_charged_the_worst_case_and_noted(self):
        self.start_proxy(lambda n: (529, "application/json", b'{"type":"error"}'))
        status, _ = post(self.url, self.body(max_tokens=100))
        self.assertEqual(status, 529)
        raw = json.dumps(self.body(max_tokens=100)).encode()
        rates = prices.lookup(prices.load(), "claude-haiku-4-5")
        self.assertEqual(self.spent(), prices.worst_case(rates, len(raw), 100))
        self.assertGreater(self.spent(), 500)
        self.assertEqual(self.meter.no_usage_calls, 1)
        row = self.conn.execute("SELECT had_usage FROM calls").fetchone()
        self.assertEqual(row[0], 0)

    def test_a_stream_cut_short_is_charged_the_worst_case(self):
        events = [{"type": "message_start", "message": {"usage": {"input_tokens": 5, "output_tokens": 1}}}]
        self.start_proxy(lambda n: (200, "text/event-stream", sse(events)))     # no message_stop
        post(self.url, self.body(stream=True))
        self.assertEqual(self.meter.no_usage_calls, 1)

    def test_an_unreachable_upstream_is_charged_the_worst_case(self):
        self.start_proxy(lambda n: (200, "application/json", message_json()))
        self.upstream.close()
        status, _ = post(self.url, self.body())
        self.assertEqual(status, 502)
        self.assertEqual(self.meter.no_usage_calls, 1)

    def test_the_dummy_key_is_replaced_and_never_forwarded(self):
        self.start_proxy(lambda n: (200, "application/json", message_json()))
        post(self.url, self.body())
        sent = self.upstream.requests[0]["headers"]
        self.assertEqual(sent["x-api-key"], FAKE_KEY)
        self.assertNotIn("authorization", sent)
        self.assertNotIn(DUMMY, json.dumps(sent))

    def test_retries_are_each_counted(self):
        self.start_proxy(lambda n: (529 if n == 1 else 200, "application/json",
                                    b"{}" if n == 1 else message_json()))
        post(self.url, self.body())
        post(self.url, self.body())
        self.assertEqual(self.meter.calls, 2)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0], 2)

    def test_only_the_messages_route_is_passed(self):
        self.start_proxy(lambda n: (200, "application/json", message_json()))
        request = urllib.request.Request(self.url + "/v1/other", data=b"{}", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(request, timeout=5)
        self.assertEqual(raised.exception.code, 404)
        self.assertEqual(self.upstream.requests, [])

    def test_concurrent_calls_cannot_both_use_the_last_of_the_budget(self):
        gate = threading.Event()

        def slow(n):
            gate.wait(5)
            return 200, "application/json", message_json()
        self.start_proxy(slow, budget_micro=300_000, estimate=10_000)
        self.start(self.conn, estimate=270_000)             # leaves $0.02 for this run
        results = []
        calls = [threading.Thread(target=lambda: results.append(post(self.url, self.body(max_tokens=3000))[0]))
                 for _ in range(2)]                          # worst case about $0.0152 each
        calls[0].start()
        time.sleep(0.3)
        calls[1].start()
        time.sleep(0.3)
        gate.set()
        for t in calls:
            t.join(10)
        self.assertEqual(sorted(results), [200, 400])


class Key(Offline):
    def key_file(self, text=FAKE_KEY + "\n", mode=0o600, folder_mode=0o700):
        folder = self.dir / "cfg"
        folder.mkdir(exist_ok=True)
        os.chmod(folder, folder_mode)
        path = folder / "accept.key"
        path.write_text(text)
        os.chmod(path, mode)
        return path

    def test_a_good_key_file_loads(self):
        self.assertEqual(budget.load_key(self.key_file()), FAKE_KEY)

    def test_every_bad_key_file_is_refused_without_showing_the_key(self):
        cases = {
            "missing": lambda: self.dir / "nope.key",
            "empty": lambda: self.key_file(text="\n"),
            "mode": lambda: self.key_file(mode=0o644),
            "prefix": lambda: self.key_file(text="not-a-key-0123456789\n"),
            "folder": lambda: self.key_file(folder_mode=0o755),
        }
        for name, make in cases.items():
            with self.subTest(name):
                path = make()
                with self.assertRaises(budget.Refusal) as raised:
                    budget.load_key(path)
                self.assertNotIn(FAKE_KEY, str(raised.exception))

    def test_a_symlinked_key_file_is_refused(self):
        real = self.key_file()
        link = real.parent / "link.key"
        link.symlink_to(real)
        with self.assertRaises(budget.Refusal):
            budget.load_key(link)


class Ledger(Offline):
    def test_init_once_and_a_missing_ledger_refuses(self):
        with self.assertRaises(ledger.LedgerError):
            ledger.connect(self.ledger_path)                  # never treated as empty
        ledger.init(self.ledger_path)
        self.assertEqual(stat.S_IMODE(self.ledger_path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.state.stat().st_mode), 0o700)
        with self.assertRaises(ledger.LedgerError):
            ledger.init(self.ledger_path)                     # once
        ledger.connect(self.ledger_path).close()

    def test_a_bad_schema_or_a_file_that_is_not_a_database_refuses(self):
        self.state.mkdir(parents=True)
        sqlite3.connect(self.ledger_path).executescript("CREATE TABLE phases (x)")
        with self.assertRaises(ledger.LedgerError):
            ledger.connect(self.ledger_path)
        self.ledger_path.write_bytes(b"not sqlite at all" * 20)
        with self.assertRaises(ledger.LedgerError):
            ledger.connect(self.ledger_path)

    def test_a_locked_ledger_refuses_a_write(self):
        conn = self.new_ledger()
        other = sqlite3.connect(self.ledger_path, isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        short = ledger.connect(self.ledger_path)
        short.execute("PRAGMA busy_timeout = 100")
        with self.assertRaises(ledger.LedgerError):
            self.start(short)
        other.execute("ROLLBACK")
        self.assertTrue(self.start(conn))

    def test_a_concurrent_second_run_sees_the_first_ones_reservation(self):
        conn = self.new_ledger()
        self.start(conn, estimate=200_000)
        second = ledger.connect(self.ledger_path)
        with self.assertRaises(ledger.Refused):
            self.start(second, estimate=200_000)             # $0.40 > $0.30
        self.assertTrue(self.start(second, estimate=100_000))

    def test_a_crashed_run_counts_the_larger_of_estimate_and_spent(self):
        conn = self.new_ledger()
        run = self.start(conn, estimate=100_000, pid=2_000_000_000)          # no such process
        ledger.add_call(conn, run, "claude-haiku-4-5", 30_000, True, now=self.now)
        ledger.sweep_crashed(conn, self.now)
        self.assertEqual(ledger.run_row(conn, run)["state"], "crashed")
        self.assertEqual(ledger.phase_counted(conn, "demo"), 100_000)       # estimate is larger
        ledger.add_call(conn, run, "claude-haiku-4-5", 90_000, True, now=self.now)
        self.assertEqual(ledger.phase_counted(conn, "demo"), 120_000)       # spent is larger

    def test_a_live_open_run_is_not_marked_crashed(self):
        conn = self.new_ledger()
        run = self.start(conn, pid=os.getpid())
        ledger.sweep_crashed(conn, self.now)
        self.assertEqual(ledger.run_row(conn, run)["state"], "open")

    def test_microdollar_sums_are_exact_integers(self):
        conn = self.new_ledger()
        run = self.start(conn)
        for cost in (1, 2, 3, 999_997):
            ledger.add_call(conn, run, "claude-haiku-4-5", cost, True, now=self.now)
        self.assertEqual(ledger.run_row(conn, run)["spent_micro"], 1_000_003)
        ledger.finish_run(conn, run, "finished", 3, 3, now=self.now)
        self.assertEqual(ledger.phase_counted(conn, "demo"), 1_000_003)
        self.assertIsInstance(ledger.phase_counted(conn, "demo"), int)

    def test_a_missing_price_never_means_a_zero_cost(self):
        self.assertIsNone(prices.lookup(prices.load(), "claude-mystery-9"))
        self.assertIsNotNone(prices.lookup(prices.load(), "claude-haiku-4-5-20251001"))
        self.assertIsNotNone(prices.lookup(prices.load(), "claude-sonnet-4-5"))


class Phases(Offline):
    def test_the_tier_comes_from_the_contracts_first_ten_lines(self):
        for text, tier in (("Small tier.\n", "Small"), ("# T\n\nMedium tier. x\n", "Medium"),
                           ("Large tier\n", "Large")):
            repo, sha = make_repo(contract=text)
            phase, got, csha, rel = budget.read_contract(repo, sha, CONTRACT)
            self.assertEqual((phase, got, rel), ("demo-contract", tier, CONTRACT))
            self.assertEqual(len(csha), 64)

    def test_an_unreadable_tier_or_contract_is_refused(self):
        repo, sha = make_repo(contract="No tier here.\n")
        with self.assertRaises(budget.Refusal):
            budget.read_contract(repo, sha, CONTRACT)
        repo, sha = make_repo(contract="Small tier.\n" + "x\n" * 12 + "Large tier\n")   # beyond line 10: ignored
        self.assertEqual(budget.read_contract(repo, sha, CONTRACT)[1], "Small")
        repo, sha = make_repo(contract="Small tier and Large tier\n")
        with self.assertRaises(budget.Refusal):
            budget.read_contract(repo, sha, CONTRACT)
        for bad in ("docs/work/missing.md", "/etc/passwd.md", "../x.md", "docs/work/demo-contract.txt"):
            with self.subTest(bad), self.assertRaises(budget.Refusal):
                budget.read_contract(repo, sha, bad)

    def test_budgets_are_fixed_by_tier(self):
        self.assertEqual(budget.BUDGET_MICRO, {"Small": 300_000, "Medium": 300_000, "Large": 500_000})

    def test_a_tier_mismatch_for_the_same_phase_refuses(self):
        conn = self.new_ledger()
        self.start(conn, tier="Medium")
        with self.assertRaises(ledger.Refused):
            self.start(conn, tier="Large")

    def test_the_first_run_records_the_contract_and_the_budget_is_fixed(self):
        conn = self.new_ledger()
        self.start(conn, tier="Large", budget_micro=500_000)
        row = ledger.phase_row(conn, "demo")
        self.assertEqual((row["tier"], row["budget_micro"], row["contract_sha"]), ("Large", 500_000, "c" * 64))

    def test_a_run_over_the_phase_budget_is_refused(self):
        conn = self.new_ledger()
        self.start(conn, estimate=250_000)
        with self.assertRaises(ledger.Refused):
            self.start(conn, estimate=60_000)

    def test_the_weekly_cap_counts_every_phase_in_a_rolling_seven_days(self):
        conn = self.new_ledger()
        for i in range(6):
            self.start(conn, phase=f"p{i}", estimate=300_000, now=self.now)     # $1.80 across six phases
        with self.assertRaises(ledger.Refused) as raised:
            self.start(conn, phase="p7", estimate=300_000, now=self.now)       # $2.10 > $2.00
        self.assertIn("week", str(raised.exception))
        later = self.now + 7 * 24 * 3600 + 10                                   # the old runs have rolled off
        self.assertTrue(self.start(conn, phase="p7", estimate=300_000, now=later))

    def test_the_smoke_hold_is_kept_back_until_the_smoke_has_run(self):
        conn = self.new_ledger()
        with self.assertRaises(ledger.Refused):
            self.start(conn, estimate=250_000, hold=60_000)          # $0.31 with the hold
        smoke = self.start(conn, kind="smoke", estimate=60_000, hold=60_000)
        ledger.finish_run(conn, smoke, "finished", 3, 3, now=self.now)
        self.assertTrue(self.start(conn, estimate=240_000, hold=60_000))   # released


class Estimate(Offline):
    def cases(self, turns, channel="text", known=""):
        sc = scenarios.Scenario("s", [channel], "", [], [], [scenarios.Turn(say="x") for _ in range(turns)],
                                known_limit=known)
        return [scenarios.Case(sc, channel)]

    def test_the_defaults_are_two_point_three_and_three_point_two_calls_a_turn(self):
        per, total = budget.estimate(self.cases(10), budget.DEFAULT_CALL_MICRO, False)
        self.assertEqual(per["s/text"], 10 * 2.3 * 7500)
        self.assertEqual(total, 180_000)                                        # rounded up to the cent
        per, _ = budget.estimate(self.cases(10, "voice"), budget.DEFAULT_CALL_MICRO, False)
        self.assertEqual(per["s/voice"], 10 * 3.2 * 7500)

    def test_a_route_call_turn_calls_no_model(self):
        sc = scenarios.Scenario("s", ["text"], "", [], [], [scenarios.Turn(call={"as": "user"})])
        self.assertEqual(budget.estimate([scenarios.Case(sc, "text")], 7500, False), ({"s/text": 0}, 0))

    def test_the_total_rounds_up_to_the_cent(self):
        _, total = budget.estimate(self.cases(1), 7500, False)                   # 17,250 -> $0.02
        self.assertEqual(total, 20_000)

    def test_a_rerun_doubles_the_estimate_except_for_a_known_limit(self):
        base, _ = budget.estimate(self.cases(4), 7500, False)
        twice, _ = budget.estimate(self.cases(4), 7500, True)
        self.assertEqual(twice["s/text"], 2 * base["s/text"])
        limit, _ = budget.estimate(self.cases(4, known="gap"), 7500, True)
        self.assertEqual(limit["s/text"], base["s/text"])

    def test_the_percentile_takes_over_after_ten_finished_runs(self):
        conn = self.new_ledger()
        for i in range(9):
            run = self.start(conn, phase=f"p{i}", estimate=1000)
            ledger.add_call(conn, run, "claude-haiku-4-5", 4000, True, now=self.now)
            ledger.finish_run(conn, run, "finished", 3, 3, now=self.now + i)
        self.assertEqual(budget.per_call_micro(conn), 7500)                      # nine runs: still the default
        run = self.start(conn, phase="p9", estimate=1000)
        for cost in range(1000, 11_000, 1000):                                    # ten more calls, 1000..10000
            ledger.add_call(conn, run, "claude-haiku-4-5", cost, True, now=self.now)
        ledger.finish_run(conn, run, "finished", 3, 3, now=self.now + 20)
        costs = [4000] * 9 + list(range(1000, 11_000, 1000))
        self.assertEqual(budget.per_call_micro(conn), budget.percentile90(costs))
        self.assertNotEqual(budget.per_call_micro(conn), 7500)

    def test_the_percentile_is_nearest_rank(self):
        self.assertEqual(budget.percentile90(list(range(1, 11))), 9)
        self.assertEqual(budget.percentile90([5]), 5)

    def test_the_smoke_hold_is_the_smoke_cases_estimate(self):
        loaded = scenarios.load_all(scenarios.default_files())
        hold = budget.estimate(budget.smoke_cases(loaded, "text"), 7500, False)[1]
        self.assertGreater(hold, 0)
        self.assertEqual(hold % budget.CENT, 0)


def real_ids(count, skip=()):
    """Ids of real, non known-limit, single-turn text scenarios (not in skip), for
    building lists that fit a Medium phase's estimate."""
    out = []
    for s in scenarios.load_all(scenarios.default_files()):
        if (not s.known_limit and s.id not in skip and "text" in s.channels
                and len(s.turns) == 1 and "voice" in s.channels):
            out.append(s.id)
        if len(out) == count:
            return out
    raise AssertionError("not enough scenarios")


class CaseList(Offline):
    def setUp(self):
        super().setUp()
        self.loaded = scenarios.load_all(scenarios.default_files())
        self.smoke = budget.read_smoke_ids()

    def choose(self, ids, channel="text", tier="Medium", **kw):
        return budget.choose_cases(",".join(ids), None, self.loaded, channel, tier,
                                   include_known_limits=kw.pop("limits", False), size_ok=kw.pop("size_ok", False))

    def ten(self):
        return self.smoke + real_ids(7, skip=self.smoke)

    def test_smoke_txt_names_exactly_three_existing_ids(self):
        self.assertEqual(len(self.smoke), 3)
        have = {s.id for s in self.loaded}
        self.assertTrue(set(self.smoke) <= have)

    def test_a_smoke_file_with_another_count_is_refused(self):
        for text in ("a\nb\n", "a\nb\nc\nd\n", "a\na\nb\n", ""):
            path = self.dir / "smoke.txt"
            path.write_text(text)
            with self.subTest(text), self.assertRaises(budget.Refusal):
                budget.read_smoke_ids(path)
        with self.assertRaises(budget.Refusal):
            budget.read_smoke_ids(self.dir / "missing.txt")

    def test_a_good_list_of_ten_is_accepted(self):
        self.assertEqual(len(self.choose(self.ten())), 10)

    def test_no_list_and_both_list_options_are_refused(self):
        with self.assertRaises(budget.Refusal):
            budget.choose_cases(None, None, self.loaded, "text", "Medium", include_known_limits=False, size_ok=False)
        with self.assertRaises(budget.Refusal):
            budget.choose_cases("a", "f", self.loaded, "text", "Medium", include_known_limits=False, size_ok=False)

    def test_unknown_and_duplicate_ids_are_refused(self):
        with self.assertRaises(budget.Refusal) as raised:
            self.choose(self.ten()[:-1] + ["no-such-scenario"])
        self.assertIn("unknown", str(raised.exception))
        with self.assertRaises(budget.Refusal) as raised:
            self.choose(self.ten() + [self.ten()[4]])
        self.assertIn("duplicate", str(raised.exception))

    def test_a_known_limit_id_needs_the_flag(self):
        limit = next(s.id for s in self.loaded if s.known_limit)
        ids = self.smoke + real_ids(6, skip=self.smoke) + [limit]
        with self.assertRaises(budget.Refusal) as raised:
            self.choose(ids)
        self.assertIn("known limit", str(raised.exception))
        self.assertEqual(len(self.choose(ids, limits=True)), 10)

    def test_the_three_smoke_cases_must_be_in_every_list(self):
        ids = [i for i in self.ten() if i != self.smoke[0]] + real_ids(8, skip=self.ten())[-1:]
        with self.assertRaises(budget.Refusal) as raised:
            self.choose(ids, size_ok=True)                # --size-ok does not waive the smoke rule
        self.assertIn(self.smoke[0], str(raised.exception))

    def test_sizes_by_tier(self):
        nine = self.smoke + real_ids(6, skip=self.smoke)
        thirteen = self.smoke + real_ids(10, skip=self.smoke)
        for ids in (nine, thirteen):
            with self.subTest(len(ids)), self.assertRaises(budget.Refusal):
                self.choose(ids)
            self.assertEqual(len(self.choose(ids, size_ok=True)), len(ids))
        fifteen = self.smoke + real_ids(12, skip=self.smoke)
        self.assertEqual(len(self.choose(fifteen, tier="Large")), 15)
        with self.assertRaises(budget.Refusal):
            self.choose(fifteen, tier="Medium")
        with self.assertRaises(budget.Refusal):
            self.choose(self.ten(), tier="Large")

    def test_both_channels_count_each_case_twice(self):
        six = self.smoke + real_ids(3, skip=self.smoke)
        with self.assertRaises(budget.Refusal):
            self.choose(six, channel="text")                          # 6 cases: too few
        both = self.choose(six, channel="both")
        self.assertGreaterEqual(len(both), 10 if all(len(s.channels) == 2 for s in self.loaded
                                                     if s.id in six) else 6)

    def test_the_cases_file_is_read_and_comments_are_skipped(self):
        path = self.dir / "list.txt"
        path.write_text("# my list\n" + "\n".join(f"{i}  # why" for i in self.ten()) + "\n")
        got = budget.choose_cases(None, path, self.loaded, "text", "Medium", include_known_limits=False,
                                  size_ok=False)
        self.assertEqual(len(got), 10)


def run_main(*argv):
    """runner.main with the output captured. The CLI has no --state-dir (it
    would let anyone reset the budgets), so a --state-dir pair given here is
    applied by patching budget.STATE_DIR for the call."""
    argv, state = list(argv), budget.STATE_DIR
    if "--state-dir" in argv:
        i = argv.index("--state-dir")
        state = Path(argv[i + 1])
        del argv[i:i + 2]
    out, err = io.StringIO(), io.StringIO()
    saved, budget.STATE_DIR = budget.STATE_DIR, state
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = runner.main(argv)
    finally:
        budget.STATE_DIR = saved
    return code, out.getvalue(), err.getvalue()


class Plans(Offline):
    def setUp(self):
        super().setUp()
        self.repo, self.sha = make_repo()
        self.smoke = budget.read_smoke_ids()
        self.ids = self.smoke + real_ids(7, skip=self.smoke)
        run_main("--ledger-init", "--state-dir", str(self.state))

    def plan(self, ids=None, *extra):
        return run_main("--plan", "--contract", CONTRACT, "--commit", self.sha, "--repo", str(self.repo),
                        "--state-dir", str(self.state), "--only", ",".join(ids or self.ids), *extra)

    def test_plan_writes_a_plan_and_starts_nothing(self):
        started = []
        saved = runner.Workspace, runner.extract_commit, meter.Meter.start
        runner.Workspace = lambda *a: started.append("workspace")
        runner.extract_commit = lambda *a: started.append("extract")
        meter.Meter.start = lambda *a: started.append("proxy")
        try:
            code, out, err = self.plan()
        finally:
            runner.Workspace, runner.extract_commit, meter.Meter.start = saved
        self.assertEqual(code, 0, err)
        self.assertEqual(started, [])
        h = out.split()[1]
        self.assertTrue((self.state / "plans" / f"{h}.json").exists())
        self.assertEqual(stat.S_IMODE((self.state / "plans" / f"{h}.json").stat().st_mode), 0o600)
        for text in ("estimate $", "held back for the smoke", "1 model turn(s)", "--run-plan " + h):
            self.assertIn(text, out)
        self.assertEqual(ledger.connect(self.ledger_path).execute("SELECT COUNT(*) FROM runs").fetchone()[0], 0)

    def test_the_plan_prints_the_estimate_and_the_approve_up_to_amount_apart(self):
        _, out, _ = self.plan()
        plan = budget.read_plan(out.split()[1], self.state / "plans")
        self.assertEqual(plan["approve_micro"], plan["estimate_micro"] + budget.margin_micro())
        self.assertGreater(budget.margin_micro(), 0)
        self.assertIn(f"estimate {runner.micro_text(plan['estimate_micro'])} at list prices", out)
        self.assertIn(f"approve up to {runner.micro_text(plan['approve_micro'])}", out)

    def test_the_margin_covers_one_worst_case_call_at_the_largest_max_tokens(self):
        worst = max(prices.worst_case(r, budget.MARGIN_REQUEST_BYTES, budget.LARGEST_MAX_TOKENS)
                    for r in prices.load().values())
        self.assertGreaterEqual(budget.margin_micro(), worst)
        self.assertLess(budget.margin_micro(), worst + budget.CENT)

    def test_the_margin_keeps_up_with_the_largest_max_tokens_in_the_app(self):
        import re
        largest = 0
        for path in (REPO / "src").glob("*.py"):
            for value in re.findall(r"\bmax_tokens\s*=\s*(\d[\d_]*)", path.read_text()):
                largest = max(largest, int(value.replace("_", "")))
            for value in re.findall(r"^[A-Z_]*MAX_TOKENS\s*=\s*(\d[\d_]*)", path.read_text(), re.M):
                largest = max(largest, int(value.replace("_", "")))
        self.assertLessEqual(largest, budget.LARGEST_MAX_TOKENS)

    def test_an_exactly_estimated_run_is_not_stopped_before_its_last_call(self):
        # The old cap was the estimate: a run that spent it exactly was refused on
        # its last call, because the call is admitted by its worst case.
        worst = prices.worst_case(prices.load()["claude-sonnet-4-5"], budget.MARGIN_REQUEST_BYTES, budget.LARGEST_MAX_TOKENS)
        estimate = 100_000
        cap = budget.approve_up_to(estimate)
        self.assertGreater(estimate + worst, estimate)             # the old cap would refuse
        self.assertLessEqual(estimate + worst, cap)                # the new one admits it

    def test_a_plan_that_does_not_fit_with_the_margin_is_refused(self):
        saved = budget.BUDGET_MICRO["Medium"]
        conn = ledger.connect(self.ledger_path)
        budget.BUDGET_MICRO["Medium"] = 10_000
        try:
            code, _, err = self.plan()
        finally:
            budget.BUDGET_MICRO["Medium"] = saved
        self.assertEqual(code, 2)
        self.assertIn("approve up to", err)

    def test_the_hash_changes_when_any_part_of_the_plan_changes(self):
        _, out, _ = self.plan()
        base = budget.read_plan(out.split()[1], self.state / "plans")
        hashes = {budget.plan_hash(base)}
        changes = {"commit": "f" * 40, "tree": "e" * 40, "channel": "voice", "cases": base["cases"][:-1],
                   "contract_sha": "d" * 64, "scenario_files": {"x.toml": "0" * 64}, "estimate_micro": 1,
                   "rerun_failures": True, "smoke_hold_micro": 1, "phase": "other", "tier": "Large"}
        for key, value in changes.items():
            with self.subTest(key):
                changed = {**base, key: value}
                self.assertNotIn(budget.plan_hash(changed), hashes)
                hashes.add(budget.plan_hash(changed))

    def test_a_changed_plan_file_or_a_wrong_hash_refuses(self):
        _, out, _ = self.plan()
        h = out.split()[1]
        path = self.state / "plans" / f"{h}.json"
        data = json.loads(path.read_text())
        data["plan"]["estimate_micro"] = 1
        path.write_text(json.dumps(data))
        for given in (h, "0" * 12, "nothex", ""):
            with self.subTest(given), self.assertRaises(budget.Refusal):
                budget.read_plan(given, self.state / "plans")
        code, _, err = run_main("--run-plan", h, "--state-dir", str(self.state), "--repo", str(self.repo))
        self.assertEqual(code, 2)
        self.assertIn("changed", err)

    def test_run_plan_refuses_when_the_scenarios_the_contract_or_the_commit_changed(self):
        _, out, _ = self.plan()
        h = out.split()[1]
        plan = budget.read_plan(h, self.state / "plans")
        plan["scenario_files"] = {k: "0" * 64 for k in plan["scenario_files"]}      # a scenario file differs
        budget.write_plan(plan, self.state / "plans")
        changed = budget.plan_hash(plan)
        code, _, err = run_main("--run-plan", changed, "--state-dir", str(self.state), "--repo", str(self.repo))
        self.assertEqual((code, "scenario file differs" in err), (2, True))
        # the contract file changes in a later commit: the plan's commit still reads the old one, but a
        # plan for a different contract sha is refused
        plan = budget.read_plan(h, self.state / "plans")
        plan["contract_sha"] = "0" * 64
        budget.write_plan(plan, self.state / "plans")
        code, _, err = run_main("--run-plan", budget.plan_hash(plan), "--state-dir", str(self.state),
                                "--repo", str(self.repo))
        self.assertEqual((code, "contract differs" in err), (2, True))
        code, _, err = run_main("--run-plan", h, "--state-dir", str(self.state), "--repo", str(self.repo),
                                "--commit", "HEAD~0", "--channel", "voice")
        self.assertEqual((code, "channel differs" in err), (2, True))

    def test_a_plan_over_the_phase_budget_is_refused(self):
        conn = ledger.connect(self.ledger_path)
        self.start_in(conn, estimate=290_000)
        code, _, err = self.plan()
        self.assertEqual(code, 2)
        self.assertIn("left in phase", err)

    def start_in(self, conn, estimate):
        ledger.start_run(conn, phase="demo-contract", contract_path=CONTRACT, contract_sha="c" * 64, tier="Medium",
                         budget_micro=300_000, plan_hash=fresh_hash(), commit="b" * 40, tree="t" * 40,
                         channel="text", kind="full", estimate_micro=estimate, cases_total=3,
                         smoke_hold_micro=0, now=time.time())

    def test_a_tier_that_disagrees_with_the_phase_is_refused_at_plan_time(self):
        conn = ledger.connect(self.ledger_path)
        ledger.start_run(conn, phase="demo-contract", contract_path=CONTRACT, contract_sha="c" * 64, tier="Large",
                         budget_micro=500_000, plan_hash=fresh_hash(), commit="b" * 40, tree="t" * 40,
                         channel="text", kind="full", estimate_micro=1000, cases_total=3,
                         smoke_hold_micro=0, now=time.time())
        code, _, err = self.plan()
        self.assertEqual(code, 2)
        self.assertIn("tier", err)

    def test_every_plan_refusal_exits_2(self):
        for argv in (("--plan", "--commit", self.sha), ("--plan", "--contract", CONTRACT),
                     ("--run-plan", "0" * 12)):
            with self.subTest(argv):
                self.assertEqual(run_main(*argv, "--state-dir", str(self.state), "--repo", str(self.repo))[0], 2)
        self.assertEqual(self.plan(self.ids[:-1])[0], 2)                           # size and smoke rules
        self.assertEqual(run_main("--commit", self.sha)[0], 2)                      # a run needs a plan
        no_ledger = self.dir / "elsewhere"
        self.assertEqual(run_main("--plan", "--contract", CONTRACT, "--commit", self.sha, "--only", "x",
                                  "--repo", str(self.repo), "--state-dir", str(no_ledger))[0], 2)

    def test_ledger_report_calls_no_model_and_lists_phases(self):
        conn = ledger.connect(self.ledger_path)
        self.start_in(conn, estimate=100_000)
        code, out, _ = run_main("--ledger", "--state-dir", str(self.state))
        self.assertEqual(code, 0)
        self.assertIn("phase demo-contract (Medium)", out)
        self.assertIn("week: $0.100 of $2.000", out)


class Smoke(Offline):
    def setUp(self):
        super().setUp()
        self.repo, self.sha = make_repo(migrations=(1, 2, 5))
        self.tree = budget.tree_of(self.repo, self.sha)
        self.conn = self.new_ledger()
        self.live = Path(tempfile.mkdtemp())
        subprocess.run(["git", "clone", "-q", str(self.repo), str(self.live / "miles")], check=True,
                       capture_output=True)
        self.checkout = self.live / "miles"

    def passed_run(self, tree=None, commit=None, passed=3):
        run = ledger.start_run(
            self.conn, phase="demo-contract", contract_path=CONTRACT, contract_sha="c" * 64, tier="Medium",
            budget_micro=300_000, plan_hash=fresh_hash(), commit=commit or self.sha, tree=tree or self.tree,
            channel="text", kind="full", estimate_micro=1000, cases_total=3, smoke_hold_micro=0, now=self.now)
        ledger.finish_run(self.conn, run, "finished", 3, passed, now=self.now)
        return run

    def allowed(self, schema=5):
        _, live_tree = budget.live_checkout(self.checkout)
        return budget.check_smoke_allowed(self.conn, "demo-contract", self.repo, live_tree, schema)

    def test_same_tree_clean_and_schema_equal_is_allowed(self):
        run = self.passed_run()
        self.assertEqual(self.allowed()["id"], run)

    def test_a_dirty_checkout_is_refused(self):
        self.passed_run()
        (self.checkout / "stray.txt").write_text("x")
        with self.assertRaises(budget.Refusal) as raised:
            budget.live_checkout(self.checkout)
        self.assertIn("uncommitted", str(raised.exception))

    def test_a_different_tree_is_refused(self):
        self.passed_run()
        (self.checkout / "docs" / "work" / "demo-contract.md").write_text("Medium tier. changed\n")
        git(self.checkout, "commit", "-qam", "drift")
        with self.assertRaises(budget.Refusal) as raised:
            self.allowed()
        self.assertEqual(str(raised.exception), budget.SMOKE_REFUSAL)

    def test_a_different_schema_is_refused(self):
        self.passed_run()
        with self.assertRaises(budget.Refusal):
            self.allowed(schema=4)

    def test_no_passed_run_is_refused(self):
        with self.assertRaises(budget.Refusal):
            self.allowed()
        self.passed_run(passed=2)                                  # a case failed
        with self.assertRaises(budget.Refusal):
            self.allowed()
        run = ledger.start_run(
            self.conn, phase="demo-contract", contract_path=CONTRACT, contract_sha="c" * 64, tier="Medium",
            budget_micro=300_000, plan_hash=fresh_hash(), commit=self.sha, tree=self.tree, channel="text",
            kind="full", estimate_micro=1000, cases_total=3, smoke_hold_micro=0, now=self.now)
        ledger.finish_run(self.conn, run, "stopped", 3, 3, now=self.now)     # stopped is not passed
        with self.assertRaises(budget.Refusal):
            self.allowed()

    def test_a_passed_run_in_another_phase_does_not_count(self):
        self.passed_run()
        _, live_tree = budget.live_checkout(self.checkout)
        with self.assertRaises(budget.Refusal):
            budget.check_smoke_allowed(self.conn, "another-phase", self.repo, live_tree, 5)

    def test_the_live_database_schema_is_read_read_only(self):
        db = self.dir / "live.db"
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE schema_version (version INTEGER)")
        conn.execute("INSERT INTO schema_version VALUES (5)")
        conn.commit()
        conn.close()
        before = db.read_bytes()
        self.assertEqual(budget.schema_version(db), 5)
        self.assertEqual(db.read_bytes(), before)
        with self.assertRaises(budget.Refusal):
            budget.schema_version(self.dir / "missing.db")

    def test_smoke_through_the_cli_is_refused_without_a_passed_run(self):
        db = self.dir / "live.db"
        c = sqlite3.connect(db)
        c.execute("CREATE TABLE schema_version (version INTEGER)")
        c.execute("INSERT INTO schema_version VALUES (5)")
        c.commit()
        c.close()
        code, _, err = run_main("--plan", "--smoke", "--contract", CONTRACT, "--commit", self.sha,
                                "--repo", str(self.repo), "--state-dir", str(self.state),
                                "--live-checkout", str(self.checkout), "--live-db", str(db))
        self.assertEqual(code, 2)
        self.assertIn("deployed code differs", err)

    def test_newest_migration_is_read_from_the_commit(self):
        self.assertEqual(budget.newest_migration(self.repo, self.sha), 5)


class Isolation(Offline):
    def test_the_instance_env_is_only_the_allowlist(self):
        env = instance_allowlist.instance_env(self.dir, 1234, "/live.db", "/t", "/c.db", "http://127.0.0.1:9", DUMMY)
        self.assertLessEqual(set(env), instance_allowlist.ALLOWED_NAMES)
        self.assertEqual(env["ANTHROPIC_API_KEY"], DUMMY)
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:9")
        self.assertEqual(env["HOME"], str(self.dir / "home"))
        self.assertNotIn("ANTHROPIC_API_KEY", {k for k in os.environ if os.environ[k] == env["ANTHROPIC_API_KEY"]})

    def test_the_real_environment_never_reaches_the_instance(self):
        planted = {"ELEVENLABS_API_KEY": "real-looking-value", "GITHUB_TOKEN": "x" * 20, "MILES_PASSWORD": "pw",
                   "APNS_KEY_ID": "abc", "ANTHROPIC_API_KEY": FAKE_KEY}
        saved = {k: os.environ.get(k) for k in planted}
        os.environ.update(planted)
        try:
            env = instance_allowlist.instance_env(self.dir, 1, "/l", "/t", "/c", "http://127.0.0.1:9", DUMMY)
            migration = instance_allowlist.migration_env(self.dir, "/c")
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        for got in (env, migration):
            self.assertFalse(set(planted) - {"ANTHROPIC_API_KEY"} & set(got))
            self.assertNotIn(FAKE_KEY, got.values())

    def test_a_secret_looking_name_with_a_real_value_fails(self):
        base = instance_allowlist.instance_env(self.dir, 1, "/l", "/t", "/c", "http://127.0.0.1:9", DUMMY)
        for name, value in (("ANTHROPIC_API_KEY", FAKE_KEY), ("APNS_KEY", "v"), ("SOME_TOKEN", "v"),
                            ("MY_SECRET", "v"), ("DB_PASSWORD", "v")):
            with self.subTest(name), self.assertRaises(instance_allowlist.EnvError):
                instance_allowlist.check({**base, name: value})
        instance_allowlist.check(base)

    def test_env_file_option_is_gone(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            runner.parse(["--env-file", "x"])
        self.assertFalse(hasattr(runner, "write_key_file"))

    def make_code(self, schema_from=1, newest=2):
        code = self.dir / "code"
        (code / "src").mkdir(parents=True, exist_ok=True)
        (code / "src" / "database.py").write_text(textwrap.dedent(f"""
            import json, os, sqlite3
            def _migration_001_a(): pass
            def _migration_00{newest}_b(): pass
            MIGRATIONS = [
                (1, _migration_001_a),
                ({newest}, _migration_00{newest}_b),
            ]
            def init_db():
                path = os.environ["MILES_DB_PATH"]
                conn = sqlite3.connect(path)
                conn.execute("UPDATE schema_version SET version = {newest}")
                conn.commit()
                with open(path + ".child", "w") as handle:
                    json.dump({{"pid": os.getpid(), "env": sorted(os.environ)}}, handle)
        """))
        copy = self.dir / "pristine.db"
        copy.unlink(missing_ok=True)
        conn = sqlite3.connect(copy)
        conn.execute("CREATE TABLE schema_version (version INTEGER)")
        conn.execute("INSERT INTO schema_version VALUES (?)", (schema_from,))
        conn.commit()
        conn.close()
        return code, copy

    def test_the_migration_runs_in_a_child_with_the_allowlisted_environment(self):
        code, copy = self.make_code()
        os.environ["PLANTED_TOKEN_FOR_TEST"] = "should-not-leak"
        try:
            runner.migrate_copy(code, copy, self.dir, "/some/live.db")
        finally:
            del os.environ["PLANTED_TOKEN_FOR_TEST"]
        self.assertEqual(budget.schema_version(copy), 2)
        seen = json.loads(Path(str(copy) + ".child").read_text())
        self.assertNotEqual(seen["pid"], os.getpid())
        self.assertLessEqual(set(seen["env"]) - {"LC_CTYPE", "__CF_USER_TEXT_ENCODING"}, instance_allowlist.ALLOWED_NAMES)
        self.assertNotIn("PLANTED_TOKEN_FOR_TEST", seen["env"])

    def test_no_migration_runs_when_the_copy_is_already_current(self):
        code, copy = self.make_code(schema_from=2)
        runner.migrate_copy(code, copy, self.dir, "/some/live.db")
        self.assertFalse(Path(str(copy) + ".child").exists())

    def test_the_copy_path_checks(self):
        code, copy = self.make_code()
        outside = Path(tempfile.mkdtemp()) / "pristine.db"
        outside.write_bytes(copy.read_bytes())
        with self.assertRaises(runner.HarnessError) as raised:
            runner.migrate_copy(code, outside, self.dir, "/some/live.db")
        self.assertIn("temp folder", str(raised.exception))
        self.assertTrue(outside.exists())                              # nothing ran, nothing deleted
        with self.assertRaises(runner.HarnessError) as raised:
            runner.migrate_copy(code, copy, self.dir, str(copy))        # the copy IS the live file
        self.assertIn("live", str(raised.exception))
        link = self.dir / "link.db"
        link.symlink_to(outside)                                        # a link out of the folder is outside
        with self.assertRaises(runner.HarnessError):
            runner.migrate_copy(code, link, self.dir, "/some/live.db")

    def test_a_failed_or_wrong_migration_deletes_the_copy_and_refuses(self):
        code, copy = self.make_code()
        (code / "src" / "database.py").write_text(
            "def _migration_002_b(): pass\nMIGRATIONS = [\n    (2, _migration_002_b),\n]\ndef init_db():\n    raise RuntimeError('boom')\n")
        with self.assertRaises(runner.HarnessError):
            runner.migrate_copy(code, copy, self.dir, "/some/live.db")
        self.assertFalse(copy.exists())
        code, copy = self.make_code()
        (code / "src" / "database.py").write_text(
            "def _migration_002_b(): pass\nMIGRATIONS = [\n    (2, _migration_002_b),\n]\ndef init_db():\n    pass\n")      # leaves schema at 1
        with self.assertRaises(runner.HarnessError):
            runner.migrate_copy(code, copy, self.dir, "/some/live.db")
        self.assertFalse(copy.exists())


class KeyNeverLeaks(ProxyBase):
    def test_the_key_never_appears_anywhere_with_http_debug_logging_on(self):
        key_file = self.dir / "cfg" / "accept.key"
        key_file.parent.mkdir()
        os.chmod(key_file.parent, 0o700)
        key_file.write_text(FAKE_KEY + "\n")
        os.chmod(key_file, 0o600)
        out, err, logs = io.StringIO(), io.StringIO(), io.StringIO()
        handler = logging.StreamHandler(logs)
        logging.getLogger().addHandler(handler)
        old_level, old_debug = logging.getLogger().level, http.client.HTTPConnection.debuglevel
        logging.getLogger().setLevel(logging.DEBUG)
        http.client.HTTPConnection.debuglevel = 1
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.start_proxy(lambda n: (200, "application/json", message_json()))
                key = budget.load_key(key_file)
                self.meter._key = key
                post(self.url, self.body())
                post(self.url, self.body(model="claude-mystery-9"))
                post(self.url, self.body(max_tokens=900_000))
        finally:
            http.client.HTTPConnection.debuglevel = old_debug
            logging.getLogger().removeHandler(handler)
            logging.getLogger().setLevel(old_level)
        repo, sha = make_repo()
        run_main("--ledger-init", "--state-dir", str(self.dir / "state2"))
        footer = runner._footer("a" * 12, {"phase": "demo", "budget_micro": 300_000, "smoke_hold_micro": 0},
                                self.meter, self.conn)
        everything = out.getvalue() + err.getvalue() + logs.getvalue() + "\n".join(footer)
        for path in self.dir.rglob("*"):
            if path.is_file() and path != key_file:
                everything += path.read_bytes().decode("latin-1")
        everything += json.dumps([dict(r) for r in self.conn.execute("SELECT * FROM calls")])
        self.assertNotIn(FAKE_KEY, everything)
        self.assertNotIn(FAKE_KEY[7:], everything)


class Orchestration(Offline):
    """The whole run, with the instance and the copy faked, to check the ledger,
    the report lines and the exit codes."""

    def setUp(self):
        super().setUp()
        self.repo, self.sha = make_repo()
        self.smoke = budget.read_smoke_ids()
        self.ids = self.smoke + real_ids(7, skip=self.smoke)
        run_main("--ledger-init", "--state-dir", str(self.state))
        cfg = self.dir / "cfg"
        cfg.mkdir()
        os.chmod(cfg, 0o700)
        (cfg / "accept.key").write_text(FAKE_KEY + "\n")
        os.chmod(cfg / "accept.key", 0o600)
        self.key = str(cfg / "accept.key")
        self.upstream = FakeUpstream(lambda n: (200, "application/json", message_json()))
        self.addCleanup(self.upstream.close)
        live = self.dir / "live.db"
        conn = sqlite3.connect(live)
        conn.execute("CREATE TABLE schema_version (version INTEGER)")
        conn.execute("INSERT INTO schema_version VALUES (5)")
        conn.commit()
        conn.close()
        self.live = live
        _, out, err = run_main("--plan", "--contract", CONTRACT, "--commit", self.sha, "--repo", str(self.repo),
                               "--state-dir", str(self.state), "--only", ",".join(self.ids))
        self.hash = out.split()[1]

    def run_it(self, play, plan_hash=None, extra=()):
        """Run the plan with `play(case, proxy_url)` standing in for the instance."""
        names = ("extract_commit", "copy_live_database", "migrate_copy", "run_case_guarded")
        saved = {n: getattr(runner, n) for n in names}
        saved_snapshot, saved_upstream = runner.checks.snapshot, meter.UPSTREAM
        saved_token, meter.new_token = meter.new_token, lambda: DUMMY      # so play() can post as the instance

        def extract(repo, sha, code_dir):
            (code_dir / "src").mkdir(parents=True)

        def copy(live_db, dest):
            sqlite3.connect(dest).executescript("CREATE TABLE schema_version (version INTEGER);"
                                                "INSERT INTO schema_version VALUES (5);")
        runner.extract_commit, runner.copy_live_database = extract, copy
        runner.migrate_copy = lambda *a: None
        runner.run_case_guarded = lambda case, ws, pristine, live_db, proxy_url, rerun=False: play(case, proxy_url)
        runner.checks.snapshot = lambda path: type("S", (), {"skipped": []})()
        meter.UPSTREAM = self.upstream.url
        try:
            return run_main("--run-plan", plan_hash or self.hash, "--state-dir", str(self.state),
                            "--repo", str(self.repo), "--key-file", self.key, "--live-db", str(self.live), *extra)
        finally:
            for n, f in saved.items():
                setattr(runner, n, f)
            runner.checks.snapshot, meter.UPSTREAM = saved_snapshot, saved_upstream
            meter.new_token = saved_token

    def ledger_row(self):
        return ledger.connect(self.ledger_path).execute("SELECT * FROM runs").fetchone()

    def spend(self, proxy_url, **more):
        return post(proxy_url, {"model": "claude-haiku-4-5", "max_tokens": 50,
                                "messages": [{"role": "user", "content": "hi"}], **more})

    # F3: a smoke plan runs with just --run-plan <hash>

    def smoke_plan_hash(self):
        saved = runner._check_smoke
        runner._check_smoke = lambda *a: None             # the live checkout checks are covered in Smoke
        self.addCleanup(setattr, runner, "_check_smoke", saved)
        code, out, err = run_main("--plan", "--smoke", "--contract", CONTRACT, "--commit", self.sha,
                                  "--repo", str(self.repo), "--state-dir", str(self.state))
        self.assertEqual(code, 0, err)
        return out.split()[1]

    def test_a_smoke_plan_runs_end_to_end_with_only_run_plan(self):
        h = self.smoke_plan_hash()

        def play(case, url):
            self.spend(url)
            return runner.CaseResult(case, "PASS")
        code, out, err = self.run_it(play, plan_hash=h)
        self.assertEqual(code, 0, err)
        row = self.ledger_row()
        self.assertEqual((row["kind"], row["cases_run"], row["passed"]), ("smoke", 3, 3))

    def test_smoke_given_again_for_a_full_plan_is_refused(self):
        code, _, err = run_main("--run-plan", self.hash, "--smoke", "--state-dir", str(self.state),
                                "--repo", str(self.repo), "--key-file", self.key, "--live-db", str(self.live))
        self.assertEqual(code, 2)
        self.assertIn("case list comes from the plan", err)

    def test_a_case_list_on_the_command_line_is_refused_for_a_smoke_plan(self):
        h = self.smoke_plan_hash()
        code, _, err = run_main("--run-plan", h, "--only", self.ids[0], "--state-dir", str(self.state),
                                "--repo", str(self.repo), "--key-file", self.key, "--live-db", str(self.live))
        self.assertEqual(code, 2)
        self.assertIn("case list comes from the plan", err)

    def test_exit_0_every_case_passed_and_the_report_lines(self):
        def play(case, url):
            self.spend(url)
            return runner.CaseResult(case, "PASS")
        code, out, err = self.run_it(play)
        self.assertEqual(code, 0, err)
        row = self.ledger_row()
        self.assertEqual((row["state"], row["cases_run"], row["passed"], row["cases_total"]),
                         ("finished", 10, 10, 10))
        self.assertGreater(row["spent_micro"], 0)
        self.assertIn(f"plan {self.hash}", out)
        self.assertIn("this run: $", out)
        self.assertIn("at list prices", out)
        self.assertIn("phase demo-contract: $", out)
        self.assertIn("(smoke hold $", out)
        self.assertIn("week: $", out)
        self.assertNotIn(FAKE_KEY, out + err)
        self.assertEqual(len(self.upstream.requests), 10)
        self.assertEqual(self.upstream.requests[0]["headers"]["x-api-key"], FAKE_KEY)

    def test_a_consumed_plan_is_refused_with_exit_2(self):
        def play(case, url):
            self.spend(url)
            return runner.CaseResult(case, "PASS")
        self.assertEqual(self.run_it(play)[0], 0)
        code, _, err = self.run_it(play)
        self.assertEqual(code, 2)
        self.assertIn("That plan was already run; make a new plan", err)
        self.assertEqual(ledger.connect(self.ledger_path).execute("SELECT COUNT(*) FROM runs").fetchone()[0], 1)

    def test_a_run_that_crashed_after_starting_still_consumes_the_plan(self):
        def play(case, url):
            raise KeyboardInterrupt()
        self.assertEqual(self.run_it(play)[0], 3)
        code, _, err = self.run_it(play)
        self.assertEqual(code, 2)
        self.assertIn("already run", err)

    def test_the_ledger_refuses_a_second_start_for_one_plan_hash(self):
        conn = ledger.connect(self.ledger_path)
        kw = dict(phase="demo", contract_path="docs/work/demo.md", contract_sha="c" * 64, tier="Medium",
                  budget_micro=300_000, plan_hash="f" * 12, commit="b" * 40, tree="t" * 40, channel="text",
                  kind="full", estimate_micro=10_000, cases_total=3, smoke_hold_micro=0, now=self.now)
        ledger.start_run(conn, **kw)
        with self.assertRaises(ledger.Refused):
            ledger.start_run(conn, **kw)

    def test_the_run_token_never_appears_in_output_the_ledger_the_plans_or_the_report_file(self):
        def play(case, url):
            self.spend(url)
            return runner.CaseResult(case, "PASS")
        code, out, err = self.run_it(play)                   # the run token is DUMMY inside run_it
        self.assertEqual(code, 0, err)
        self.assertIn("this run: $", out)                    # the final report is in out
        code2, out2, err2 = self.run_it(play)                # refused: consumed, still prints nothing secret
        everything = out + err + out2 + err2
        for path in (self.ledger_path, *(self.state / "plans").iterdir()):
            everything += Path(path).read_bytes().decode("latin-1")
        self.assertNotIn(DUMMY, everything)
        self.assertNotIn(DUMMY[len("sk-ant-harness-"):], everything)
        self.assertNotIn(FAKE_KEY, everything)

    def test_exit_1_it_finished_with_failures(self):
        def play(case, url):
            return runner.CaseResult(case, "FAIL" if case.name == self.smoke[0] + "/text" else "PASS")
        code, out, _ = self.run_it(play)
        self.assertEqual(code, 1)
        row = self.ledger_row()
        self.assertEqual((row["state"], row["passed"]), ("finished", 9))

    def test_exit_3_stopped_by_an_unknown_model_lists_the_cases_that_did_not_run(self):
        def play(case, url):
            self.spend(url, model="claude-mystery-9")
            return runner.CaseResult(case, "FAIL")
        code, out, _ = self.run_it(play)
        self.assertEqual(code, 3)
        row = self.ledger_row()
        self.assertEqual((row["state"], row["cases_run"]), ("stopped", 1))
        self.assertIn("not run:", out)
        self.assertIn("no price", out)
        self.assertEqual(self.upstream.requests, [])

    def test_exit_3_stopped_by_the_budget(self):
        def play(case, url):
            self.spend(url, max_tokens=90_000)                     # worst case $0.45 over a $0.30 phase
            return runner.CaseResult(case, "PASS")
        code, out, _ = self.run_it(play)
        self.assertEqual(code, 3)
        self.assertIn("passed the phase budget", out)
        self.assertEqual(self.ledger_row()["state"], "stopped")

    def test_exit_3_a_run_stopped_on_its_approved_amount_lists_the_cases_not_run(self):
        plan = budget.read_plan(self.hash, self.state / "plans")     # its approve up to amount is the run's cap

        def play(case, url):
            # worst case just over the approved amount, under what the phase has left
            tokens = (plan["estimate_micro"] + 5_000) // 5
            self.spend(url, max_tokens=tokens)
            return runner.CaseResult(case, "PASS")
        # The margin now equals what the phase has left, so a call over the approved
        # amount and under the phase cannot exist at this size; cap the run at the
        # bare estimate to test the stop itself.
        saved = runner._approved
        runner._approved = lambda p: p["estimate_micro"]
        self.addCleanup(setattr, runner, "_approved", saved)
        code, out, _ = self.run_it(play)
        self.assertEqual(code, 3)
        self.assertIn("not run:", out)
        self.assertIn("approved for this run", out)

    def test_a_call_between_the_estimate_and_the_approve_up_to_amount_is_admitted(self):
        plan = budget.read_plan(self.hash, self.state / "plans")

        def play(case, url):
            tokens = (plan["estimate_micro"] + 5_000) // 5          # worst case over the estimate
            status, _ = self.spend(url, max_tokens=tokens)
            self.assertEqual(status, 200)
            return runner.CaseResult(case, "PASS")
        code, out, err = self.run_it(play)
        self.assertEqual(code, 0, err)
        self.assertNotIn("STOPPED EARLY", out)

    def test_a_stopped_run_is_never_a_passed_run_for_the_smoke(self):
        self.test_exit_3_stopped_by_the_budget()
        conn = ledger.connect(self.ledger_path)
        self.assertEqual(ledger.passed_runs(conn, "demo-contract"), [])

    def test_a_crash_after_the_run_started_is_marked_stopped_exit_3(self):
        def play(case, url):
            raise KeyboardInterrupt()
        code, _, err = self.run_it(play)
        self.assertEqual(code, 3)
        self.assertEqual(self.ledger_row()["state"], "stopped")

    def test_worst_case_charges_are_noted_in_the_report(self):
        self.upstream.close()

        def play(case, url):
            self.spend(url)                                         # the upstream is gone: no usage
            return runner.CaseResult(case, "PASS")
        code, out, _ = self.run_it(play)
        self.assertIn("includes worst case charges for", out)

    def test_exit_2_a_bad_key_file_means_nothing_starts(self):
        os.chmod(self.key, 0o644)
        code, _, err = self.run_it(lambda c, u: runner.CaseResult(c, "PASS"))
        self.assertEqual(code, 2)
        self.assertEqual(self.ledger_row(), None)
        self.assertNotIn(FAKE_KEY, err)

    def test_exit_3_when_cleanup_leaves_something_behind(self):
        saved = runner.Workspace.close
        runner.Workspace.close = lambda self: ["the instance is still running"]
        try:
            code, _, err = self.run_it(lambda c, u: runner.CaseResult(c, "PASS"))
        finally:
            runner.Workspace.close = saved
        self.assertEqual(code, 3)
        self.assertIn("CLEANUP FAILED", err)

    def _failing_with_a_log(self, extra=()):
        report = self.dir / "report.txt"
        log = "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: boom"

        def play(case, url):
            self.spend(url)
            result = runner.CaseResult(case, "FAIL", problems=[(1, ["HTTP 500 from the instance"])])
            result.instance_log = log
            return result
        code, out, err = self.run_it(play, extra=("--report-file", str(report), *extra))
        return report, out + err

    def test_the_instance_stderr_goes_to_the_report_file_with_mode_600_and_not_to_stdout(self):
        report, shown = self._failing_with_a_log()
        self.assertEqual(stat.S_IMODE(report.stat().st_mode), 0o600)
        self.assertIn("ValueError: boom", report.read_text())
        self.assertNotIn("ValueError: boom", shown)

    def test_the_instance_stderr_is_printed_only_with_show_replies(self):
        _, shown = self._failing_with_a_log(("--show-replies",))
        self.assertIn("ValueError: boom", shown)

    def test_the_run_token_and_any_anthropic_key_are_scrubbed_from_the_kept_stderr(self):
        ws = runner.Workspace()
        self.addCleanup(ws.close)
        ws.api_key = DUMMY
        other = "sk-ant-api03-ABC_def-123"
        lines = [f"line {i}" for i in range(100)]
        lines[-2] = f"header x-api-key: {DUMMY} sent"
        lines[-1] = f"also {other} and {FAKE_KEY}"
        (ws.dir / "instance.log").write_text("\n".join(lines) + "\n")
        kept = ws.capture_instance_log()
        for secret in (DUMMY, DUMMY[len("sk-ant-harness-"):], other, FAKE_KEY):
            self.assertNotIn(secret, kept)
        self.assertIn("[key]", kept)
        self.assertEqual(len(kept.splitlines()), runner.LOG_TAIL_LINES)
        self.assertIn("line 40", kept)
        self.assertNotIn("line 39\n", kept + "\n")

    def test_only_the_current_cases_part_of_the_log_is_kept(self):
        ws = runner.Workspace()
        self.addCleanup(ws.close)
        (ws.dir / "instance.log").write_text("earlier case\n")
        ws.log_offset = (ws.dir / "instance.log").stat().st_size
        with open(ws.dir / "instance.log", "a") as handle:
            handle.write("this case\n")
        self.assertEqual(ws.capture_instance_log(), "this case")

    def test_the_exit_code_table(self):
        case = scenarios.Case(scenarios.Scenario("s", ["text"], "", [], [], []), "text")
        ok, bad = runner.CaseResult(case, "PASS"), runner.CaseResult(case, "FAIL")
        self.assertEqual(runner.exit_code([ok]), 0)
        self.assertEqual(runner.exit_code([ok, bad]), 1)
        self.assertEqual(runner.exit_code([ok], stopped="budget"), 3)


class Defaults(unittest.TestCase):
    def test_text_is_the_default_channel_and_there_are_no_reruns(self):
        args = runner.parse(["--plan"])
        self.assertIsNone(args.channel)                     # resolved to text in plan mode
        self.assertFalse(args.rerun_failures)
        self.assertFalse(runner.run_case.__defaults__[0])   # rerun defaults to off

    def test_the_old_options_are_gone(self):
        for old in ("--env-file", "--max-cost"):
            with self.subTest(old), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                runner.parse([old, "1"])


if __name__ == "__main__":
    unittest.main()
