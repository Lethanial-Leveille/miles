"""The real test instance, started under the exact allowlisted environment with
its model calls going through the metering proxy to a fake upstream on loopback.

It drives "add eggs to my grocery list" with a seeded grocery list, the path the
first real run (plan bedd809aa368) reported as "HTTP 500 from the instance".
The cause was not the isolation: the proxy refused a call because its worst case
passed what was left of the approved amount, answered it with a 400, and the app
turned that into a 500. These tests keep both halves true: the path works
through the allowlisted environment and the proxy, and a refused call is named
as the harness's refusal instead of an anonymous 500.

    .venv/bin/python -m pytest -q scripts/tests/test_acceptance_instance.py
"""
import json
import sqlite3
import sys
import unittest
import urllib.error
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from acceptance import runner, scenarios  # noqa: E402
from test_acceptance_budget import DUMMY, ProxyBase, message_json, sse  # noqa: E402


def _tool_message(name, tool_input):
    return json.dumps({
        "id": "msg_t", "type": "message", "role": "assistant", "model": "claude-haiku-4-5",
        "content": [{"type": "tool_use", "id": "toolu_1", "name": name, "input": tool_input}],
        "stop_reason": "tool_use", "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20,
                  "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}).encode()


def _tool_stream(name, tool_input):
    usage = {"input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 0,
             "cache_creation_input_tokens": 0}
    return sse([
        {"type": "message_start", "message": {"id": "msg_s", "type": "message", "role": "assistant",
                                              "model": "claude-haiku-4-5", "content": [], "usage": usage}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "tool_use", "id": "toolu_2", "name": name, "input": {}}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "input_json_delta", "partial_json": json.dumps(tool_input)}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
         "usage": {"output_tokens": 20}},
        {"type": "message_stop"},
    ])


def _text_stream(text):
    usage = {"input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 0,
             "cache_creation_input_tokens": 0}
    return sse([
        {"type": "message_start", "message": {"id": "msg_x", "type": "message", "role": "assistant",
                                              "model": "claude-haiku-4-5", "content": [], "usage": usage}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 10}},
        {"type": "message_stop"},
    ])


class ListAddThroughTheProxy(ProxyBase):
    def setUp(self):
        super().setUp()
        self.ws = runner.Workspace()
        self.addCleanup(self.ws.close)
        self.ws.api_key = DUMMY
        runner.extract_commit(REPO, "HEAD", self.ws.dir / "code")
        pristine = self.ws.dir / "pristine.db"
        sqlite3.connect(pristine).executescript("CREATE TABLE schema_version (version INTEGER);"
                                                "INSERT INTO schema_version VALUES (0);")
        self.live = self.ws.dir / "live-not-used.db"
        self.pristine = pristine
        runner.migrate_copy(self.ws.dir / "code", pristine, self.ws.dir, self.live)
        # The owner's row, so the turn runs at his tier as it does on the real copy.
        # The name is the app's own default, read from its source, not written here.
        import re
        owner = re.search(r'def effective_tier\(full_name="([^"]+)"',
                          (REPO / "src" / "database.py").read_text()).group(1)
        conn = sqlite3.connect(pristine)
        conn.execute("INSERT INTO people (full_name, tier, created_at) VALUES (?, 'hokage', '2026-01-01T00:00:00')",
                     (owner,))
        conn.commit()
        conn.close()
        loaded = scenarios.load(REPO / "acceptance" / "scenarios" / "core.toml")
        self.scenario = next(s for s in loaded if s.id == "eggs-to-grocery-list")

    def respond(self, n):
        body = json.loads(self.upstream.requests[n - 1]["body"])
        tool = (body.get("tool_choice") or {}).get("name")
        streaming = bool(body.get("stream"))
        if tool == "record_intent":
            if getattr(self, "nearly_spent", False):
                self.meter.approved_micro = 1
            return 200, "application/json", _tool_message(
                "record_intent", {"action": "list_add", "target": "eggs", "timing": "",
                                  "more_than_one_change": False, "new_value": ""})
        if streaming and tool == "list_add":
            return 200, "text/event-stream", _tool_stream("list_add", {"item": "eggs", "list_name": "grocery"})
        if streaming:
            return 200, "text/event-stream", _text_stream("Added eggs to your grocery list.")
        return 200, "application/json", message_json()

    def play(self):
        case = scenarios.cases([self.scenario], "text")[0]
        return runner.play_case(case, self.ws, self.pristine, self.live, self.url)

    def test_the_list_add_path_works_under_the_allowlisted_environment_and_the_proxy(self):
        self.start_proxy(self.respond, budget_micro=300_000, estimate=200_000, approved_micro=200_000)
        problems, reply, played = self.play()
        self.assertEqual(problems, [], (problems, reply))
        self.assertEqual(played, 1)
        self.assertIn("eggs", reply.lower())
        self.assertGreaterEqual(len(self.upstream.requests), 1)
        self.assertEqual(self.meter.stop_reason, "")

    def test_a_call_the_proxy_refuses_is_named_as_the_harness_refusing_it(self):
        # The classifier call passes. By the time the reply call is made the approved
        # amount is nearly spent (the first real run: $0.149 of $0.180), so the proxy
        # refuses it with a 400 and the app answers 500. The report must say why.
        self.start_proxy(self.respond, budget_micro=300_000, estimate=200_000, approved_micro=200_000)
        self.ws.meter = self.meter
        self.nearly_spent = True
        problems, _, played = self.play()
        self.assertEqual(self.meter.stop_reason, "approved")
        self.assertEqual(len(self.upstream.requests), 1)       # only the classifier call went out
        text = " ".join(t for _, found in problems for t in found)
        self.assertIn("harness proxy refused", text)
        self.assertIn("approved", text)
        self.assertIn("HTTP 500 from the instance: the harness proxy refused", text)   # the 500 is reproduced

if __name__ == "__main__":
    unittest.main()
