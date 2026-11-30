"""The metering proxy: every model call the test instance makes goes through it.

It listens on 127.0.0.1 only, for one run. The instance holds a random per run
dummy key (sk-ant-harness-<64 hex>, never printed) and ANTHROPIC_BASE_URL
pointing here. A request whose key is not that token is refused with 401, so
another local process that finds the port cannot spend. Otherwise the proxy
drops the incoming key and adds the harness key, so the instance never has a
real one and every call is metered, whoever in the app makes it (classifiers,
background jobs, retries).

Before forwarding a call it reads model and max_tokens. A model with no price
is refused (HTTP 400, nothing sent upstream) and the run stops. Otherwise it
computes the call's worst case (request bytes / 3 at the input price, plus
max_tokens at the output price). If that would pass what the run may still
spend, the call is refused (HTTP 400, nothing sent) and the run stops.

After the response it charges the real cost from `usage` (input, output, cache
read, cache write, each at its price; for a stream, the usage in message_start
and the final message_delta). A response without usage (an error, a timeout, a
broken stream, a 429 or 529) is charged its worst case and counted, so the
report can say so.

The key is only ever held in memory here and put in the one upstream header. It
is never logged, never printed and never in an error message.
"""
import hmac
import http.client
import json
import re
import secrets
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import ledger, prices

UPSTREAM = "https://api.anthropic.com"
TOKEN_PREFIX = "sk-ant-harness-"
TOKEN_SHAPE = re.compile(r"sk-ant-harness-[0-9a-f]{64}")


def new_token():
    """A fresh random dummy key for one run's instance: 32 random bytes in hex."""
    return TOKEN_PREFIX + secrets.token_hex(32)


MESSAGES_PATH = "/v1/messages"
_FORWARD_HEADERS = ("content-type", "anthropic-version", "anthropic-beta", "accept")
_SKIP_RESPONSE_HEADERS = {"transfer-encoding", "connection", "content-length", "keep-alive", "content-encoding"}
UPSTREAM_TIMEOUT_S = 600
DRAIN_TIMEOUT_S = 30


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # The default prints a traceback, whose text can carry a header value
        # such as the key. Name the exception type only.
        print(f"harness proxy: handler error {type(sys.exc_info()[1]).__name__}", file=sys.stderr)


class Meter:
    """The proxy for one run. `start()` returns its base URL."""

    def __init__(self, key, conn, run_id, budget_micro, price_table=None, upstream=None,
                 approved_micro=None, smoke_hold_micro=0, token=None):
        self._key = key
        self._token = token if token is not None else new_token()   # the dummy key this run's instance holds
        self.conn = conn
        self.run_id = run_id
        self.budget_micro = budget_micro
        self.approved_micro = approved_micro    # the run's approved estimate: its own cap
        self.smoke_hold_micro = smoke_hold_micro
        self.prices = price_table if price_table is not None else prices.load()
        self.upstream = urllib.parse.urlsplit(upstream or UPSTREAM)
        self.lock = threading.Lock()
        self.inflight = 0                       # worst cases of calls not answered yet
        self.drained = False                    # True once drain() charged what was still out
        self.stop_reason = ""                   # "", "budget" or "model"
        self.spent_micro = 0
        self.no_usage_calls = 0
        self.calls = 0
        self.models = {}                        # {model: {calls, input_tokens, ...}} for the report
        self.server = None
        self.thread = None

    # ── accounting ──

    def _admit(self, model, request_bytes, max_tokens):
        """(worst case micro, error text). Reserves the worst case while the call is out."""
        rates = prices.lookup(self.prices, model)
        with self.lock:
            if rates is None:
                self.stop_reason = self.stop_reason or "model"
                return 0, "the harness has no price for this model"
            worst = prices.worst_case(rates, request_bytes, max_tokens)
            room = ledger.headroom(self.conn, self.run_id, self.budget_micro,
                                   smoke_hold_micro=self.smoke_hold_micro) - self.inflight
            if worst > room:
                self.stop_reason = self.stop_reason or "budget"
                return 0, "the harness budget would be passed by this call"
            if self.approved_micro is not None and self.spent_micro + self.inflight + worst > self.approved_micro:
                self.stop_reason = self.stop_reason or "approved"
                return 0, "the approved amount for this run would be passed by this call"
            self.inflight += worst
            return worst, ""

    def _settle(self, model, worst, counts):
        """Charge the real cost, or the worst case when there is no usage."""
        rates = prices.lookup(self.prices, model)
        had_usage = counts is not None
        cost = prices.tokens_cost(rates, counts) if had_usage else worst
        with self.lock:
            if self.drained:                    # drain() already charged this call's worst case
                return
            self.inflight -= worst
            ledger.add_call(self.conn, self.run_id, model, cost, had_usage)
            self.spent_micro += cost
            self.calls += 1
            mine = self.models.setdefault(model, {"calls": 0, **{f: 0 for f in prices.FIELDS}})
            mine["calls"] += 1
            if had_usage:
                for f in prices.FIELDS:
                    mine[f] += int(counts.get(f, 0) or 0)
            else:
                self.no_usage_calls += 1

    def drain(self, timeout=DRAIN_TIMEOUT_S):
        """Wait for calls still out to settle. Whatever is still out after the
        timeout is charged its worst case, so spend is never understated."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                if self.inflight <= 0:
                    return
            time.sleep(0.02)
        with self.lock:
            if self.inflight > 0 and not self.drained:
                ledger.add_call(self.conn, self.run_id, "unsettled", self.inflight, False)
                self.spent_micro += self.inflight
                self.calls += 1
                self.no_usage_calls += 1
                self.inflight = 0
            self.drained = True

    # ── the server ──

    def start(self):
        meter = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"      # one request per connection, the body ends at close

            def log_message(self, *args):      # never log: a request line can carry anything
                pass

            def _refuse(self, status, text):
                body = json.dumps({"type": "error", "error": {"type": "invalid_request_error",
                                                              "message": text}}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self):
                token = meter._token
                given = self.headers.get("x-api-key", "")
                return bool(token) and hmac.compare_digest(given.encode("utf-8", "replace"), token.encode())

            def do_POST(self):
                if self.path.split("?")[0] != MESSAGES_PATH:
                    return self._refuse(404, "the harness only passes /v1/messages")
                if not self._authorized():
                    return self._refuse(401, "the harness refuses a request without this run's key")
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length)
                    request = json.loads(raw)
                    model, max_tokens = request["model"], request["max_tokens"]
                    if not isinstance(model, str) or isinstance(max_tokens, bool) \
                            or not isinstance(max_tokens, int) or max_tokens < 0:
                        raise ValueError
                except (ValueError, KeyError, TypeError):
                    return self._refuse(400, "the harness could not read model and max_tokens")
                worst, error = meter._admit(model, len(raw), max_tokens)
                if error:
                    return self._refuse(400, error)
                meter._forward(self, raw, bool(request.get("stream")), model, worst)

            def do_GET(self):
                self._refuse(404, "the harness only passes /v1/messages")

        self.server = _Server(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        self._key = None
        self._token = None

    def _connection(self):
        host, port = self.upstream.hostname, self.upstream.port
        if self.upstream.scheme == "https":
            conn = http.client.HTTPSConnection(host, port or 443, timeout=UPSTREAM_TIMEOUT_S)
        else:
            conn = http.client.HTTPConnection(host, port or 80, timeout=UPSTREAM_TIMEOUT_S)
        conn.set_debuglevel(0)                  # a global debug switch must never print the key header
        return conn

    def _forward(self, handler, raw, streaming, model, worst):
        headers = {k: v for k, v in handler.headers.items() if k.lower() in _FORWARD_HEADERS}
        headers["x-api-key"] = self._key        # the incoming key was never copied
        headers["Accept-Encoding"] = "identity"
        counts = None
        try:
            conn = self._connection()
            conn.request("POST", MESSAGES_PATH, body=raw, headers=headers)
            response = conn.getresponse()
        except (OSError, http.client.HTTPException, ValueError):
            self._settle(model, worst, None)
            return handler._refuse(502, "the harness could not reach the API")
        settled = False
        try:
            if not streaming:
                # Charge before the answer is written, so the next call, which
                # the instance can only make after this one, sees the spend.
                body = response.read()
                counts = _usage_from_json(body) if response.status == 200 else None
                self._settle(model, worst, counts)
                settled = True
            handler.send_response(response.status)
            for name, value in response.getheaders():
                if name.lower() not in _SKIP_RESPONSE_HEADERS:
                    handler.send_header(name, value)
            if not streaming:
                handler.send_header("Content-Length", str(len(body)))
                handler.end_headers()
                handler.wfile.write(body)
            else:
                handler.end_headers()
                seen = {}
                buffer = b""
                while True:
                    chunk = response.read1(65536) if hasattr(response, "read1") else response.read(65536)
                    if not chunk:
                        break
                    handler.wfile.write(chunk)
                    handler.wfile.flush()
                    buffer += chunk
                    *lines, buffer = buffer.split(b"\n")
                    for line in lines:
                        _read_stream_line(line, seen)
                if response.status == 200 and seen.get("complete"):
                    counts = {f: seen.get(f, 0) for f in (*prices.FIELDS, prices.CACHE_1H_FIELD)}
        except (OSError, http.client.HTTPException, ValueError):
            if streaming:
                counts = None                   # a broken stream is charged its worst case
        finally:
            try:
                conn.close()
            except OSError:
                pass
            if not settled:
                self._settle(model, worst, counts)


def _cache_1h(usage):
    detail = usage.get("cache_creation")
    value = detail.get("ephemeral_1h_input_tokens", 0) if isinstance(detail, dict) else 0
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _usage_from_json(body):
    try:
        usage = json.loads(body).get("usage")
    except (ValueError, AttributeError):
        return None
    if not isinstance(usage, dict):
        return None
    return {**{f: usage.get(f, 0) for f in prices.FIELDS}, prices.CACHE_1H_FIELD: _cache_1h(usage)}


def _read_stream_line(line, seen):
    """Fold one server sent event line into `seen`: usage fields keep their
    largest value (message_delta repeats the running totals), and `complete`
    is set by message_stop."""
    line = line.strip()
    if not line.startswith(b"data:"):
        return
    try:
        event = json.loads(line[5:])
    except ValueError:
        return
    if not isinstance(event, dict):
        return
    kind = event.get("type")
    usage = (event.get("message") or {}).get("usage") if kind == "message_start" else event.get("usage")
    if isinstance(usage, dict):
        for f in prices.FIELDS:
            value = usage.get(f)
            if isinstance(value, int) and not isinstance(value, bool):
                seen[f] = max(seen.get(f, 0), value)
        seen[prices.CACHE_1H_FIELD] = max(seen.get(prices.CACHE_1H_FIELD, 0), _cache_1h(usage))
    if kind == "message_stop":
        seen["complete"] = True
