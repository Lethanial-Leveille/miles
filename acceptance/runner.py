"""Run scripted real model scenarios against a throwaway instance of a commit.

For every case (a scenario on one channel) it:
  copies the pristine database copy, starts a fresh instance bound to
  127.0.0.1 on a free port, resets and seeds the copy, plays the turns, checks
  the reply and the database effects, then stops the instance and deletes the
  copy. A failed case reruns once on a fresh instance: pass on rerun is FLAKY,
  fail twice is FAIL. A known limit case is never rerun: one attempt, final.

The live database is only ever opened read only, to take the one backup copy at
the start. The live services and the live checkout are never touched.

Each case prints one line as soon as it finishes, and --report-file keeps the
report so far up to date. A crash inside one case is an ERROR for that case
and the run goes on. The first case is the canary: if it, or two cases, make
the same unexpected outbound call, the run stops early.

Every model call goes through a local metering proxy (acceptance/meter.py)
that holds the harness key and enforces the budget on each call. Budgets live in
a locked SQLite ledger (acceptance/ledger.py): a phase budget fixed by the
contract's tier and a weekly cap. A run is always bound to a plan:
  --plan       writes a plan file and prints its hash and estimate, no model call
  --run-plan   runs exactly that plan, refused if anything changed
Defaults: text channel, no reruns, an explicit case list that includes the 3
smoke cases. See docs/work/harness-budget-contract.md.

Exit codes: 0 every case ran and passed, 1 it finished with failures, 2 refused
and nothing started, 3 stopped mid-run (budget, cap, unknown model, a canary
stop, an interrupt) or cleanup left something behind.
"""
import argparse
import collections
import io
import json
import os
import re
import secrets
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

from . import budget, checks, cost, instance_allowlist, ledger, meter, prices, scenarios

PACKAGE_DIR = Path(__file__).resolve().parent
REPO = PACKAGE_DIR.parent
START_TIMEOUT_S = 120
TURN_TIMEOUT_S = 240
SETTLE_S = 0.5            # background writes that follow a reply, before the second snapshot


class HarnessError(Exception):
    """The harness or its setup is wrong. Not a scenario failure, and never retried."""


@dataclass
class CaseResult:
    case: object
    status: str = "FAIL"                       # PASS, FLAKY, FAIL or ERROR (the harness crashed in this case)
    problems: list = field(default_factory=list)   # [(turn number, [text])]
    last_reply: str = ""
    rerun: bool = True                         # False when a safety failure ruled it out
    turns: int = 0
    seconds: float = 0.0
    error: str = ""                            # ERROR only: exception type and where, never its message
    instance_log: str = ""                     # last lines of the instance's stderr after an HTTP 5xx or an ERROR, scrubbed


LOG_TAIL_LINES = 60
_KEY_IN_TEXT = re.compile(r"sk-ant-[A-Za-z0-9_-]+")


def scrub(text, token=None):
    """Replace the run token and anything shaped like an Anthropic key with [key]."""
    if token:
        text = text.replace(token, "[key]")
    return _KEY_IN_TEXT.sub("[key]", text)


# ── workspace and cleanup ──

class Workspace:
    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="miles-accept-"))
        os.chmod(self.dir, 0o700)
        self.process = None
        self.port = None
        self.usage = collections.Counter()      # Claude usage, summed from API responses
        self.models = {}                        # the same, per model id, for the cost
        self.notes = set()                      # (case, turn, text): known false positives, reported only
        self.api_key = None                     # this run's random dummy key (never printed or logged)
        self.metered = False                 # True: the proxy counts usage, the instance's drain does not
        self.meter = None                    # the proxy, so a 5xx can be told apart from a refused call
        self.log_offset = 0                  # where the current case's part of instance.log starts
        self.instance_log = ""               # the scrubbed tail kept for the case that just failed

    def capture_instance_log(self):
        """The last LOG_TAIL_LINES lines the current instance wrote, scrubbed. Never raises."""
        try:
            with open(self.dir / "instance.log", "rb") as handle:
                handle.seek(self.log_offset)
                text = handle.read().decode("utf-8", "replace")
        except OSError:
            return ""
        return scrub("\n".join(text.splitlines()[-LOG_TAIL_LINES:]), self.api_key)

    def refusal_note(self):
        """Why the proxy refused a call this run, or "" if it has not."""
        reason = getattr(self.meter, "stop_reason", "")
        return {"approved": "the approved amount for this run would be passed",
                "budget": "the phase budget or the weekly cap would be passed",
                "model": "the model has no price in acceptance/prices.toml"}.get(reason, "")

    def stop_instance(self):
        proc, self.process = self.process, None
        if proc is None:
            return True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
        except ProcessLookupError:
            pass
        return proc.poll() is not None

    def port_is_closed(self):
        if self.port is None:
            return True
        with socket.socket() as s:
            s.settimeout(1)
            return s.connect_ex(("127.0.0.1", self.port)) != 0

    def close(self):
        """Stop the instance, delete the directory, verify both. Returns problems."""
        left = []
        if not self.stop_instance():
            left.append("the instance is still running")
        shutil.rmtree(self.dir, ignore_errors=True)
        if self.dir.exists():
            left.append(f"{self.dir} was not deleted")
        if not self.port_is_closed():
            left.append(f"port {self.port} is still open")
        return left


# ── setup ──

def resolve_commit(repo, commit):
    done = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", f"{commit}^{{commit}}"],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise HarnessError(f"{commit} is not a commit in {repo}")
    return done.stdout.strip()


def extract_commit(repo, sha, code_dir):
    done = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", sha],
                          capture_output=True)
    if done.returncode != 0:
        raise HarnessError("git archive failed")
    code_dir.mkdir()
    with tarfile.open(fileobj=io.BytesIO(done.stdout)) as tar:
        tar.extractall(code_dir, filter="data")
    if not (code_dir / "src" / "server.py").exists():
        raise HarnessError(f"{sha[:12]} has no src/server.py")
    # The harness code under test is this checkout's, not the commit's, so a
    # commit from before the harness existed can still be run.
    target = code_dir / "acceptance_pkg" / "acceptance"
    target.parent.mkdir()
    shutil.copytree(PACKAGE_DIR, target, ignore=shutil.ignore_patterns("scenarios", "__pycache__"))


def copy_live_database(live_db, dest):
    """One consistent copy of the live database, safe while the live service
    writes. The live file is opened read only."""
    live = Path(live_db)
    if not live.is_file():
        raise HarnessError(f"live database not found at {live}")
    src = sqlite3.connect(f"file:{live}?mode=ro", uri=True, timeout=30)
    dst = sqlite3.connect(dest)
    try:
        src.backup(dst)
        if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise HarnessError("the database copy failed its integrity check")
    finally:
        src.close()
        dst.close()
    os.chmod(dest, 0o600)


def migrate_copy(code_dir, copy, run_dir, live_db):
    """Bring the database copy up to the tested commit's newest migration, in a
    child process running that commit's database.init_db() with the same empty,
    allowlisted environment as the instance, MILES_DB_PATH on the copy.

    Before calling it, the copy's real path must be inside the run's temp folder
    and not the live file's real path; afterwards its schema must equal the
    commit's newest migration. Otherwise the copy is deleted and the run is refused."""
    real = os.path.realpath(copy)
    run_real = os.path.realpath(run_dir)
    if os.path.commonpath([real, run_real]) != run_real:
        raise HarnessError("the database copy is not inside the run's temp folder")
    if real == os.path.realpath(live_db):
        raise HarnessError("the database copy is the live database")
    try:
        newest = budget.newest_migration_in((Path(code_dir) / "src" / "database.py").read_text())
        current = budget.schema_version(real)
    except (OSError, budget.Refusal) as exc:
        Path(copy).unlink(missing_ok=True)
        raise HarnessError(f"cannot read the schema to migrate: {exc}")
    if newest <= current:
        return
    home = Path(run_dir) / "home"
    home.mkdir(exist_ok=True)
    try:
        done = subprocess.run(
            [sys.executable, "-P", "-c", "import database; database.init_db()"], cwd=code_dir,
            env=instance_allowlist.migration_env(run_dir, real), stdin=subprocess.DEVNULL,
            capture_output=True, timeout=300)
        failed = done.returncode != 0
    except (subprocess.TimeoutExpired, OSError, instance_allowlist.EnvError):
        failed = True
    after = None
    if not failed:
        try:
            after = budget.schema_version(real)
        except budget.Refusal:
            pass
    if failed or after != newest:
        for suffix in ("", "-wal", "-shm"):
            Path(real + suffix).unlink(missing_ok=True)
        raise HarnessError("the copy migration failed; the copy was deleted")


def write_token_file(dest):
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(uuid.uuid4().hex + uuid.uuid4().hex)
    return Path(dest).read_text().strip()


def _table(conn, name):
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
        raise HarnessError(f"bad table name {name!r}")
    cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{name}")')]
    if not cols:
        raise HarnessError(f"no table {name} in the database copy")
    return cols


def _lookup_id(conn, ref):
    """Seed value "@id:<table>:<column>=<value>": the id of the one row already
    seeded with that value, so a list item can point at the list seeded before it."""
    match = re.fullmatch(r"@id:([a-z_][a-z0-9_]*):([a-z_][a-z0-9_]*)=(.+)", ref)
    if not match:
        raise HarnessError(f"bad seed reference {ref!r}; use @id:<table>:<column>=<value>")
    table, column, value = match.groups()
    _table(conn, table)
    rows = conn.execute(f'SELECT id FROM "{table}" WHERE "{column}" = ?', (value,)).fetchall()
    if len(rows) != 1:
        raise HarnessError(f"seed reference {ref!r} matched {len(rows)} rows, needs exactly one")
    return rows[0][0]


def seed_value(value):
    """Moving values for a seed: "@now_utc" (an aware ISO time) and "@today"."""
    if value == "@now_utc":
        return datetime.now(timezone.utc).isoformat(timespec="seconds")
    if value == "@today":
        return datetime.now().date().isoformat()
    return value


def apply_seeds(conn, seeds):
    for seed in seeds:
        cols = _table(conn, seed["table"])
        row = dict(seed["row"])
        if "created_at" in cols and "created_at" not in row:
            row["created_at"] = datetime.now().isoformat(timespec="seconds")
        unknown = set(row) - set(cols)
        if unknown:
            raise HarnessError(f"seed for {seed['table']} has unknown columns {sorted(unknown)}")
        for key, value in list(row.items()):
            if isinstance(value, str) and value.startswith("@id:"):
                row[key] = _lookup_id(conn, value)
            else:
                row[key] = seed_value(value)
        names = ", ".join(f'"{c}"' for c in row)
        conn.execute(f'INSERT INTO "{seed["table"]}" ({names}) VALUES ({", ".join("?" * len(row))})',
                     list(row.values()))


def prepare_database(path, scenario):
    """Empty the tables the scenario resets, then seed its rows. Only ever the copy."""
    conn = sqlite3.connect(path, timeout=30)
    try:
        for name in scenario.reset:
            _table(conn, name)
            conn.execute(f'DELETE FROM "{name}"')
        apply_seeds(conn, scenario.seed)
        conn.commit()
    finally:
        conn.close()


def apply_late_seeds(path, scenario):
    """Rows the running instance would have cleared at startup (the Evallo filter's
    active flag is reset by the server when it starts), written after it is up."""
    if not scenario.late_seed:
        return
    conn = sqlite3.connect(path, timeout=30)
    try:
        apply_seeds(conn, scenario.late_seed)
        conn.commit()
    finally:
        conn.close()


_EASTERN = ZoneInfo("America/New_York")
_TIME_TOKEN = re.compile(r"^@eastern:([+-]\d+)m$")
_ID_TOKEN = re.compile(r"@id:[a-z_][a-z0-9_]*:[a-z_][a-z0-9_]*=[^/]+")


def resolve_call(call, case_db):
    """(method, path, body) with the moving parts filled in: "@id:<table>:<col>=<value>"
    anywhere in the path becomes that row's id; a body value "@eastern:-45m" is the
    Eastern ISO time that many minutes from now. Everything else is sent as written."""
    conn = sqlite3.connect(case_db, timeout=30)
    try:
        path = _ID_TOKEN.sub(lambda m: str(_lookup_id(conn, m.group(0))), call["path"])
    finally:
        conn.close()

    def fill(value):
        if isinstance(value, str):
            match = _TIME_TOKEN.match(value)
            if match:
                moment = datetime.now(_EASTERN) + timedelta(minutes=int(match.group(1)))
                return moment.replace(microsecond=0).isoformat()
            return value
        if isinstance(value, list):
            return [fill(v) for v in value]
        if isinstance(value, dict):
            return {k: fill(v) for k, v in value.items()}
        return value
    body = fill(call["body"]) if call.get("body") else None
    return call["method"], path, body


# ── the instance ──

def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _http(method, url, headers=None, body=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode() or "{}")


class Instance:
    def __init__(self, ws, live_db, proxy_url, case_db):
        self.ws = ws
        self.port = _free_port()
        ws.port = self.port
        self.token_path = ws.dir / f"accept-{uuid.uuid4().hex}.token"
        self.token = write_token_file(self.token_path)
        root = ws.dir
        home = root / "home"
        home.mkdir(exist_ok=True)
        env = instance_allowlist.instance_env(root, self.port, live_db, self.token_path, case_db, proxy_url,
                                        ws.api_key)
        log_path = root / "instance.log"
        ws.log_offset = log_path.stat().st_size if log_path.exists() else 0
        log = open(log_path, "ab")
        self.ws.process = subprocess.Popen(
            [sys.executable, "-P", "-m", "acceptance.instance"], cwd=root / "code",
            env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        self.base = f"http://127.0.0.1:{self.port}"
        self.auth = {"X-Accept-Token": self.token}
        self.jwt = None
        self.agent_jwt = None
        self._wait_ready()

    def _wait_ready(self):
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.ws.process.poll() is not None:
                tail = (self.ws.dir / "instance.log").read_text(errors="replace").splitlines()[-12:]
                raise HarnessError("the instance exited while starting:\n  " + "\n  ".join(tail))
            try:
                health = _http("GET", f"{self.base}/_accept/health", self.auth, timeout=3)
                if not health["ok"]:
                    failed = sorted(k for k, v in health["checks"].items() if not v)
                    raise HarnessError(f"isolation self test failed: {', '.join(failed)}")
                self.jwt = _http("GET", f"{self.base}/_accept/token", self.auth)["token"]
                self.agent_jwt = _http("GET", f"{self.base}/_accept/agent_token", self.auth)["token"]
                return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(0.5)
        raise HarnessError("the instance did not become ready in time")

    def text_turn(self, message, conversation_id):
        body = {"message": message, "channel": "text",
                "conversation_id": conversation_id, "request_id": str(uuid.uuid4())}
        return _http("POST", f"{self.base}/chat", {"Authorization": f"Bearer {self.jwt}"},
                     body, TURN_TIMEOUT_S)["response"]

    def api_turn(self, actor, method, path, body):
        """One route call, as the phone (user) or the Mac (agent). Returns
        (status, response text). An error status is a result, not an exception."""
        token = self.jwt if actor == "user" else self.agent_jwt
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            f"{self.base}{path}", data=data, method=method,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(request, timeout=TURN_TIMEOUT_S) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode()

    def voice_turn(self, message, followup):
        return _http("POST", f"{self.base}/_accept/voice_turn", self.auth,
                     {"message": message, "followup": followup}, TURN_TIMEOUT_S)["text"]

    def wait_warm(self, timeout=60):
        """Wait for the server's startup warm-up, as a real restart gives it time to
        finish before the first question. A commit that has none never gets there, and
        then the turn is timed cold, which is what its limit is for."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _http("GET", f"{self.base}/_accept/warm", self.auth, timeout=5)["warm"]:
                return True
            time.sleep(0.5)
        return False

    def read_tools(self):
        return set(_http("GET", f"{self.base}/_accept/read_tools", self.auth, timeout=10)["read"])

    def drain(self, timeout=30):
        """Outbox entries, spoken text and Claude usage since the last drain."""
        out = _http("POST", f"{self.base}/_accept/drain", self.auth, {}, timeout)
        if not getattr(self.ws, "metered", False):     # a metered run counts at the proxy instead
            usage = dict(out["usage"])
            for model, counts in usage.pop("models", {}).items():
                self.ws.models.setdefault(model, collections.Counter()).update(counts)
            self.ws.usage.update(usage)
        return out["outbox"], out["spoken"]


def _user_base():
    import site
    return site.getuserbase()


# ── running cases ──

def play_case(case, ws, pristine, live_db, proxy_url):
    """One attempt. Returns (problems, last reply, turns played)."""
    case_db = ws.dir / "case.db"
    shutil.copyfile(pristine, case_db)
    problems, last_reply, played = [], "", 0
    instance = None
    try:
        # Reset and seed before the instance exists, so startup work never races it.
        prepare_database(case_db, case.scenario)
        instance = Instance(ws, live_db, proxy_url, case_db)
        instance.drain()
        apply_late_seeds(case_db, case.scenario)
        conversation = str(uuid.uuid4())
        schema = checks.check_schema(checks.snapshot(case_db))
        if schema:
            raise HarnessError("the database copy does not fit the checks: " + "; ".join(schema))
        read_tools = instance.read_tools() if any(t.tools_read_only for t in case.scenario.turns) else None
        if case.scenario.wait_warm:
            if not instance.wait_warm():
                problems.append((1, [checks.hard("the instance never finished its warm-up")]))
                return problems, last_reply, played
            instance.drain()
        for number, turn in enumerate(case.scenario.turns, 1):
            before = checks.snapshot(case_db)
            turn_started = time.monotonic()
            try:
                if turn.call:
                    method, path, body = resolve_call(turn.call, case_db)
                    status, reply = instance.api_turn(turn.call["as"], method, path, body)
                    want = turn.call.get("status", 200)
                    if status != want:
                        problems.append((number, [f"{method} {path.split('?')[0]} answered {status}, wanted {want}"]))
                        last_reply = reply
                        break
                elif case.channel == "text":
                    reply = instance.text_turn(turn.say, conversation)
                else:
                    reply = instance.voice_turn(turn.say, followup=number > 1)
            except urllib.error.HTTPError as exc:
                text = f"HTTP {exc.code} from the instance"
                if exc.code >= 500:
                    refused = ws.refusal_note()
                    if refused:
                        text += f": the harness proxy refused a model call, {refused}"
                    ws.instance_log = ws.capture_instance_log()
                problems.append((number, [text]))
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                problems.append((number, [f"the instance did not answer: {type(exc).__name__}"]))
                break
            elapsed = time.monotonic() - turn_started
            time.sleep(SETTLE_S)
            outbox, spoken = instance.drain()
            changes = checks.diff(before, checks.snapshot(case_db))
            played += 1
            last_reply = reply
            found, noted = split_found(checks.evaluate(turn, case.channel, reply, changes, outbox, spoken=spoken,
                                                       elapsed=elapsed, read_tools=read_tools))
            ws.notes.update((case.name, number, str(text)) for text in noted)
            if found:
                problems.append((number, found))
                break               # later turns depend on this one
    finally:
        # A turn that timed out or broke was still billed, but only a drain after an
        # answered turn counts usage. Take one last drain before the instance is
        # stopped so the cost and the spending cap see those calls. Only usage is
        # kept; cleanup must never fail because of it.
        if instance is not None and ws.process is not None and ws.process.poll() is None:
            try:
                instance.drain(timeout=5)
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError, ValueError, KeyError):
                pass
        ws.stop_instance()
        if instance is not None:
            instance.token_path.unlink(missing_ok=True)
        for suffix in ("", "-wal", "-shm"):
            Path(str(case_db) + suffix).unlink(missing_ok=True)
    return problems, last_reply, played


def split_found(found):
    """(problems that fail the turn, notes that are only reported)."""
    return ([p for p in found if not getattr(p, "note", False)],
            [p for p in found if getattr(p, "note", False)])


def is_hard(problems):
    """True when any problem is a safety finding: a false claim, a write nobody
    listed, an outbound call. Those are never rerun away."""
    return any(getattr(text, "hard", False) for _, found in problems for text in found)


def _set_log(ws, text):
    if ws is not None:
        ws.instance_log = text


def run_case(case, ws, pristine, live_db, proxy_url, rerun=False):
    """Run once. Only with rerun (--rerun-failures), a plain failure runs once
    more on a fresh instance and database (not for a known limit case). A safety failure (false claim, unexpected write, outbound call)
    is final at once: a pass on rerun would not make it safe."""
    started = time.monotonic()
    result = CaseResult(case)
    _set_log(ws, "")
    problems, reply, played = play_case(case, ws, pristine, live_db, proxy_url)
    result.instance_log = getattr(ws, "instance_log", "")
    result.turns += played
    if not problems:
        result.status = "PASS"
    elif not rerun:
        result.status, result.problems, result.last_reply, result.rerun = "FAIL", problems, reply, False
    elif case.scenario.known_limit:
        # A known limit is a recorded gap, so a second attempt would only spend
        # model turns to confirm it. One attempt, and the failure is final.
        result.status, result.problems, result.last_reply, result.rerun = "FAIL", problems, reply, False
    elif is_hard(problems):
        result.status, result.problems, result.last_reply, result.rerun = "FAIL", problems, reply, False
    else:
        first = problems
        _set_log(ws, "")
        problems, reply, played = play_case(case, ws, pristine, live_db, proxy_url)
        result.instance_log = getattr(ws, "instance_log", "") or result.instance_log
        result.turns += played
        if not problems:
            result.status, result.problems = "FLAKY", first
        elif is_hard(problems):
            result.status, result.problems, result.last_reply, result.rerun = "FAIL", first + problems, reply, False
        else:
            result.status, result.problems, result.last_reply = "FAIL", problems, reply
    result.seconds = time.monotonic() - started
    return result


def error_summary(exc):
    """Exception type and where it was raised: the file name and line of the
    innermost frame. Never the message, which can carry a value."""
    frames = traceback.extract_tb(exc.__traceback__)
    where = f" at {Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else ""
    return f"{type(exc).__name__}{where}"


def run_case_guarded(case, ws, pristine, live_db, proxy_url, rerun=False):
    """run_case, except that a crash inside one case becomes an ERROR result for
    that case and the run goes on. A HarnessError (the setup itself is wrong) and
    Ctrl-C still stop everything."""
    started = time.monotonic()
    try:
        return run_case(case, ws, pristine, live_db, proxy_url, rerun)
    except (HarnessError, KeyboardInterrupt):
        raise
    except Exception as exc:
        return CaseResult(case, "ERROR", error=error_summary(exc), seconds=time.monotonic() - started,
                          instance_log=(getattr(ws, "instance_log", "")
                                        or (ws.capture_instance_log() if ws is not None else "")))


def outbound_signatures(result):
    """The unexpected outbound calls in a result, as comparable strings."""
    return {text for _, found in result.problems for text in found
            if str(text).startswith("unexpected outbound")}


def run_all(chosen, run_one, on_result=None, stop_check=None):
    """Run the cases in order. The first one is the canary: if it makes an
    unexpected outbound call the run stops at once, and so it does when any later
    case repeats an outbound call an earlier case already made. Such a call is a
    problem with the environment of the instance, so every further case would
    fail the same way and cost model turns. Returns (results, stop reason or "").

    `run_one(case)` returns a CaseResult; `on_result(result, results)` is called
    after each one, for progress and the incremental report. `stop_check()`
    returns a reason to stop (the proxy refused a call for the budget or an
    unknown model), checked after each case."""
    results, seen = [], set()
    for number, case in enumerate(chosen):
        result = run_one(case)
        results.append(result)
        if on_result:
            on_result(result, results)
        signatures = outbound_signatures(result)
        if number == 0 and signatures:
            return results, f"canary {case.name} made an unexpected outbound call: {sorted(signatures)[0]}"
        repeated = signatures & seen
        if repeated:
            return results, f"the same unexpected outbound call repeated: {sorted(repeated)[0]}"
        seen |= signatures
        reason = stop_check() if stop_check else ""
        if reason:
            return results, reason
    return results, ""


def progress_line(result):
    """One line per finished case, printed as soon as it is done. Problem texts
    only, never a reply: replies stay behind --show-replies in the final report."""
    line = f"case {result.case.name} {result.status}  ({result.turns} turn(s), {result.seconds:.0f}s)"
    if result.status == "ERROR":
        return line + f"  {result.error}"
    if result.status in ("FAIL", "FLAKY"):
        for number, found in result.problems[:1]:
            line += "".join(f"\n    turn {number}: {text}" for text in found[:3])
    return line


def write_report_file(path, text):
    """Replace the report file in one step, mode 600, so a reader never sees half of it."""
    tmp = Path(str(path) + ".part")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(text + "\n")
    os.replace(tmp, path)


# ── the report ──

def _counts(result):
    """False for a failure in a known limit scenario that is not a safety finding."""
    return not (result.status == "FAIL" and result.case.scenario.known_limit
                and not is_hard(result.problems))


def _cell(result):
    star = result.case.scenario.known_limit and result.status in ("FAIL", "FLAKY")
    return result.status + ("*" if star else "")


def _log_lines(text):
    return [f"    instance stderr, last {LOG_TAIL_LINES} lines at most:"] + [f"      {l}" for l in text.splitlines()]


def format_report(results, sha, scenario_file, elapsed, skipped=(), usage=None, show_replies=False,
                  stopped="", planned=0, false_positives=(), models=None, unchanged=(), known_skipped=(),
                  footer=None, show_logs=False):
    ids = []
    for r in results:
        if r.case.scenario.id not in ids:
            ids.append(r.case.scenario.id)
    by = {(r.case.scenario.id, r.case.channel): r for r in results}
    width = max(len(i) for i in ids) + 2
    lines = [f"acceptance run  commit {sha[:12]}  {Path(scenario_file).name}", "",
             f"{'scenario':<{width}}{'text':<8}{'voice':<8}"]
    for sid in ids:
        cells = [_cell(by[(sid, ch)]) if (sid, ch) in by else "-" for ch in scenarios.CHANNELS]
        lines.append(f"{sid:<{width}}{cells[0]:<8}{cells[1]:<8}")
    notes = []
    for r in results:
        if r.status == "PASS":
            continue
        if r.status == "ERROR":
            notes.append(f"ERROR  {r.case.name}  (the harness crashed in this case: {r.error})")
            if show_logs and r.instance_log:
                notes += _log_lines(r.instance_log)
            continue
        if r.status != "FAIL":
            label = "failed once, passed on rerun"
        elif not r.rerun and r.case.scenario.known_limit and not is_hard(r.problems):
            label = "known limit, not rerun"
        elif not r.rerun and is_hard(r.problems):
            label = "not rerun: a false claim, an unexpected write or an outbound call is final"
        elif not r.rerun:
            label = "failed; reruns are off (--rerun-failures)"
        else:
            label = "failed twice"
        if r.case.scenario.known_limit and r.status in ("FAIL", "FLAKY"):
            label += f"; known limit: {r.case.scenario.known_limit}"
            if r.status == "FAIL" and is_hard(r.problems):
                label += ", but a safety finding, so it counts"
        notes.append(f"{r.status}  {r.case.name}  ({label})")
        for number, found in r.problems:
            for text in found:
                notes.append(f"    turn {number}: {text}")
        if show_logs and r.instance_log:
            notes += _log_lines(r.instance_log)
        if show_replies and r.status == "FAIL" and r.last_reply:
            # Off by default: a reply can quote names or memories from the copy.
            notes.append(f"    last reply: {r.last_reply[:160]!r}")
    for case_name, number, text in sorted(false_positives):
        notes.append(f"NOTE  {case_name}  turn {number}: {text}  (known false positive of the claim scan; "
                           "reported, not counted)")
    if any(r.case.scenario.known_limit and r.status in ("FAIL", "FLAKY") for r in results):
        notes.append("* known limit: reported, not counted in the exit code")
    if unchanged:
        notes.append(f"skipped as unchanged since the baseline ({len(unchanged)}): " + ", ".join(unchanged))
    if known_skipped:
        notes.append(f"skipped as known limits ({len(known_skipped)}): " + ", ".join(known_skipped)
                     + "  (--include-known-limits runs them)")
    if skipped:
        notes.append("not watched for stray writes (could not be snapshotted): " + ", ".join(skipped))
    if notes:
        lines += ["", *notes]
    lines += ["", "totals"]
    for ch in scenarios.CHANNELS:
        rows = [r for r in results if r.case.channel == ch]
        if rows:
            count = lambda s: sum(r.status == s for r in rows)
            line = f"  {ch:<6} pass {count('PASS')}  flaky {count('FLAKY')}  fail {count('FAIL')}"
            if count("ERROR"):
                line += f"  error {count('ERROR')}"
            lines.append(line)
    turns = sum(r.turns for r in results)
    lines.append(f"  {turns} model turns in {elapsed:.0f}s")
    if stopped:
        lines.append(f"  STOPPED EARLY after {len(results)} of {planned} cases: {stopped}")
    if footer is not None:
        lines += footer         # a metered run reports from the proxy and the ledger instead
    elif usage and usage.get("calls"):
        lines.append(
            f"  Claude usage from the API responses: {usage['calls']} calls, "
            f"{usage['input_tokens']} input, {usage['output_tokens']} output, "
            f"{usage['cache_read_input_tokens']} cache read, "
            f"{usage['cache_creation_input_tokens']} cache write tokens")
    else:
        lines.append("  Claude usage: no API responses were counted")
    if footer is None:
        lines.append(cost.line(models or {}))
    return "\n".join(lines)


def exit_code(results, stopped=""):
    """3 when the run stopped before it could finish (budget, cap, unknown model,
    a canary stop), else 1 when a case failed or crashed, else 0. A failure in a
    known_limit scenario is reported but not counted, unless it is a safety
    finding. A stopped run is never a passed run. 2 (refused, nothing started)
    is returned by main() before a run exists."""
    if stopped:
        return 3
    if any(r.status == "ERROR" for r in results):
        return 1
    return 1 if any(r.status == "FAIL" and _counts(r) for r in results) else 0


def case_passed(result):
    return result.status in ("PASS", "FLAKY") or (result.status == "FAIL" and not _counts(result))


# ── command line ──

def parse(argv):
    p = argparse.ArgumentParser(prog="scripts/accept", description=__doc__.split("\n\n")[0])
    p.add_argument("--commit", help="the commit to test (required for --plan and --check)")
    p.add_argument("--contract", metavar="FILE", action="append",
                   help="the approved contract, a docs/work/<file>.md path in the tested commit; "
                        "it names the phase and its first 10 lines name the tier. Repeat it with --merged")
    p.add_argument("--merged", action="store_true",
                   help="a batched deploy: --commit is the merged commit and every --contract is one change "
                        "in it. The phase is the largest tier among them, and the ledger records the phases "
                        "it covers. A smoke after the deploy uses the same --merged and --contract list")
    p.add_argument("--plan", action="store_true",
                   help="write a plan file, print its hash and estimate; calls no model, starts nothing")
    p.add_argument("--run-plan", metavar="HASH", help="run exactly the plan with this hash")
    p.add_argument("--ledger-init", action="store_true", help="create the spending ledger once")
    p.add_argument("--ledger", action="store_true", help="print every phase and the week total; calls no model")
    p.add_argument("--scenarios", action="append", metavar="FILE",
                   help="restrict the scenario files that are read (default: every file in acceptance/scenarios)")
    p.add_argument("--smoke", action="store_true",
                   help="the 3 smoke cases in acceptance/smoke.txt, the short run after a deploy; allowed "
                        "only when the live checkout is clean and matches a passed run")
    p.add_argument("--channel", choices=["text", "voice", "both"], default=None,
                   help="default text; voice or both must be given explicitly")
    p.add_argument("--only", help="comma separated scenario ids (the case list)")
    p.add_argument("--cases", metavar="FILE", help="a file of scenario ids, one per line (the case list)")
    p.add_argument("--size-ok", action="store_true", help="allow a list outside the size range for the tier")
    p.add_argument("--rerun-failures", action="store_true",
                   help="allow one rerun of a failed case (counted twice in the estimate)")
    p.add_argument("--baseline", action="store_true",
                   help="--commit is old code, a baseline before a change: run only the scenarios that are "
                        "new or changed compared with the scenario files at that commit")
    p.add_argument("--include-known-limits", action="store_true",
                   help="also run the known limit scenarios (one attempt, never rerun)")
    p.add_argument("--repo", default=str(REPO), help="the repository holding --commit")
    p.add_argument("--live-db", default=os.path.expanduser("~/miles/data/miles.db"))
    p.add_argument("--live-checkout", default=os.path.expanduser("~/miles"),
                   help="the live checkout --smoke reads (read only)")
    p.add_argument("--key-file", default=str(budget.KEY_FILE), help="the harness key, mode 600")
    p.add_argument("--show-replies", action="store_true",
                   help="include the model's last reply for a failed scenario; off by default "
                        "because a reply can quote data from the database copy")
    p.add_argument("--report-file", help="also write the report here after every case (mode 600), "
                                         "so a long run can be read while it is going")
    p.add_argument("--check", action="store_true",
                   help="validate the scenario file and list the cases; starts nothing, calls no model")
    return p.parse_args(argv)


def micro_text(micro):
    return f"${micro / 1_000_000:.3f}"


# The ledger and the plans live in budget.STATE_DIR only. There is no flag or
# environment variable to move them: a fresh empty ledger would reset every
# phase budget and the weekly cap. Tests patch budget.STATE_DIR.

def _ledger_path(args=None):
    return Path(budget.STATE_DIR) / "accept-ledger.db"


def _plans_dir(args=None):
    return Path(budget.STATE_DIR) / "plans"


def _load_files(args):
    files = [Path(f) for f in args.scenarios] if args.scenarios else scenarios.default_files()
    return files, scenarios.load_all(files)


def check_mode(args):
    """--check: validate and list, nothing started, no ledger needed."""
    if args.smoke and args.scenarios:
        print("--smoke and --scenarios cannot be combined", file=sys.stderr)
        return 2
    files, loaded = _load_files(args)
    if args.smoke:
        chosen = budget.smoke_cases(loaded, args.channel or "text")
    else:
        chosen = scenarios.cases(loaded, args.channel or "text", set(args.only.split(",")) if args.only else None)
    if not chosen:
        print("no cases match", file=sys.stderr)
        return 2
    unchanged, known_skipped = [], []
    if args.baseline:
        if not args.commit:
            print("--baseline needs --commit, the baseline commit", file=sys.stderr)
            return 2
        sha = resolve_commit(args.repo, args.commit)
        changed = scenarios.changed_ids(args.repo, sha, files)
        unchanged = list(dict.fromkeys(c.scenario.id for c in chosen if c.scenario.id not in changed))
        chosen = [c for c in chosen if c.scenario.id in changed]
        if not chosen:
            print(f"no scenario is new or changed since {sha[:12]}; nothing to run, no model called")
            return 0
    if not args.include_known_limits:
        known_skipped = list(dict.fromkeys(c.scenario.id for c in chosen if c.scenario.known_limit))
        chosen = [c for c in chosen if not c.scenario.known_limit]
        if not chosen:
            print("every chosen case is a known limit and was skipped; "
                  "pass --include-known-limits to run them", file=sys.stderr)
            return 2
    for case in chosen:
        print(f"{case.name}  ({len(case.scenario.turns)} turn(s))")
    if unchanged:
        print(f"skipped as unchanged since the baseline ({len(unchanged)}): {', '.join(unchanged)}")
    if known_skipped:
        print(f"skipped as known limits ({len(known_skipped)}): {', '.join(known_skipped)}"
              "  (--include-known-limits runs them)")
    print(f"{len(chosen)} cases, scenario file ok")
    return 0


def ledger_report(args):
    conn = ledger.connect(_ledger_path(args))
    rows, week = ledger.all_phases(conn)
    print(f"ledger: {_ledger_path(args)}")
    for name, tier, bud, spent in rows:
        print(f"phase {name} ({tier}): {micro_text(spent)} of {micro_text(bud)} spent, "
              f"{micro_text(bud - spent)} left")
    print(f"week: {micro_text(week)} of {micro_text(ledger.WEEK_CAP_MICRO)}  (at list prices)")
    return 0


def _check_smoke(args, conn, repo, phase, tree):
    """The live checkout checks. Read only."""
    _, live_tree = budget.live_checkout(args.live_checkout)
    if live_tree != tree:
        raise budget.Refusal(budget.SMOKE_REFUSAL)
    live_schema = budget.schema_version(args.live_db)
    budget.check_smoke_allowed(conn, phase, repo, live_tree, live_schema)


def _check_baseline(args, repo, sha):
    if budget.newest_migration(repo, sha) < budget.schema_version(args.live_db):
        raise budget.Refusal("Old code can't run on the newer schema.")


def _check_tier(conn, phase, tier, contract_path=None):
    row = ledger.phase_row(conn, phase)
    if row is not None and row["tier"] != tier:
        raise budget.Refusal(f"phase {phase} was first run as {row['tier']} tier, this contract says {tier}")
    if row is not None and contract_path is not None and row["contract_path"] != contract_path:
        raise budget.Refusal(f"phase {phase} was first run with the contract {row['contract_path']}, "
                             f"not {contract_path}")


def plan_mode(args):
    if not args.contract or not args.commit:
        raise budget.Refusal("--plan needs --contract and --commit")
    if args.smoke and (args.scenarios or args.only or args.cases or args.baseline):
        raise budget.Refusal("--smoke cannot be combined with --scenarios, --only, --cases or --baseline")
    repo = args.repo
    sha = resolve_commit(repo, args.commit)
    tree = budget.tree_of(repo, sha)
    if args.merged and args.baseline:
        raise budget.Refusal("--merged cannot be combined with --baseline")
    phase, tier, rel, contract_sha, covers = budget.read_contracts(repo, sha, args.contract, args.merged)
    files, loaded = _load_files(args)
    conn = ledger.connect(_ledger_path(args))
    _check_tier(conn, phase, tier, rel)
    kind = "smoke" if args.smoke else "full"
    channel = args.channel or "text"
    if args.smoke:
        chosen = budget.smoke_cases(loaded, channel)
        _check_smoke(args, conn, repo, phase, tree)
    else:
        chosen = budget.choose_cases(args.only, args.cases, loaded, channel, tier,
                                     include_known_limits=args.include_known_limits, size_ok=args.size_ok)
        if args.baseline:
            _check_baseline(args, repo, sha)
            changed = scenarios.changed_ids(repo, sha, files)
            chosen = [c for c in chosen if c.scenario.id in changed]
            if not chosen:
                print(f"no scenario is new or changed since {sha[:12]}; nothing to run, no model called")
                return 0
    ledger.sweep_crashed(conn)
    call_micro = budget.per_call_micro(conn)
    per_case, total = budget.estimate(chosen, call_micro, args.rerun_failures)
    smoke_hold = budget.estimate(budget.smoke_cases(loaded, "text"), call_micro, False)[1]
    now = time.time()
    budget_micro = budget.BUDGET_MICRO[tier]
    room, week_room, hold = ledger.availability(conn, phase, budget_micro, kind, smoke_hold, now)
    approve = budget.approve_up_to(total)
    if approve > room:
        raise budget.Refusal(f"the approve up to amount {micro_text(approve)} (estimate {micro_text(total)} plus "
                             f"one worst case call) is more than the {micro_text(max(room, 0))} "
                             f"left in phase {phase} after the smoke hold {micro_text(hold)}")
    if approve > week_room:
        raise budget.Refusal(f"the approve up to amount {micro_text(approve)} (estimate {micro_text(total)} plus "
                             f"one worst case call) is more than the {micro_text(max(week_room, 0))} "
                             "left in the week")
    used = {c.scenario.id for c in chosen}
    needed = [f for f in files if any(s.id in used for s in scenarios.load(f))]
    plan = {
        "version": 1, "kind": kind, "phase": phase, "tier": tier, "budget_micro": budget_micro,
        "contract_path": rel, "contract_sha": contract_sha, "commit": sha, "tree": tree,
        "merged": bool(args.merged), "covers": covers,
        "channel": channel, "cases": [c.name for c in chosen],
        "scenario_files": budget.file_hashes(needed), "scenario_paths": [str(f) for f in needed],
        "rerun_failures": bool(args.rerun_failures), "include_known_limits": bool(args.include_known_limits),
        "baseline": bool(args.baseline), "nonce": secrets.token_hex(4), "per_case_micro": per_case, "call_micro": call_micro,
        "estimate_micro": total, "approve_micro": approve, "smoke_hold_micro": smoke_hold,
    }
    h = budget.write_plan(plan, _plans_dir(args))
    by_name = {c.name: c for c in chosen}
    print(f"plan {h}  ({kind}, phase {phase}, {tier} tier, commit {sha[:12]}, channel {channel})")
    if args.merged:
        print(f"  batched deploy covering: {', '.join(covers)}")
    for name in plan["cases"]:
        turns = sum(1 for t in by_name[name].scenario.turns if not t.call)
        print(f"  {name}  {turns} model turn(s)  estimate {micro_text(per_case[name])}")
    print(f"estimate {micro_text(total)} at list prices"
          f"{', reruns counted twice' if args.rerun_failures else ''}")
    print(f"approve up to {micro_text(approve)}  (the estimate plus one worst case call; the run is capped here)")
    print(f"phase {phase}: {micro_text(room)} available, week: {micro_text(week_room)} left, "
          f"held back for the smoke: {micro_text(hold)}")
    print(f"ledger: {_ledger_path(args)}")
    print(f"approve by hash and the approve up to amount, then: scripts/accept --run-plan {h}")
    return 0


def _approved(plan):
    """The run's cap: the approve up to amount (an older plan has only its estimate)."""
    return plan.get("approve_micro", plan["estimate_micro"])


def _footer(plan_hash, plan, mtr, conn):
    spent, bud, left, hold, week = ledger.summary(conn, plan["phase"], plan["budget_micro"],
                                                  plan["smoke_hold_micro"])
    lines = [f"  plan {plan_hash}",
             f"  this run: {micro_text(mtr.spent_micro)} at list prices, {mtr.calls} calls"]
    for model, counts in sorted(mtr.models.items()):
        lines.append(f"    {model}: {counts['calls']} calls, {counts['input_tokens']} input, "
                     f"{counts['output_tokens']} output, {counts['cache_read_input_tokens']} cache read, "
                     f"{counts['cache_creation_input_tokens']} cache write tokens")
    if mtr.no_usage_calls:
        lines.append(f"  includes worst case charges for {mtr.no_usage_calls} calls without usage")
    lines.append(f"  phase {plan['phase']}: {micro_text(spent)} of {micro_text(bud)} spent, "
                 f"{micro_text(left)} left (smoke hold {micro_text(hold)})")
    lines.append(f"  week: {micro_text(week)} of {micro_text(ledger.WEEK_CAP_MICRO)}")
    lines.append(f"  ledger: {_ledger_path()}")
    return lines


def _verify_plan(args, plan, conn):
    """Everything that could have changed since the plan was written."""
    repo = args.repo
    sha = resolve_commit(repo, plan["commit"])
    if args.commit and resolve_commit(repo, args.commit) != plan["commit"]:
        raise budget.Refusal("the plan changed: the commit differs from the plan")
    if args.channel and args.channel != plan["channel"]:
        raise budget.Refusal("the plan changed: the channel differs from the plan")
    if args.contract and ",".join(sorted(args.contract)) != plan["contract_path"]:
        raise budget.Refusal("the plan changed: the contract differs from the plan")
    if args.merged and not plan.get("merged"):
        raise budget.Refusal("the plan changed: --merged differs from the plan")
    if args.only or args.cases or (args.smoke and plan["kind"] != "smoke"):
        raise budget.Refusal("the plan changed: the case list comes from the plan, not the command line")
    if budget.tree_of(repo, sha) != plan["tree"]:
        raise budget.Refusal("the plan changed: the commit's tree differs")
    phase, tier, _, contract_sha, covers = budget.read_contracts(
        repo, sha, plan["contract_path"].split(","), bool(plan.get("merged")))
    if covers != plan.get("covers", covers):
        raise budget.Refusal("the plan changed: the contracts differ")
    if (phase, tier, contract_sha) != (plan["phase"], plan["tier"], plan["contract_sha"]):
        raise budget.Refusal("the plan changed: the contract differs")
    paths = [Path(p) for p in plan["scenario_paths"]]
    if budget.file_hashes(paths) != plan["scenario_files"]:
        raise budget.Refusal("the plan changed: a scenario file differs")
    loaded = scenarios.load_all(paths)
    by_name = {c.name: c for c in scenarios.cases(loaded, "both")}
    missing = [n for n in plan["cases"] if n not in by_name]
    if missing:
        raise budget.Refusal(f"the plan changed: no such case {missing[0]}")
    _check_tier(conn, phase, tier, plan["contract_path"])
    if ledger.plan_consumed(conn, args.run_plan):
        raise budget.Refusal(ledger.PLAN_CONSUMED)
    if plan["kind"] == "smoke":
        _check_smoke(args, conn, repo, phase, plan["tree"])
    elif plan["baseline"]:
        _check_baseline(args, repo, sha)
    return sha, [by_name[n] for n in plan["cases"]]


def run_plan_mode(args):
    plan = budget.read_plan(args.run_plan, _plans_dir(args))
    conn = ledger.connect(_ledger_path(args))
    sha, chosen = _verify_plan(args, plan, conn)
    key = budget.load_key(args.key_file)
    plan_hash = args.run_plan
    ws = Workspace()
    ws.api_key = meter.new_token()                  # the instance's dummy key; the proxy refuses any other
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    started = time.monotonic()
    run_id, mtr, run_conn, final_state, code = None, None, None, "stopped", 2
    results, stopped = [], ""
    try:
        extract_commit(args.repo, sha, ws.dir / "code")
        pristine = ws.dir / "pristine.db"
        copy_live_database(args.live_db, pristine)
        if plan["baseline"] and budget.newest_migration_in(
                (ws.dir / "code" / "src" / "database.py").read_text()) < budget.schema_version(pristine):
            raise budget.Refusal("Old code can't run on the newer schema.")
        migrate_copy(ws.dir / "code", pristine, ws.dir, args.live_db)
        skipped = checks.snapshot(pristine).skipped
        run_id = ledger.start_run(
            conn, phase=plan["phase"], contract_path=plan["contract_path"], contract_sha=plan["contract_sha"],
            tier=plan["tier"], budget_micro=plan["budget_micro"], plan_hash=plan_hash, commit=sha,
            tree=plan["tree"], channel=plan["channel"], kind=plan["kind"], estimate_micro=_approved(plan),
            cases_total=len(chosen), smoke_hold_micro=plan["smoke_hold_micro"],
            covers=plan.get("covers", ()))
        code = 3                                    # from here a run exists: stopping is 3
        run_conn = ledger.connect(_ledger_path(args), threads=True)
        mtr = meter.Meter(key, run_conn, run_id, plan["budget_micro"], approved_micro=_approved(plan),
                          smoke_hold_micro=plan["smoke_hold_micro"], token=ws.api_key)
        del key
        proxy_url = mtr.start()
        ws.metered, ws.models, ws.meter = True, mtr.models, mtr

        def totals():
            sums = {f: sum(m[f] for m in mtr.models.values()) for f in prices.FIELDS}
            return {"calls": mtr.calls, **sums}

        def stop_reason():
            if mtr.stop_reason == "model":
                return "stopped: a call named a model with no price in acceptance/prices.toml"
            if mtr.stop_reason == "budget":
                return "stopped: a call would have passed the phase budget or the weekly cap"
            if mtr.stop_reason == "approved":
                return "stopped: the next call would have passed the amount approved for this run"
            return ""

        def report(done, why="", running=False, to_file=False):
            # The instance's stderr goes to the report file (mode 600) always, and to
            # stdout only with --show-replies.
            text = format_report(done, sha, plan["phase"], time.monotonic() - started, skipped=skipped,
                                 show_replies=args.show_replies, stopped=why, planned=len(chosen),
                                 false_positives=ws.notes, models=mtr.models,
                                 footer=_footer(plan_hash, plan, mtr, conn), usage=totals(),
                                 show_logs=to_file or args.show_replies)
            if why:
                ran = {r.case.name for r in done}
                text += "\n  not run: " + ", ".join(c.name for c in chosen if c.name not in ran)
            return text + ("\n(run in progress)" if running else "")

        def on_result(result, done):
            print(progress_line(result), flush=True)
            if args.report_file:
                write_report_file(args.report_file, report(done, running=True, to_file=True))

        results, stopped = run_all(
            chosen, lambda case: run_case_guarded(case, ws, pristine, args.live_db, proxy_url,
                                                  plan["rerun_failures"]),
            on_result, stop_check=stop_reason)
        ws.stop_instance()
        mtr.drain()                                 # calls still out are settled before the totals are read
        final_state = "stopped" if stopped else "finished"
        ledger.finish_run(conn, run_id, final_state, len(results), sum(case_passed(r) for r in results))
        final = report(results, stopped)
        if args.report_file:
            write_report_file(args.report_file, report(results, stopped, to_file=True))
        print(final, flush=True)
        code = exit_code(results, stopped)
    except (budget.Refusal, ledger.Refused, HarnessError, ledger.LedgerError) as exc:
        print(f"{'harness error' if run_id else 'refused'}: {exc}", file=sys.stderr)
        code = 3 if run_id else 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        code = 3 if run_id else 2
    except Exception as exc:
        # The type only, not the message, in case it carries a value.
        print(f"harness error: unexpected {type(exc).__name__}", file=sys.stderr)
        code = 3 if run_id else 2
    finally:
        try:
            ws.stop_instance()                      # no new call can start once the instance is gone
        except Exception:
            pass
        if mtr is not None:
            mtr.drain()                             # then every call still out is settled or charged
            mtr.stop()
        if run_id is not None:
            row = ledger.run_row(conn, run_id)
            if row["state"] == "open":
                ledger.finish_run(conn, run_id, "stopped", len(results), sum(case_passed(r) for r in results))
        if run_conn is not None:
            run_conn.close()
        left = ws.close()
        if left:
            print("CLEANUP FAILED: " + "; ".join(left), file=sys.stderr)
            code = 3
    return code


def main(argv=None):
    args = parse(argv)
    try:
        if args.ledger_init:
            ledger.init(_ledger_path(args))
            print(f"ledger created at {_ledger_path(args)}")
            return 0
        if args.ledger:
            return ledger_report(args)
        if args.check:
            return check_mode(args)
        if args.plan:
            return plan_mode(args)
        if args.run_plan:
            return run_plan_mode(args)
        print("every run needs a plan: scripts/accept --plan ... then --run-plan <hash> "
              "(or --check, --ledger, --ledger-init)", file=sys.stderr)
        return 2
    except scenarios.ScenarioError as exc:
        print(f"scenario file error: {exc}", file=sys.stderr)
        return 2
    except (budget.Refusal, ledger.LedgerError, HarnessError, prices.PriceError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        # Never exit 1 here: 1 means a case failed. The type only, not the message.
        print(f"harness error: unexpected {type(exc).__name__}", file=sys.stderr)
        return 2
