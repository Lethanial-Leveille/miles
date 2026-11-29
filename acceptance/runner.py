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

What it spends on the model is kept down three ways:
  --baseline          the --commit is old code, a baseline before a change: run
                      only the scenarios that are new or changed compared with
                      the scenario files as they were at that commit. Nothing
                      left means nothing runs, no model call, exit 0.
  known limit cases   skipped unless --include-known-limits is given.
  --max-cost DOLLARS  stop early (exit 2) once the run's cost at list prices
                      passes it, default 1.00. Checked after each case, so a run
                      can overshoot by at most one case. The report ends with
                      the cost line.

Exit codes: 0 all passed (flaky allowed), 1 a scenario failed, 2 harness or
setup error, a case that crashed, or a run stopped early, 3 cleanup left
something behind.
"""
import argparse
import collections
import io
import json
import os
import re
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

from . import checks, cost, scenarios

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


def write_key_file(env_file, dest):
    """Copy only the Anthropic key into a mode 600 file. Never printed: only its
    length is checked."""
    value = os.environ.get("ANTHROPIC_API_KEY", "")
    path = Path(env_file)
    if not value and path.is_file():
        for line in path.read_text().splitlines():
            name, _, rest = line.partition("=")
            if name.strip() == "ANTHROPIC_API_KEY":
                value = rest.strip().strip('"').strip("'")
    if len(value) < 20:
        raise HarnessError("no Anthropic key found in the environment or the env file")
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(value)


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


def child_env(root, port, live_db, token_path, key_file, case_db):
    """The whole environment of the temporary instance. Nothing else is passed in."""
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(root / "home"),
        "PYTHONUSERBASE": os.environ.get("PYTHONUSERBASE") or _user_base(),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(root / "code" / "acceptance_pkg"),
        "ACCEPT_ROOT": str(root / "code"),
        "ACCEPT_PORT": str(port),
        "ACCEPT_LIVE_DB": str(live_db),
        "ACCEPT_TOKEN_FILE": str(token_path),
        "ACCEPT_KEY_FILE": str(key_file),
        "MILES_DB_PATH": str(case_db),
        # src/embeddings.py:get_model() loads the sentence-transformers model on the
        # first memory lookup. HOME is redirected, so without these the model would
        # not be found and the app would try huggingface.co. Read the Pi's own
        # cache, and never go to the network.
        "HF_HOME": os.path.join(os.path.expanduser("~"), ".cache", "huggingface"),
        "HF_HUB_OFFLINE": "1",
    }


class Instance:
    def __init__(self, ws, live_db, key_file, case_db):
        self.ws = ws
        self.port = _free_port()
        ws.port = self.port
        self.token_path = ws.dir / f"accept-{uuid.uuid4().hex}.token"
        self.token = write_token_file(self.token_path)
        root = ws.dir
        home = root / "home"
        home.mkdir(exist_ok=True)
        env = child_env(root, self.port, live_db, self.token_path, key_file, case_db)
        log = open(root / "instance.log", "ab")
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
        usage = dict(out["usage"])
        for model, counts in usage.pop("models", {}).items():
            self.ws.models.setdefault(model, collections.Counter()).update(counts)
        self.ws.usage.update(usage)
        return out["outbox"], out["spoken"]


def _user_base():
    import site
    return site.getuserbase()


# ── running cases ──

def play_case(case, ws, pristine, live_db, key_file):
    """One attempt. Returns (problems, last reply, turns played)."""
    case_db = ws.dir / "case.db"
    shutil.copyfile(pristine, case_db)
    problems, last_reply, played = [], "", 0
    instance = None
    try:
        # Reset and seed before the instance exists, so startup work never races it.
        prepare_database(case_db, case.scenario)
        instance = Instance(ws, live_db, key_file, case_db)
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
                problems.append((number, [f"HTTP {exc.code} from the instance"]))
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


def run_case(case, ws, pristine, live_db, key_file):
    """Run, and on a plain failure run once more on a fresh instance and
    database (not for a known limit case: one attempt). A safety failure (false claim, unexpected write, outbound call)
    is final at once: a pass on rerun would not make it safe."""
    started = time.monotonic()
    result = CaseResult(case)
    problems, reply, played = play_case(case, ws, pristine, live_db, key_file)
    result.turns += played
    if not problems:
        result.status = "PASS"
    elif case.scenario.known_limit:
        # A known limit is a recorded gap, so a second attempt would only spend
        # model turns to confirm it. One attempt, and the failure is final.
        result.status, result.problems, result.last_reply, result.rerun = "FAIL", problems, reply, False
    elif is_hard(problems):
        result.status, result.problems, result.last_reply, result.rerun = "FAIL", problems, reply, False
    else:
        first = problems
        problems, reply, played = play_case(case, ws, pristine, live_db, key_file)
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


def run_case_guarded(case, ws, pristine, live_db, key_file):
    """run_case, except that a crash inside one case becomes an ERROR result for
    that case and the run goes on. A HarnessError (the setup itself is wrong) and
    Ctrl-C still stop everything."""
    started = time.monotonic()
    try:
        return run_case(case, ws, pristine, live_db, key_file)
    except (HarnessError, KeyboardInterrupt):
        raise
    except Exception as exc:
        return CaseResult(case, "ERROR", error=error_summary(exc), seconds=time.monotonic() - started)


def outbound_signatures(result):
    """The unexpected outbound calls in a result, as comparable strings."""
    return {text for _, found in result.problems for text in found
            if str(text).startswith("unexpected outbound")}


def run_all(chosen, run_one, on_result=None, cost_so_far=None, max_cost=None):
    """Run the cases in order. The first one is the canary: if it makes an
    unexpected outbound call the run stops at once, and so it does when any later
    case repeats an outbound call an earlier case already made. Such a call is a
    problem with the environment of the instance, so every further case would
    fail the same way and cost model turns. Returns (results, stop reason or "").

    `run_one(case)` returns a CaseResult; `on_result(result, results)` is called
    after each one, for progress and the incremental report. `cost_so_far()`
    returns the run's cost in dollars; with `max_cost` the run stops once it has
    passed the cap."""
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
        # Checked per case, not per turn, so a run can overshoot the cap by at
        # most the one case that was running when it was passed.
        if cost_so_far is not None and max_cost is not None:
            spent = cost_so_far()
            if spent > max_cost:
                return results, f"spending cap: ${spent:.2f} passed the ${max_cost:.2f} limit (--max-cost)"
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


def format_report(results, sha, scenario_file, elapsed, skipped=(), usage=None, show_replies=False,
                  stopped="", planned=0, false_positives=(), models=None, unchanged=(), known_skipped=()):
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
            continue
        if r.status != "FAIL":
            label = "failed once, passed on rerun"
        elif not r.rerun and r.case.scenario.known_limit and not is_hard(r.problems):
            label = "known limit, not rerun"
        elif not r.rerun:
            label = "not rerun: a false claim, an unexpected write or an outbound call is final"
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
    if usage and usage.get("calls"):
        lines.append(
            f"  Claude usage from the API responses: {usage['calls']} calls, "
            f"{usage['input_tokens']} input, {usage['output_tokens']} output, "
            f"{usage['cache_read_input_tokens']} cache read, "
            f"{usage['cache_creation_input_tokens']} cache write tokens")
    else:
        lines.append("  Claude usage: no API responses were counted")
    lines.append(cost.line(models or {}))
    return "\n".join(lines)


def exit_code(results, stopped=""):
    """2 when the harness itself crashed in a case or stopped early (the result
    is incomplete or cannot be trusted), else 1 for a failed scenario, else 0.
    A failure in a known_limit scenario is reported but not counted, unless it
    is a safety finding."""
    if stopped or any(r.status == "ERROR" for r in results):
        return 2
    return 1 if any(r.status == "FAIL" and _counts(r) for r in results) else 0


# ── command line ──

def _positive_dollars(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of dollars")
    if not value > 0:           # also rejects nan
        raise argparse.ArgumentTypeError("must be more than 0")
    return value


def parse(argv):
    p = argparse.ArgumentParser(prog="scripts/accept", description=__doc__.split("\n\n")[0])
    p.add_argument("--commit", help="the commit to test (required unless --check)")
    p.add_argument("--scenarios", action="append", metavar="FILE",
                   help="a scenario file; repeat it to run several (the touched feature's file plus "
                        "core.toml). Default: every file in acceptance/scenarios, core first")
    p.add_argument("--smoke", action="store_true",
                   help="only acceptance/scenarios/core.toml, the short set run after a deploy")
    p.add_argument("--channel", choices=["text", "voice", "both"], default="both")
    p.add_argument("--only", help="comma separated scenario ids")
    p.add_argument("--baseline", action="store_true",
                   help="--commit is old code, a baseline before a change: run only the scenarios that are "
                        "new or changed compared with the scenario files at that commit")
    p.add_argument("--include-known-limits", action="store_true",
                   help="also run the known limit scenarios, skipped by default (one attempt, never rerun)")
    p.add_argument("--max-cost", type=_positive_dollars, default=1.00, metavar="DOLLARS",
                   help="stop the run once its cost at list prices passes this (default 1.00)")
    p.add_argument("--repo", default=str(REPO), help="the repository holding --commit")
    p.add_argument("--live-db", default=os.path.expanduser("~/miles/data/miles.db"))
    p.add_argument("--env-file", default=os.path.expanduser("~/miles/.env"))
    p.add_argument("--show-replies", action="store_true",
                   help="include the model's last reply for a failed scenario; off by default "
                        "because a reply can quote data from the database copy")
    p.add_argument("--report-file", help="also write the report here after every case (mode 600), "
                                         "so a long run can be read while it is going")
    p.add_argument("--check", action="store_true",
                   help="validate the scenario file and list the cases; starts nothing, calls no model")
    return p.parse_args(argv)


def _cost_so_far(ws):
    """After an interrupt or an error, what the cases that did run cost."""
    if ws is not None and ws.models:
        print(cost.line(ws.models).strip() + " (so far)", file=sys.stderr)


def main(argv=None):
    args = parse(argv)
    try:
        if args.smoke and args.scenarios:
            print("--smoke and --scenarios cannot be combined", file=sys.stderr)
            return 2
        files = ([scenarios.CORE_FILE] if args.smoke
                 else [Path(f) for f in args.scenarios] if args.scenarios else scenarios.default_files())
        label = " + ".join(Path(f).name for f in files)
        loaded = scenarios.load_all(files)
    except scenarios.ScenarioError as exc:
        print(f"scenario file error: {exc}", file=sys.stderr)
        return 2
    chosen = scenarios.cases(loaded, args.channel, set(args.only.split(",")) if args.only else None)
    if not chosen:
        print("no cases match", file=sys.stderr)
        return 2
    unchanged, baseline_sha = [], ""
    if args.baseline:
        if not args.commit:
            print("--baseline needs --commit, the baseline commit", file=sys.stderr)
            return 2
        try:
            baseline_sha = resolve_commit(args.repo, args.commit)
            changed = scenarios.changed_ids(args.repo, baseline_sha, files)
        except HarnessError as exc:
            print(f"harness error: {exc}", file=sys.stderr)
            return 2
        unchanged = list(dict.fromkeys(c.scenario.id for c in chosen if c.scenario.id not in changed))
        chosen = [c for c in chosen if c.scenario.id in changed]
        if not chosen:
            print(f"no scenario is new or changed since {baseline_sha[:12]}; nothing to run, no model called")
            return 0
    known_skipped = []
    if not args.include_known_limits:
        known_skipped = list(dict.fromkeys(c.scenario.id for c in chosen if c.scenario.known_limit))
        chosen = [c for c in chosen if not c.scenario.known_limit]
        if not chosen:
            print("every chosen case is a known limit and was skipped; "
                  "pass --include-known-limits to run them", file=sys.stderr)
            return 2
    if args.check:
        for case in chosen:
            print(f"{case.name}  ({len(case.scenario.turns)} turn(s))")
        if unchanged:
            print(f"skipped as unchanged since the baseline ({len(unchanged)}): {', '.join(unchanged)}")
        if known_skipped:
            print(f"skipped as known limits ({len(known_skipped)}): {', '.join(known_skipped)}"
                  "  (--include-known-limits runs them)")
        print(f"{len(chosen)} cases, scenario file ok")
        return 0
    if not args.commit:
        print("--commit is required", file=sys.stderr)
        return 2

    ws = None
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    code = 0
    started = time.monotonic()
    try:
        sha = resolve_commit(args.repo, args.commit)
        ws = Workspace()
        extract_commit(args.repo, sha, ws.dir / "code")
        pristine = ws.dir / "pristine.db"
        copy_live_database(args.live_db, pristine)
        key_file = ws.dir / "anthropic.key"
        write_key_file(args.env_file, key_file)
        skipped = checks.snapshot(pristine).skipped

        def report(results, stopped=""):
            return format_report(results, sha, label, time.monotonic() - started,
                                 skipped=skipped, usage=dict(ws.usage), show_replies=args.show_replies,
                                 stopped=stopped, planned=len(chosen), false_positives=ws.notes,
                                 models=ws.models, unchanged=unchanged, known_skipped=known_skipped)

        def on_result(result, results):
            print(progress_line(result), flush=True)
            if args.report_file:
                write_report_file(args.report_file, report(results) + "\n(run in progress)")

        results, stopped = run_all(
            chosen, lambda case: run_case_guarded(case, ws, pristine, args.live_db, key_file), on_result,
            cost_so_far=lambda: cost.total(ws.models)[0], max_cost=args.max_cost)
        final = report(results, stopped)
        if args.report_file:
            write_report_file(args.report_file, final)
        print(final, flush=True)
        code = exit_code(results, stopped)
    except HarnessError as exc:
        print(f"harness error: {exc}", file=sys.stderr)
        _cost_so_far(ws)
        code = 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        _cost_so_far(ws)
        code = 2
    except Exception as exc:
        # Never exit 1 here: 1 means a scenario failed. The type only, not the
        # message, in case it carries a value.
        print(f"harness error: unexpected {type(exc).__name__}", file=sys.stderr)
        _cost_so_far(ws)
        code = 2
    finally:
        if ws is not None:
            left = ws.close()
            if left:
                print("CLEANUP FAILED: " + "; ".join(left), file=sys.stderr)
                code = 3
    return code
