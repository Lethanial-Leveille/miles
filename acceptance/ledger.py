"""The spending ledger: a locked SQLite file, in integer microdollars.

Every change is one BEGIN IMMEDIATE transaction, so two runs cannot both spend
the same remainder. A run is written (state open, with its estimate) before its
proxy starts, so a second run already sees the first one's reservation.

A run counts toward its phase and the week as:
  finished or stopped   what it spent
  open or crashed       the larger of its estimate and what it spent
An open run whose process is gone becomes crashed the next time anyone looks.
A missing, unreadable, locked or wrongly shaped ledger is an error, never an
empty ledger.
"""
import os
import sqlite3
import stat
import time
from pathlib import Path

WEEK_CAP_MICRO = 2_000_000          # $2.00 in any rolling 7 days
WEEK_S = 7 * 24 * 3600
SCHEMA_VERSION = 1
DEFAULT_PATH = Path.home() / ".local" / "state" / "miles" / "accept-ledger.db"
STATES = ("open", "finished", "stopped", "crashed")

_SCHEMA = """
CREATE TABLE phases (
    name TEXT PRIMARY KEY, contract_path TEXT NOT NULL, contract_sha TEXT NOT NULL,
    tier TEXT NOT NULL CHECK (tier IN ('Small','Medium','Large')),
    budget_micro INTEGER NOT NULL, created_at REAL NOT NULL);
CREATE TABLE runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, phase TEXT NOT NULL REFERENCES phases(name),
    plan_hash TEXT NOT NULL, "commit" TEXT NOT NULL, tree TEXT NOT NULL, channel TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'full' CHECK (kind IN ('full','smoke')),
    pid INTEGER, started_at REAL NOT NULL, ended_at REAL,
    state TEXT NOT NULL CHECK (state IN ('open','finished','stopped','crashed')),
    estimate_micro INTEGER NOT NULL, spent_micro INTEGER NOT NULL DEFAULT 0,
    cases_total INTEGER NOT NULL, cases_run INTEGER NOT NULL DEFAULT 0, passed INTEGER NOT NULL DEFAULT 0,
    covers TEXT NOT NULL DEFAULT '');
CREATE TABLE calls (
    run_id INTEGER NOT NULL REFERENCES runs(id), at REAL NOT NULL, model TEXT NOT NULL,
    cost_micro INTEGER NOT NULL, had_usage INTEGER NOT NULL);
"""
_EXPECTED = {
    "phases": {"name", "contract_path", "contract_sha", "tier", "budget_micro", "created_at"},
    "runs": {"id", "phase", "plan_hash", "commit", "tree", "channel", "kind", "pid", "started_at",
             "ended_at", "state", "estimate_micro", "spent_micro", "cases_total", "cases_run", "passed", "covers"},
    "calls": {"run_id", "at", "model", "cost_micro", "had_usage"},
}


class LedgerError(Exception):
    """The ledger cannot be used. The run is refused (exit 2)."""


class Refused(LedgerError):
    """A run was refused by the ledger's budget rules."""


def init(path=DEFAULT_PATH):
    """Create the ledger once, file mode 600 in a folder at 700."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise LedgerError("the ledger already exists; --ledger-init creates it once")
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    conn = sqlite3.connect(path, timeout=30, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        for statement in _SCHEMA.split(";"):
            if statement.strip():
                conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.execute("COMMIT")
    except sqlite3.Error as exc:
        raise LedgerError(f"could not create the ledger: {type(exc).__name__}")
    finally:
        conn.close()
    os.chmod(path, 0o600)


def connect(path=DEFAULT_PATH, threads=False):
    """Open an existing ledger and check its shape. threads=True is for the
    proxy, whose handler threads share one connection (under its own lock)."""
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise LedgerError("the ledger is missing: run --ledger-init once")
    if not os.access(path, os.R_OK | os.W_OK):
        raise LedgerError("the ledger is not readable and writable")
    try:
        conn = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=not threads)
        conn.row_factory = sqlite3.Row
        if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            raise LedgerError("the ledger has a bad schema version")
        for table, columns in _EXPECTED.items():
            found = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
            if found != columns:
                raise LedgerError(f"the ledger has a bad schema ({table})")
    except sqlite3.OperationalError as exc:
        raise LedgerError(f"the ledger is locked or unreadable: {type(exc).__name__}")
    except sqlite3.DatabaseError as exc:
        raise LedgerError(f"the ledger is not a database: {type(exc).__name__}")
    return conn


class _Txn:
    """BEGIN IMMEDIATE ... COMMIT, rolled back on any error."""
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        try:
            self.conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise LedgerError(f"the ledger is locked: {type(exc).__name__}")
        return self.conn

    def __exit__(self, kind, value, tb):
        self.conn.execute("ROLLBACK" if kind else "COMMIT")
        return False


def _pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_crashed(conn, now=None, alive=_pid_alive):
    """Open runs whose process is gone become crashed."""
    now = time.time() if now is None else now
    with _Txn(conn):
        for row in conn.execute("SELECT id, pid FROM runs WHERE state = 'open'").fetchall():
            if not alive(row["pid"]):
                conn.execute("UPDATE runs SET state='crashed', ended_at=? WHERE id=?", (now, row["id"]))


COUNTED = ("CASE WHEN state IN ('open','crashed') THEN MAX(estimate_micro, spent_micro) "
           "ELSE spent_micro END")


def phase_counted(conn, phase, exclude_run=None):
    return conn.execute(f"SELECT COALESCE(SUM({COUNTED}),0) FROM runs WHERE phase=? AND id IS NOT ?",
                        (phase, exclude_run)).fetchone()[0]


def week_counted(conn, now, exclude_run=None):
    return conn.execute(f"SELECT COALESCE(SUM({COUNTED}),0) FROM runs "
                        "WHERE started_at > ? AND id IS NOT ?", (now - WEEK_S, exclude_run)).fetchone()[0]


def smoke_has_run(conn, phase):
    return conn.execute("SELECT 1 FROM runs WHERE phase=? AND kind='smoke' "
                        "AND state IN ('finished','stopped')", (phase,)).fetchone() is not None


def phase_row(conn, phase):
    return conn.execute("SELECT * FROM phases WHERE name=?", (phase,)).fetchone()


def ensure_phase(conn, name, contract_path, contract_sha, tier, budget_micro, now=None):
    """Record a phase on its first run. A later run with another tier is refused.
    Call inside a transaction."""
    now = time.time() if now is None else now
    row = phase_row(conn, name)
    if row is None:
        conn.execute("INSERT INTO phases VALUES (?,?,?,?,?,?)",
                     (name, contract_path, contract_sha, tier, budget_micro, now))
    elif row["tier"] != tier:
        raise Refused(f"phase {name} was first run as {row['tier']} tier, this contract says {tier}")


def availability(conn, phase, budget_micro, kind, smoke_hold_micro, now, exclude_run=None):
    """(room in the phase for this kind of run, room in the week, hold), micro.
    A full run cannot use the amount held back for the smoke until the smoke
    has run; the smoke itself can."""
    hold = 0 if kind == "smoke" or smoke_has_run(conn, phase) else smoke_hold_micro
    room = budget_micro - phase_counted(conn, phase, exclude_run) - hold
    week = WEEK_CAP_MICRO - week_counted(conn, now, exclude_run)
    return room, week, hold


def summary(conn, phase, budget_micro, smoke_hold_micro, now=None):
    """What the reports show: (spent, budget, left, hold, week spent)."""
    now = time.time() if now is None else now
    spent = phase_counted(conn, phase)
    hold = 0 if smoke_has_run(conn, phase) else smoke_hold_micro
    return spent, budget_micro, budget_micro - spent, hold, week_counted(conn, now)


PLAN_CONSUMED = "That plan was already run; make a new plan"


def plan_consumed(conn, plan_hash):
    """A plan is consumed the moment a run row is written for it, whatever
    happens to that run afterwards (a crashed start still counts)."""
    return conn.execute("SELECT 1 FROM runs WHERE plan_hash=?", (plan_hash,)).fetchone() is not None


def start_run(conn, *, phase, contract_path, contract_sha, tier, budget_micro, plan_hash, commit,
              tree, channel, kind, estimate_micro, cases_total, smoke_hold_micro, pid=None, now=None,
              covers=()):
    """Check the budget and write the open run in one transaction. Returns its id."""
    now = time.time() if now is None else now
    pid = os.getpid() if pid is None else pid
    sweep_crashed(conn, now)
    with _Txn(conn):
        if plan_consumed(conn, plan_hash):
            raise Refused(PLAN_CONSUMED)
        ensure_phase(conn, phase, contract_path, contract_sha, tier, budget_micro, now)
        room, week, hold = availability(conn, phase, budget_micro, kind, smoke_hold_micro, now)
        if estimate_micro > room:
            raise Refused(f"the estimate ${estimate_micro / 1e6:.2f} is more than the ${max(room, 0) / 1e6:.2f} "
                          f"left in phase {phase} (smoke hold ${hold / 1e6:.2f})")
        if estimate_micro > week:
            raise Refused(f"the estimate ${estimate_micro / 1e6:.2f} is more than the ${max(week, 0) / 1e6:.2f} "
                          f"left in the week")
        cur = conn.execute(
            'INSERT INTO runs (phase, plan_hash, "commit", tree, channel, kind, pid, started_at, state, '
            "estimate_micro, cases_total, covers) VALUES (?,?,?,?,?,?,?,?,'open',?,?,?)",
            (phase, plan_hash, commit, tree, channel, kind, pid, now, estimate_micro, cases_total,
             ",".join(covers)))
        return cur.lastrowid


def headroom(conn, run_id, budget_micro, now=None, smoke_hold_micro=0):
    """What this run may still spend: the smaller of its phase's and the week's
    room, counting every other run at its reservation and this one at what it
    spent. For a full run the smoke hold is subtracted too (until the phase's
    smoke has run), so a full run can never eat into what is held for the
    smoke. A smoke run may use the hold."""
    now = time.time() if now is None else now
    row = conn.execute("SELECT phase, kind, spent_micro FROM runs WHERE id=?", (run_id,)).fetchone()
    with _Txn(conn):
        hold = 0 if row["kind"] == "smoke" or smoke_has_run(conn, row["phase"]) else smoke_hold_micro
        phase_room = budget_micro - phase_counted(conn, row["phase"], run_id) - row["spent_micro"] - hold
        week_room = WEEK_CAP_MICRO - week_counted(conn, now, run_id) - row["spent_micro"]
    return min(phase_room, week_room)


def add_call(conn, run_id, model, cost_micro, had_usage, now=None):
    now = time.time() if now is None else now
    with _Txn(conn):
        conn.execute("INSERT INTO calls VALUES (?,?,?,?,?)", (run_id, now, model, cost_micro, int(had_usage)))
        conn.execute("UPDATE runs SET spent_micro = spent_micro + ? WHERE id=?", (cost_micro, run_id))


def finish_run(conn, run_id, state, cases_run, passed, now=None):
    now = time.time() if now is None else now
    if state not in ("finished", "stopped", "crashed"):
        raise LedgerError(f"bad end state {state}")
    with _Txn(conn):
        conn.execute("UPDATE runs SET state=?, ended_at=?, cases_run=?, passed=? WHERE id=?",
                     (state, now, cases_run, passed, run_id))


def run_row(conn, run_id):
    return conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()


def passed_runs(conn, phase):
    """Runs of the phase that finished with every case run and every case passed."""
    return conn.execute("SELECT * FROM runs WHERE phase=? AND state='finished' AND kind='full' "
                        "AND cases_run = cases_total AND passed = cases_total AND cases_total > 0",
                        (phase,)).fetchall()


def recent_call_costs(conn, limit_runs=30):
    """({model: [cost, ...]}, number of runs) over the last finished runs, all phases."""
    runs = [r["id"] for r in conn.execute(
        "SELECT id FROM runs WHERE state='finished' ORDER BY ended_at DESC, id DESC LIMIT ?", (limit_runs,))]
    costs = {}
    if runs:
        marks = ",".join("?" * len(runs))
        for row in conn.execute(f"SELECT model, cost_micro FROM calls WHERE run_id IN ({marks}) AND had_usage=1", runs):
            costs.setdefault(row["model"], []).append(row["cost_micro"])
    return costs, len(runs)


def all_phases(conn, now=None):
    """Every phase with its counted total, plus the week total, for --ledger."""
    now = time.time() if now is None else now
    sweep_crashed(conn, now)
    rows = []
    for ph in conn.execute("SELECT * FROM phases ORDER BY created_at"):
        rows.append((ph["name"], ph["tier"], ph["budget_micro"], phase_counted(conn, ph["name"])))
    return rows, week_counted(conn, now)
