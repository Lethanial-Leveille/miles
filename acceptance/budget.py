"""Budgets, phases, case lists, estimates, plans and the smoke checks.

Everything here is plain code on files and git, with no model call. Money is
integer microdollars (1_000_000 = $1).
"""
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import subprocess
from pathlib import Path

from . import ledger, prices, scenarios

BUDGET_MICRO = {"Small": 300_000, "Medium": 300_000, "Large": 500_000}
SIZE_RANGE = {"Small": (10, 12), "Medium": (10, 12), "Large": (15, 18)}
CALLS_PER_TURN_X10 = {"text": 23, "voice": 32}      # Nov 29 2026 rates (2.03 overall), rounded up
DEFAULT_CALL_MICRO = 7_500                          # $0.0075 with fewer than 10 finished runs
MIN_RUNS_FOR_PERCENTILE = 10
CENT = 10_000
# The margin on top of the estimate. A call is admitted by its worst case (request
# bytes / 3 at the input price, plus max_tokens at the output price), so a run whose
# real spend equals the estimate would be refused on its last call. The owner
# approves the estimate plus one worst case call: the largest max_tokens the app
# uses (src/sessions.py MAX_TOKENS, 1500; a test keeps this in step) and a 15 KB
# request, the size at which a Medium phase still has room for 10 cases, their
# smoke hold and this margin. The proxy still charges only real usage; this is a
# ceiling, not a spend.
LARGEST_MAX_TOKENS = 1500
MARGIN_REQUEST_BYTES = 15_000
SMOKE_FILE = Path(__file__).resolve().parent / "smoke.txt"
STATE_DIR = Path.home() / ".local" / "state" / "miles"
KEY_FILE = Path.home() / ".config" / "miles" / "accept.key"
SMOKE_REFUSAL = "The deployed code differs from what was tested. Run an approved full list instead."


class Refusal(Exception):
    """The run is refused before anything starts (exit 2). The text says why."""


def dollars(micro):
    return f"${micro / 1_000_000:.2f}"


# ── the key file ──

_KEY_SHAPE = re.compile(r"sk-ant-[A-Za-z0-9_-]+")

def load_key(path=KEY_FILE):
    """The harness key, after every check the contract lists. Never printed."""
    path = Path(path)
    try:
        info = os.lstat(path)
    except OSError:
        raise Refusal("the key file is missing")
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise Refusal("the key file is a symlink or not a regular file")
    if stat.S_IMODE(info.st_mode) != 0o600:
        raise Refusal("the key file is not mode 600")
    if info.st_uid != os.getuid():
        raise Refusal("the key file is not owned by you")
    folder = os.lstat(path.parent)
    if stat.S_IMODE(folder.st_mode) != 0o700 or folder.st_uid != os.getuid():
        raise Refusal("the key file's folder is not mode 700 and yours")
    try:
        value = path.read_text().strip()
    except OSError:
        raise Refusal("the key file is unreadable")
    if not value:
        raise Refusal("the key file is empty")
    if not value.startswith("sk-ant-"):
        raise Refusal("the key file does not hold a key with the sk-ant- prefix")
    if not _KEY_SHAPE.fullmatch(value):
        raise Refusal("the key file must hold one key and nothing else")
    return value


# ── git helpers ──

def git(repo, *args, check=True):
    # No optional locks: a git call on the live checkout must not touch .git/index.
    done = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args], capture_output=True, text=True,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    if check and done.returncode != 0:
        raise Refusal(f"git {args[0]} failed")
    return done.stdout


def tree_of(repo, commit):
    return git(repo, "rev-parse", "--verify", f"{commit}^{{tree}}").strip()


_MIGRATION = re.compile(r"^\s*\((\d+),\s*_migration_", re.M)


def newest_migration_in(text):
    versions = [int(v) for v in _MIGRATION.findall(text)]
    if not versions:
        raise Refusal("no migrations found in database.py")
    return max(versions)


def newest_migration(repo, commit):
    return newest_migration_in(git(repo, "show", f"{commit}:src/database.py"))


def schema_version(db):
    """The schema_version of a database file, opened read only."""
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
        try:
            return conn.execute("SELECT version FROM schema_version").fetchone()[0]
        finally:
            conn.close()
    except (sqlite3.Error, TypeError):
        raise Refusal("could not read the schema version of the database")


# ── contracts and phases ──

_CONTRACT_PATH = re.compile(r"docs/work/[^/]+\.md")
_TIER = re.compile(r"\b(Small|Medium|Large) tier\b")


def read_contract(repo, commit, contract_path):
    """(phase name, tier, sha256, relative path) from the contract file in the tested commit."""
    rel = str(contract_path)
    if not _CONTRACT_PATH.fullmatch(rel):
        raise Refusal("the contract must be docs/work/<name>.md in the tested commit")
    done = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), "show", f"{commit}:{rel}"],
                          capture_output=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    if done.returncode != 0:
        raise Refusal(f"no contract at {rel} in the tested commit")
    try:
        text = done.stdout.decode("utf-8")
    except UnicodeDecodeError:
        raise Refusal("the contract is not readable text")
    tiers = set(_TIER.findall("\n".join(text.splitlines()[:10])))
    if len(tiers) != 1:
        raise Refusal("the contract's first 10 lines must name exactly one of Small tier, Medium tier, Large tier")
    return Path(rel).stem, tiers.pop(), hashlib.sha256(done.stdout).hexdigest(), rel


TIER_ORDER = ("Small", "Medium", "Large")


def read_contracts(repo, commit, paths, merged):
    """(phase, tier, contract_path text, contract sha, covered phases) for the
    contract(s) of a plan. One contract is the ordinary phase. With `merged`
    (a batched deploy on a merged commit) there may be several: the tier is the
    largest of theirs, the phase is a batch phase named from the sorted
    contract paths, and the phases they cover are recorded."""
    paths = list(paths)
    if not paths:
        raise Refusal("a contract is needed: give --contract")
    if len(set(paths)) != len(paths):
        raise Refusal("the same --contract was given twice")
    if any("," in p for p in paths):
        raise Refusal("a contract path cannot contain a comma")
    if not merged:
        if len(paths) != 1:
            raise Refusal("give one --contract, or --merged for a batched deploy")
        phase, tier, sha, rel = read_contract(repo, commit, paths[0])
        return phase, tier, rel, sha, [phase]
    found = [read_contract(repo, commit, p) for p in sorted(paths)]
    covers = [f[0] for f in found]
    if len(set(covers)) != len(covers):
        raise Refusal("two contracts name the same phase")
    tier = max((f[1] for f in found), key=TIER_ORDER.index)
    rels = ",".join(f[3] for f in found)
    sha = hashlib.sha256("".join(f[2] for f in found).encode()).hexdigest()
    phase = "batch-" + hashlib.sha256(rels.encode()).hexdigest()[:10]
    return phase, tier, rels, sha, covers


# ── the case list ──

def read_smoke_ids(path=SMOKE_FILE):
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        raise Refusal("acceptance/smoke.txt is missing")
    ids = [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]
    if len(ids) != 3 or len(set(ids)) != 3:
        raise Refusal("acceptance/smoke.txt must name exactly 3 different scenario ids")
    return ids


def read_case_file(path):
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        raise Refusal("the --cases file is unreadable")
    return [l.split("#")[0].strip() for l in lines if l.split("#")[0].strip()]


def choose_cases(args_only, args_cases, loaded, channel, tier, *, include_known_limits, size_ok):
    """The validated cases of a pre-deploy list. Raises Refusal."""
    if args_only and args_cases:
        raise Refusal("give --only or --cases, not both")
    if not args_only and not args_cases:
        raise Refusal("no case list: give --only or --cases")
    ids = [i.strip() for i in args_only.split(",")] if args_only else read_case_file(args_cases)
    if not ids or "" in ids:
        raise Refusal("the case list is empty or has a blank id")
    by_id = {s.id: s for s in loaded}
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise Refusal(f"unknown scenario ids: {', '.join(unknown)}")
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise Refusal(f"duplicate scenario ids: {', '.join(dupes)}")
    if not include_known_limits:
        limits = [i for i in ids if by_id[i].known_limit]
        if limits:
            raise Refusal(f"known limit ids need --include-known-limits: {', '.join(limits)}")
    missing = [i for i in read_smoke_ids() if i not in ids]
    if missing:
        raise Refusal(f"the list must include the 3 smoke cases; missing: {', '.join(missing)}")
    chosen = scenarios.cases([by_id[i] for i in ids], channel)
    low, high = SIZE_RANGE[tier]
    if not low <= len(chosen) <= high and not size_ok:
        raise Refusal(f"{len(chosen)} cases is outside {low} to {high} for a {tier} phase; add --size-ok to allow it")
    return chosen


def smoke_cases(loaded, channel="text"):
    by_id = {s.id: s for s in loaded}
    ids = read_smoke_ids()
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise Refusal(f"smoke.txt names unknown scenario ids: {', '.join(unknown)}")
    return scenarios.cases([by_id[i] for i in ids], channel)


# ── the estimate ──

def percentile90(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.9 * len(ordered)) - 1]


def per_call_micro(conn):
    """The 90th percentile of a call's cost over the last 30 finished runs
    (the dearest model's, so the estimate errs high); $0.0075 until 10 runs."""
    costs, runs = ledger.recent_call_costs(conn)
    if runs < MIN_RUNS_FOR_PERCENTILE or not costs:
        return DEFAULT_CALL_MICRO
    return max(percentile90(v) for v in costs.values())


def case_estimate_micro(case, call_micro, rerun_failures):
    turns = sum(1 for t in case.scenario.turns if not t.call)       # a route call turn calls no model
    micro = -(-turns * CALLS_PER_TURN_X10[case.channel] * call_micro // 10)
    if rerun_failures and not case.scenario.known_limit:
        micro *= 2                                                  # may be run twice
    return micro


def estimate(cases, call_micro, rerun_failures):
    """(per case {name: micro}, total rounded up to the cent)."""
    per = {c.name: case_estimate_micro(c, call_micro, rerun_failures) for c in cases}
    return per, -(-sum(per.values()) // CENT) * CENT


def margin_micro(price_table=None):
    """One worst case call at the dearest model, rounded up to the cent."""
    table = price_table if price_table is not None else prices.load()
    worst = max(prices.worst_case(rates, MARGIN_REQUEST_BYTES, LARGEST_MAX_TOKENS) for rates in table.values())
    return -(-worst // CENT) * CENT


def approve_up_to(estimate_micro, price_table=None):
    """What the owner approves and the run's cap: the estimate plus one worst case call."""
    return estimate_micro + margin_micro(price_table)


# ── plans ──

def file_hashes(paths):
    return {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}


def plan_hash(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def write_plan(plan, plans_dir):
    h = plan_hash(plan)
    plans_dir = Path(plans_dir)
    plans_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(plans_dir, 0o700)
    path = plans_dir / f"{h}.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump({"hash": h, "plan": plan}, handle, sort_keys=True)
    return h


def read_plan(h, plans_dir):
    """The plan for a hash. Refused when the file is missing or no longer matches its hash."""
    if not re.fullmatch(r"[0-9a-f]{12}", h or ""):
        raise Refusal("the plan hash must be 12 hex characters")
    path = Path(plans_dir) / f"{h}.json"
    try:
        data = json.loads(path.read_text())
        plan = data["plan"]
    except (OSError, ValueError, KeyError, TypeError):
        raise Refusal("the plan file is missing or unreadable")
    if data.get("hash") != h or plan_hash(plan) != h:
        raise Refusal("the plan file changed since it was written")
    return plan


# ── the smoke checks ──

def live_checkout(path):
    """(HEAD, tree) of the live checkout, which must be clean."""
    path = Path(path)
    if not path.is_dir():
        raise Refusal("the live checkout was not found")
    if git(path, "status", "--porcelain").strip():
        raise Refusal("the live checkout has uncommitted changes. " + SMOKE_REFUSAL)
    return git(path, "rev-parse", "HEAD").strip(), git(path, "rev-parse", "HEAD^{tree}").strip()


def check_smoke_allowed(conn, phase, repo, live_tree, live_schema):
    """Allowed only when the live tree equals the tree of a commit with a passed
    run in this phase and the live schema equals that commit's newest migration."""
    for run in ledger.passed_runs(conn, phase):
        if run["tree"] == live_tree and newest_migration(repo, run["commit"]) == live_schema:
            return run
    raise Refusal(SMOKE_REFUSAL)
