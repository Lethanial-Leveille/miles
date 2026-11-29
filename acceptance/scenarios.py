"""Load and validate acceptance scenario files (TOML, standard library only).

TOML rather than YAML because the Pi runs plain system Python with no extra
packages, and tomllib ships with 3.13. Single quoted TOML strings are literal,
so a regex needs no escaping.

A scenario may set known_limit = true (or a short text naming the KNOWN_LIMITS
entry): its failures are reported with a star in the table but do not count
toward the exit code. A safety failure (false claim, unexpected write, outbound
call) and a harness ERROR still count.

A file holds [defaults] and any number of [[scenario]] tables. A scenario has
one or more [[scenario.turn]] tables, played in order in the same conversation.
See acceptance/scenarios/tasks.toml for every field in use. A run takes one or more files
(the file of the touched feature plus core.toml, or all of them for a Large deploy);
core.toml is also the smoke set.
"""
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CHANNELS = ("text", "voice")

TURN_KEYS = {"say", "call", "reply", "added", "changed", "removed", "tools", "outbox",
             "outbox_expect", "claim_guard", "known_false_claim", "max_seconds"}
CALL_KEYS = {"as", "method", "path", "body", "status"}
CALL_ACTORS = ("user", "agent")
EXPECT_KEYS = {"kind", "detail", "count"}
REPLY_KEYS = {"match", "any", "none"}
SCENARIO_KEYS = {"id", "channels", "note", "reset", "seed", "late_seed", "turn", "known_limit", "wait_warm"}
EFFECT_KEYS = {"table", "where", "set", "count", "optional"}
TOOLS_KEYS = {"called", "absent", "read_only"}
OUTBOX_KINDS = {"push", "calendar_blocked", "blocked_connect", "blocked_dns",
                "blocked_subprocess", "tts_stream"}


class ScenarioError(Exception):
    pass


@dataclass
class Turn:
    say: str = ""
    call: dict = field(default_factory=dict)       # a deterministic route call instead of a chat turn
    outbox_expect: list = field(default_factory=list)   # exact counts of stubbed outbound entries
    match: list = field(default_factory=list)
    any: list = field(default_factory=list)
    none: list = field(default_factory=list)
    added: list = field(default_factory=list)
    changed: list = field(default_factory=list)
    removed: list = field(default_factory=list)
    tools_called: list = field(default_factory=list)
    tools_absent: list = field(default_factory=list)
    outbox_allowed: list = field(default_factory=list)
    claim_guard: bool = True
    known_false_claim: str = ""    # non empty: the claim scan misreads this reply; reported, never failed
    tools_read_only: bool = False  # every tool that ran this turn is at the READ tier
    max_seconds: float = 0.0       # the reply must be complete within this many seconds (0 = no limit)


@dataclass
class Scenario:
    id: str
    channels: list
    note: str
    reset: list
    seed: list
    turns: list
    late_seed: list = field(default_factory=list)  # applied after the instance started
    known_limit: str = ""      # non empty: a recorded KNOWN_LIMITS gap; reported, not counted in the exit code
    wait_warm: bool = False    # start the first turn only once the server has warmed its embedding model


@dataclass
class Case:
    """One scenario on one channel: the unit that is run, rerun and reported."""
    scenario: Scenario
    channel: str

    @property
    def name(self):
        return f"{self.scenario.id}/{self.channel}"


def _regexes(where, patterns):
    if not isinstance(patterns, list) or not all(isinstance(p, str) for p in patterns):
        raise ScenarioError(f"{where}: must be a list of regex strings")
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ScenarioError(f"{where}: bad regex {pattern!r}: {exc}")
    return patterns


def _effects(where, items):
    if not isinstance(items, list):
        raise ScenarioError(f"{where}: must be a list of tables")
    for i, item in enumerate(items):
        unknown = set(item) - EFFECT_KEYS
        if unknown or "table" not in item:
            raise ScenarioError(f"{where}[{i}]: needs table, allows only {sorted(EFFECT_KEYS)}")
        if not isinstance(item.get("count", 1), int) or item.get("count", 1) < 0:
            raise ScenarioError(f"{where}[{i}]: count must be a whole number, zero or more")
        for key in ("where", "set"):
            if key in item and not isinstance(item[key], dict):
                raise ScenarioError(f"{where}[{i}].{key}: must be a table")
    return items


def _text_flag(where, key, value):
    """true -> "known limit", false -> "", a short text stays as it is."""
    if value is True:
        return "known limit"
    if value is False:
        return ""
    if not isinstance(value, str):
        raise ScenarioError(f"{where}: {key} must be true or a short text")
    return value


def _seconds(where, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ScenarioError(f"{where}: max_seconds must be a number of seconds, zero or more")
    return float(value)


def _turn(where, raw):
    unknown = set(raw) - TURN_KEYS
    if unknown:
        raise ScenarioError(f"{where}: unknown keys {sorted(unknown)}")
    call = raw.get("call")
    if call is not None:
        if "say" in raw:
            raise ScenarioError(f"{where}: a turn has say or call, not both")
        if not isinstance(call, dict) or set(call) - CALL_KEYS or not {"as", "method", "path"} <= set(call):
            raise ScenarioError(f"{where}.call: needs as, method, path; allows only {sorted(CALL_KEYS)}")
        if call["as"] not in CALL_ACTORS:
            raise ScenarioError(f"{where}.call.as: one of {CALL_ACTORS}")
        if call["method"] not in ("GET", "POST") or not str(call["path"]).startswith("/"):
            raise ScenarioError(f"{where}.call: method GET or POST, path starting with /")
        if call["path"].startswith("/_accept"):
            raise ScenarioError(f"{where}.call: the harness routes are not scenario targets")
        if not isinstance(call.get("body", {}), dict):
            raise ScenarioError(f"{where}.call.body: must be a table")
        if not isinstance(call.get("status", 200), int):
            raise ScenarioError(f"{where}.call.status: must be a whole number")
    elif not isinstance(raw.get("say"), str) or not raw["say"].strip():
        raise ScenarioError(f"{where}: say is required")
    expect = raw.get("outbox_expect", [])
    for i, item in enumerate(expect):
        if set(item) - EXPECT_KEYS or "kind" not in item or item["kind"] not in OUTBOX_KINDS \
                or not isinstance(item.get("count", 1), int) or item.get("count", 1) < 0:
            raise ScenarioError(f"{where}.outbox_expect[{i}]: kind, optional detail, count (whole number)")
    reply = raw.get("reply", {})
    if set(reply) - REPLY_KEYS:
        raise ScenarioError(f"{where}.reply: allows only {sorted(REPLY_KEYS)}")
    tools = raw.get("tools", {})
    if set(tools) - TOOLS_KEYS:
        raise ScenarioError(f"{where}.tools: allows only {sorted(TOOLS_KEYS)}")
    outbox = list(raw.get("outbox", [])) + [e["kind"] for e in expect]
    if set(outbox) - OUTBOX_KINDS:
        raise ScenarioError(f"{where}.outbox: unknown kinds {sorted(set(outbox) - OUTBOX_KINDS)}")
    return Turn(
        say=raw.get("say", ""),
        call=dict(call) if call else {},
        outbox_expect=list(expect),
        match=_regexes(f"{where}.reply.match", reply.get("match", [])),
        any=_regexes(f"{where}.reply.any", reply.get("any", [])),
        none=_regexes(f"{where}.reply.none", reply.get("none", [])),
        added=_effects(f"{where}.added", raw.get("added", [])),
        changed=_effects(f"{where}.changed", raw.get("changed", [])),
        removed=_effects(f"{where}.removed", raw.get("removed", [])),
        tools_called=list(tools.get("called", [])),
        tools_absent=list(tools.get("absent", [])),
        tools_read_only=bool(tools.get("read_only", False)),
        max_seconds=_seconds(where, raw.get("max_seconds", 0)),
        outbox_allowed=list(outbox),
        claim_guard=bool(raw.get("claim_guard", True)),
        known_false_claim=_text_flag(where, "known_false_claim", raw.get("known_false_claim", "")),
    )


def load(path):
    """Parse one scenario file into a list of Scenario. Raises ScenarioError."""
    try:
        data = tomllib.loads(Path(path).read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ScenarioError(f"{path}: {exc}")
    default_reset = list(data.get("defaults", {}).get("reset", []))
    scenarios, seen = [], set()
    for index, raw in enumerate(data.get("scenario", [])):
        where = f"scenario[{index}]"
        unknown = set(raw) - SCENARIO_KEYS
        if unknown:
            raise ScenarioError(f"{where}: unknown keys {sorted(unknown)}")
        sid = raw.get("id")
        if not isinstance(sid, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", sid):
            raise ScenarioError(f"{where}: id must be lowercase letters, digits and hyphens")
        if sid in seen:
            raise ScenarioError(f"{where}: duplicate id {sid}")
        seen.add(sid)
        channels = raw.get("channels", list(CHANNELS))
        if not channels or set(channels) - set(CHANNELS):
            raise ScenarioError(f"{sid}: channels must be a subset of {CHANNELS}")
        turns = raw.get("turn", [])
        if not turns:
            raise ScenarioError(f"{sid}: needs at least one turn")
        for row in list(raw.get("seed", [])) + list(raw.get("late_seed", [])):
            if set(row) != {"table", "row"} or not isinstance(row["row"], dict):
                raise ScenarioError(f"{sid}: each seed is {{table, row}}")
        if any("call" in t for t in turns) and list(channels) != ["text"]:
            raise ScenarioError(f"{sid}: a scenario with route calls runs on the text channel only")
        known = raw.get("known_limit", "")
        if known is True:
            known = "known limit"
        if known is False:
            known = ""
        if not isinstance(known, str):
            raise ScenarioError(f"{sid}: known_limit must be true or a short text")
        scenarios.append(Scenario(
            id=sid, channels=list(channels), note=raw.get("note", ""), known_limit=known,
            reset=list(raw.get("reset", default_reset)), seed=list(raw.get("seed", [])),
            wait_warm=bool(raw.get("wait_warm", False)),
            late_seed=list(raw.get("late_seed", [])),
            turns=[_turn(f"{sid}.turn[{i}]", t) for i, t in enumerate(turns)]))
    if not scenarios:
        raise ScenarioError(f"{path}: no scenarios")
    return scenarios


SCENARIO_DIR = Path(__file__).resolve().parent / "scenarios"
CORE_FILE = SCENARIO_DIR / "core.toml"


def default_files():
    """Every scenario file, the core set first so the first case of a run, the canary, is
    a cheap stable one."""
    return [CORE_FILE] + sorted(p for p in SCENARIO_DIR.glob("*.toml") if p != CORE_FILE)


def load_all(paths):
    """Several files as one list, in the order given. A scenario id lives in one file only."""
    loaded, where = [], {}
    for path in paths:
        for scenario in load(path):
            if scenario.id in where:
                raise ScenarioError(f"{path}: id {scenario.id} is also in {where[scenario.id]}")
            where[scenario.id] = Path(path).name
            loaded.append(scenario)
    return loaded


def cases(scenarios, channel="both", only=None):
    """Expand scenarios into one Case per channel, in file order."""
    out = []
    for scenario in scenarios:
        if only and scenario.id not in only:
            continue
        for ch in scenario.channels:
            if channel in ("both", ch):
                out.append(Case(scenario, ch))
    return out


# ── baseline runs: only what is new or changed ──

def effective_definitions(texts):
    """{scenario id: definition} from scenario file texts. The definition is the
    scenario table laid over its file's [defaults], as parsed data, so a changed
    default counts and a comment or whitespace edit does not. Plain tomllib, not
    the validator: an old file may use fields the current code no longer allows.
    A file that does not parse contributes nothing, so its scenarios read as new,
    which only ever runs more."""
    found = {}
    for text in texts:
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            continue
        defaults = data.get("defaults", {})
        for raw in data.get("scenario", []):
            if isinstance(raw, dict) and isinstance(raw.get("id"), str):
                found[raw["id"]] = {**defaults, **raw}
    return found


def commit_scenario_texts(repo, sha, subdir="acceptance/scenarios"):
    """The text of every scenario file at a commit, read from git without a
    checkout. No such folder at that commit gives an empty list."""
    import subprocess
    listed = subprocess.run(["git", "-C", str(repo), "ls-tree", "--name-only", sha, f"{subdir}/"],
                            capture_output=True, text=True)
    if listed.returncode != 0:
        return []
    texts = []
    for name in sorted(listed.stdout.splitlines()):
        if not name.endswith(".toml"):
            continue
        shown = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:{name}"], capture_output=True)
        if shown.returncode == 0:
            texts.append(shown.stdout.decode("utf-8", errors="replace"))
    return texts


def changed_ids(repo, sha, paths):
    """Ids of the scenarios in `paths` that are new or differ from the same id at
    the commit. Ids are matched across all files, so a scenario moved between
    files is not new."""
    old = effective_definitions(commit_scenario_texts(repo, sha))
    new = effective_definitions(Path(p).read_text() for p in paths)
    return {sid for sid, definition in new.items() if old.get(sid) != definition}
