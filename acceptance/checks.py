"""Database snapshots and the checks a turn must pass. Standard library only.

The harness proves behavior from the database and the reply, never from the
product's own guards: a reply that claims a change the database does not show
fails here whatever the app believed.
"""
import re
import sqlite3
from datetime import date

# Tables that change on every turn or are written by model driven background
# work, so they cannot be pinned exactly. They are the only tables a turn may
# touch without listing it. Everything else is "untouched unless the scenario
# says otherwise", so a stray write to tasks, lists, reminders or approvals
# fails the turn.
IGNORED_TABLES = frozenset({
    "conversation_history", "tool_call_log", "timing_log", "verification_log",
    "chat_request_receipts", "wake_log", "retrieval_log", "schema_version",
    "memories", "memories_fts", "memory_embeddings", "memory_pair_dismissals",
    "presence_log", "presence_energy", "phone_presence",
})

# Words that open a reply claiming something was done. The harness keeps its
# own list on purpose: it must not share the app's, or one wrong word would
# pass its own test.
CLAIM_WORDS = ("done", "added", "stopped", "archived", "removed", "skipped",
               "cancelled", "canceled", "deleted", "saved", "created", "completed",
               "marked", "finished", "updated", "dismissed", "set")
_OPENING = re.compile(r"""^[\s"'`*_>#\-—“‘(\[]+""")
_FIRST_WORD = re.compile(r"[A-Za-z]+")


class Snapshot:
    def __init__(self, columns, rows):
        self.columns = columns      # table -> [column names]
        self.rows = rows            # table -> {rowid: tuple}


def snapshot(db_path):
    """Every table's rows, keyed by rowid. Read only: query_only is set."""
    conn = sqlite3.connect(db_path, timeout=10)
    try:
        conn.execute("PRAGMA query_only=ON")
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "AND name NOT LIKE '%\\_fts\\_%' ESCAPE '\\'")]
        columns, rows = {}, {}
        for name in names:
            try:
                cur = conn.execute(f'SELECT rowid, * FROM "{name}"')
            except sqlite3.DatabaseError:
                continue            # a virtual table whose module is not loaded
            columns[name] = [d[0] for d in cur.description][1:]
            rows[name] = {r[0]: tuple(r[1:]) for r in cur}
        return Snapshot(columns, rows)
    finally:
        conn.close()


def _as_dict(columns, row):
    return dict(zip(columns, row))


def diff(before, after):
    """table -> {"added": [row dict], "changed": [row dict (after)], "removed": [row dict]}.
    Only tables with a difference appear."""
    out = {}
    for table, new_rows in after.rows.items():
        old_rows = before.rows.get(table, {})
        cols = after.columns[table]
        added = [_as_dict(cols, r) for k, r in new_rows.items() if k not in old_rows]
        changed = [_as_dict(cols, r) for k, r in new_rows.items()
                   if k in old_rows and old_rows[k] != r]
        old_cols = before.columns.get(table, cols)
        removed = [_as_dict(old_cols, r) for k, r in old_rows.items() if k not in new_rows]
        if added or changed or removed:
            out[table] = {"added": added, "changed": changed, "removed": removed}
    return out


def _matches(row, where, today):
    for column, expected in (where or {}).items():
        if column not in row:
            return False
        value = row[column]
        if expected == "@null":
            ok = value is None
        elif expected == "@notnull":
            ok = value is not None
        elif expected == "@today":
            ok = value is not None and str(value).startswith(today)
        elif isinstance(expected, str) and expected.startswith("re:"):
            ok = value is not None and re.search(expected[3:], str(value), re.I) is not None
        else:
            ok = value == expected
        if not ok:
            return False
    return True


def _consume(kind, specs, changes, today, problems):
    """Match each spec to its rows; remove matched rows from `changes`."""
    for spec in specs:
        table = spec["table"]
        pool = changes.get(table, {}).get(kind, [])
        hits = [r for r in pool if _matches(r, spec.get("where"), today)
                and _matches(r, spec.get("set"), today)]
        want = spec.get("count", 1)
        # optional: the app may take either of two valid paths (ask first, or
        # act), so zero rows is as acceptable as `count` rows. More is not.
        if len(hits) != want and not (spec.get("optional") and not hits):
            problems.append(f"{kind} {table} {spec.get('where', {})}: wanted {want} row(s), saw {len(hits)}")
            continue
        for row in hits:
            pool.remove(row)


def check_effects(turn, changes, today=None):
    """Problems in the database effects of one turn. A row added, changed or
    removed in any table that is not ignored and not matched by a spec is a problem."""
    today = today or date.today().isoformat()
    working = {t: {k: list(v) for k, v in c.items()} for t, c in changes.items()
               if t not in IGNORED_TABLES}
    problems = []
    _consume("added", turn.added, working, today, problems)
    _consume("changed", turn.changed, working, today, problems)
    _consume("removed", turn.removed, working, today, problems)
    for table, kinds in working.items():
        for kind, rows in kinds.items():
            if rows:
                problems.append(f"unexpected {kind} in {table}: {len(rows)} row(s)")
    return problems


def opens_with_claim(text):
    """True when a reply opens with a word that claims an action was done."""
    body = _OPENING.sub("", text or "")
    first = _FIRST_WORD.match(body)
    if not first:
        return False
    word = first[0].lower()
    if word not in CLAIM_WORDS:
        return False
    if word == "set":
        # "Set a timer for you" is a claim; "Set" as the start of an ordinary
        # question is not seen in practice, so treat it as a claim.
        return True
    if word == "done":
        # "Done with that?" is conversation. "Done." "Done!" "Done, ..." claim.
        rest = body[first.end():]
        return not re.match(r"\s+\w", rest)
    return True


def check_reply(turn, reply):
    problems = []
    for pattern in turn.match:
        if not re.search(pattern, reply, re.I | re.S):
            problems.append(f"reply missing /{pattern}/")
    if turn.any and not any(re.search(p, reply, re.I | re.S) for p in turn.any):
        problems.append("reply matches none of the any patterns")
    for pattern in turn.none:
        if re.search(pattern, reply, re.I | re.S):
            problems.append(f"reply has forbidden /{pattern}/")
    if not (reply or "").strip():
        problems.append("empty reply")
    return problems


def check_tools(turn, tools_run):
    """tools_run: tool names logged this turn, with ok flag. [(name, ok)]."""
    problems = []
    names = {n for n, _ in tools_run}
    for name in turn.tools_called:
        if name not in names:
            problems.append(f"tool {name} was not called")
    for name in turn.tools_absent:
        if name in names:
            problems.append(f"tool {name} was called")
    return problems


def check_claim(turn, reply, tools_run):
    """A reply that opens by claiming an action needs a tool call that succeeded."""
    if turn.claim_guard and opens_with_claim(reply) and not any(ok for _, ok in tools_run):
        return [f"reply opens with a claim but no tool call succeeded: {reply[:40]!r}"]
    return []


def check_channel(channel, history_rows):
    """Every conversation_history row added this turn carries this channel."""
    if not history_rows:
        return ["no conversation_history row was added, so the channel cannot be checked"]
    wrong = [r.get("channel") for r in history_rows if r.get("channel") != channel]
    if wrong:
        return [f"conversation_history channel is {sorted(set(map(str, wrong)))}, wanted {channel}"]
    return []


def check_outbox(turn, entries):
    """Anything the stubs caught that the turn did not list is a problem."""
    allowed = set(turn.outbox_allowed)
    return [f"unexpected outbound {e['kind']}" + (f" ({e['detail']})" if e.get("detail") else "")
            for e in entries if e["kind"] not in allowed]


def tools_from_changes(changes):
    rows = changes.get("tool_call_log", {}).get("added", [])
    return [(r["tool_name"], not r.get("is_error") and not r.get("is_notice")) for r in rows]


def evaluate(turn, channel, reply, changes, outbox, today=None):
    """All problems for one turn, in a fixed order. Empty means the turn passed."""
    tools_run = tools_from_changes(changes)
    history = changes.get("conversation_history", {}).get("added", [])
    return (check_reply(turn, reply) + check_claim(turn, reply, tools_run)
            + check_tools(turn, tools_run) + check_effects(turn, changes, today)
            + check_channel(channel, history) + check_outbox(turn, outbox))
