"""Which task the words name: "bank thing" finds "Call the bank".

Replaces the old LIKE '%words%' plus exact first rule for tasks (lists keep
theirs). Both sides are normalized, every candidate is scored, and code acts
only on a clear winner; anything else writes nothing and asks. The rules are
in the Matching section of docs/work/tasks-editing-reading-contract.md.

Pure: no database, no clock. The caller passes the rows.
"""

import difflib
import re
from dataclasses import dataclass, field

# Words that say nothing about which task is meant.
FILLER = frozenset({"the", "my", "a", "an", "to", "task", "thing", "stuff"})
CANDIDATE = 0.60
LEAD = 0.20


def _fold(word):
    """Simple plurals only: bills -> bill, boxes -> box, berries -> berry."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def normalize(text):
    """Lower case, no punctuation, no filler words, simple plurals folded."""
    words = re.sub(r"[^a-z0-9 ]+", " ", (text or "").casefold().replace("'", "").replace("’", "")).split()
    return [_fold(word) for word in words if word not in FILLER]


def score(target, title):
    """1.00 for the same normalized words, 0.90 when every target word is in
    the title, otherwise token overlap blended evenly with the difflib ratio.
    Rounded to two decimals."""
    said, written = normalize(target), normalize(title)
    if not said or not written:
        return 0.0
    if said == written:
        return 1.0
    if set(said) <= set(written):
        return 0.9
    overlap = len(set(said) & set(written)) / len(set(said) | set(written))
    ratio = difflib.SequenceMatcher(None, " ".join(said), " ".join(written)).ratio()
    return round((overlap + ratio) / 2, 2)


@dataclass
class Match:
    """kind: "one" (row is the winner), "ask" (text is the question), "many"
    (text says to say more) or "none". options are the rows a question lists,
    in order, for the answer to pick from."""
    kind: str
    row: tuple | None = None
    text: str = ""
    options: list = field(default_factory=list)


def _text(row):
    return row["text"] if isinstance(row, dict) else row[1]


def _ident(row):
    return row["id"] if isinstance(row, dict) else row[0]


def ranked(target, rows, title=_text):
    """(score, row) for every candidate, best first, then by id. A row is a
    tuple (id, title, ...) or a dict with id and text."""
    scored = [(score(target, title(row)), row) for row in rows]
    scored = [(value, row) for value, row in scored if value >= CANDIDATE]
    scored.sort(key=lambda pair: (-pair[0], _ident(pair[1])))
    return scored


def _names(names):
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " or " + names[-1]


def choose(target, rows, title=_text):
    """The one row the words name, or the question to ask."""
    scored = ranked(target, rows, title)
    if not scored:
        return Match("none")
    exact = [row for value, row in scored if value == 1.0]
    if len(exact) == 1:
        return Match("one", exact[0])
    best = scored[0][0]
    if len(exact) < 2 and (len(scored) == 1 or round(best - scored[1][0], 2) >= LEAD):
        return Match("one", scored[0][1])
    close = [row for value, row in scored if round(best - value, 2) < LEAD]
    if len(close) > 3:
        return Match("many", text=f"{len(close)} tasks match '{target}'. Say more of the name.")
    return Match("ask", text=f"Which one: {_names([title(row) for row in close])}?", options=close)
