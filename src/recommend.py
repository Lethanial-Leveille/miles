"""One recommendation at a time: a book, a podcast or a video series.

The category wheel picks where it comes from (tracks.category_ranking: the
highest weighted gap since a category was last read). The model answers one
pick with a one line reason, never a list. Code then checks the pick:

- a book is refused when it matches any book row except on deck ones (any
  status, skimmed or not); an on deck book in the category is the preferred
  pick;
- a podcast or video is refused when a track has that title, archived
  included;
- one refused pick retries once with it excluded; a second says "I couldn't
  find a new pick right now."

Links are never typed by the model: a podcast link comes only from iTunes
Search, and a video URL the model proposes is kept only when YouTube oEmbed
confirms its title (media_links). Pending memories are never read.

The pick waits in memory for "yes" or "add it" (accept). A podcast or video
then needs "How often?" answered before anything is written. The rules are in
docs/work/tasks-editing-reading-contract.md (Recommendation, Book categories,
Media and links).
"""

import sqlite3
import time
from contextlib import closing

import database
import media_links
import task_matching
import tracks

MEDIA = ("book", "podcast", "video")
PICK_TTL_S = 30 * 60
PUBLIC_DOMAIN_YEAR = 1930
NO_PICK = "I couldn't find a new pick right now."

PICK_TOOL = {
    "name": "pick",
    "description": "Record exactly one recommendation.",
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "The title of the one pick"},
            "author": {"type": "string", "description": "Author, host or channel; empty when unknown"},
            "year": {"type": ["integer", "null"], "description": "First publication year, or null"},
            "reason": {"type": "string", "description": "One line on why, naming the category"},
            "url": {"type": "string", "description": "For a video series only, a YouTube URL if you know one; "
                                                     "empty otherwise"},
        },
        "required": ["title", "author", "year", "reason", "url"],
    },
}


def _model_pick(context):
    """The default picker: one forced tool call. Tests replace PICKER."""
    from config import MODEL_A
    from runtime_profile import headless
    if headless():
        from dev_providers import Claude
        client = Claude(asynchronous=False)
    else:
        import anthropic
        client = anthropic.Anthropic()
    lines = [f"Recommend one {context['medium']} for him."]
    if context["category"]:
        lines.append(f"It must fit the category: {context['category']}.")
    if context["on_deck"]:
        lines.append("Prefer one of these candidates he was told to consider: " + "; ".join(context["on_deck"]) + ".")
    if context["memories"]:
        lines.append("What he has said about his reading: " + " ".join(context["memories"]))
    if context["exclude"]:
        lines.append("Never pick any of these, he has them already: " + "; ".join(context["exclude"]) + ".")
    message = client.messages.create(
        model=MODEL_A, max_tokens=300, system="You recommend one thing at a time and call pick once.",
        messages=[{"role": "user", "content": "\n".join(lines)}],
        tools=[PICK_TOOL], tool_choice={"type": "tool", "name": "pick"})
    for block in getattr(message, "content", None) or []:
        if getattr(block, "type", None) == "tool_use" and block.name == "pick" and isinstance(block.input, dict):
            return block.input
    return None


# The one model seam: context dict -> {"title", "author", "year", "reason", "url"} or None.
PICKER = _model_pick

# The pick waiting for "yes" or "add it", one at a time.
_PENDING = {"pick": None, "at": 0.0}


def clock():
    return time.monotonic()


def pending():
    """The pick waiting for an answer, or None when there is none or it is
    older than 30 minutes."""
    pick = _PENDING["pick"]
    if pick is None or clock() - _PENDING["at"] > PICK_TTL_S:
        return None
    return pick


def clear():
    _PENDING["pick"] = None


def _store(pick):
    _PENDING["pick"], _PENDING["at"] = pick, clock()


def _conn():
    conn = sqlite3.connect(database.DB_PATH)
    conn.row_factory = sqlite3.Row
    return closing(conn)


def _reading_memories(conn):
    """Approved reading memories only. A pending memory is never read."""
    return [row[0] for row in conn.execute(
        "SELECT content FROM memories WHERE status = 'active' AND category = 'reading' ORDER BY id")]


def _hit(title, names):
    """The pick names a title already held, by the ordinary matcher: any
    candidate it finds, one or several, counts."""
    rows = [{"id": at, "text": name} for at, name in enumerate(names) if name]
    return bool(rows) and task_matching.choose(title, rows).kind != "none"


def _on_deck_row(conn, title, chosen):
    """(row, ambiguous): the one on deck book of the chosen category the pick
    names. An exact title wins over a longer title that merely contains it;
    several that tie are ambiguous, and the pick is not offered."""
    if chosen is None:
        return None, False
    rows = [dict(row) for row in conn.execute(
        "SELECT id, title, status FROM books WHERE status = 'on_deck' AND category_id = ? ORDER BY id",
        (chosen["id"],))]
    scored = [(task_matching.score(title, row["title"]), row) for row in rows]
    near = [(value, row) for value, row in scored if value >= 0.9]
    exact = [row for value, row in near if value == 1.0]
    if len(exact) == 1:
        return exact[0], False
    if len(near) == 1:
        return near[0][1], False
    return None, len(near) > 1


def context_for(conn, medium, category):
    books = [dict(row) for row in conn.execute("SELECT * FROM books ORDER BY id")]
    owned = [b["title"] for b in books if b["status"] != "on_deck"]
    logged = [row[0] for row in conn.execute(
        "SELECT DISTINCT b.title FROM track_log l JOIN books b ON b.id = l.book_id")]
    track_titles = [name for row in conn.execute("SELECT name, title FROM tracks") for name in row]
    on_deck = [b["title"] for b in books if b["status"] == "on_deck" and medium == "book"
               and category is not None and b["category_id"] == category["id"]]
    exclude = owned + logged if medium == "book" else track_titles
    return {
        "medium": medium,
        "category": category["name"] if category else None,
        "on_deck": on_deck,
        "memories": _reading_memories(conn),
        "exclude": list(dict.fromkeys(exclude)),
        "read": [b["title"] for b in tracks.read_list(conn)],
        "skimmed": [b["title"] for b in books if b["status"] == "finished" and b["skimmed"]],
    }


def free_note(year):
    """The one availability note a book pick may carry. It never claims a
    book is available, because availability is not checked."""
    if isinstance(year, int) and not isinstance(year, bool) and 0 < year <= PUBLIC_DOMAIN_YEAR:
        return f"Likely public domain (first published {year}), so it's probably free on Apple Books or Kindle."
    return "Check Libby for a free loan."


def _choose_category(conn, category):
    ranking = tracks.category_ranking(conn)
    if category:
        found = tracks.match_category(conn, category)
        if found.kind != "one":
            names = ", ".join(c["name"] for c in sorted(ranking, key=lambda c: (c["position"], c["id"])))
            listed = f" Your categories: {names}." if names else " You don't have any categories yet."
            raise tracks.TrackRefused(f"Nothing was changed. No category matches '{category}'.{listed}",
                                      "unknown_category")
        return dict(found.row)
    return ranking[0] if ranking else None


def recommend(medium="book", category=None):
    """(said, link): one pick, checked, with its link when one is verified.
    The pick waits for "yes" or "add it". Raises tracks.TrackRefused for an
    unknown category."""
    if medium not in MEDIA:
        medium = "book"
    with _conn() as conn:
        chosen = _choose_category(conn, category)
        context = context_for(conn, medium, chosen)
    pick = None
    for _attempt in range(2):
        answer = PICKER(dict(context, exclude=list(context["exclude"])))
        title = str((answer or {}).get("title") or "").strip()
        if not title:
            continue
        if _hit(title, context["exclude"]):
            context["exclude"].append(title)
            continue
        on_deck_row = None
        if medium == "book":
            with _conn() as conn:
                on_deck_row, ambiguous = _on_deck_row(conn, title, chosen)
            if ambiguous:
                context["exclude"].append(title)
                continue
        pick = answer
        break
    if pick is None:
        clear()
        return NO_PICK, None
    title = on_deck_row["title"] if on_deck_row else str(pick["title"]).strip()
    author = str(pick.get("author") or "").strip()
    reason = str(pick.get("reason") or "").strip().rstrip(".")
    link = None
    if medium == "podcast":
        url = media_links.podcast_link(title)
        link = {"url": url, "kind": "apple_podcasts", "label": tracks.LINK_LABELS["apple_podcasts"]} if url else None
    elif medium == "video":
        url = media_links.video_link(str(pick.get("url") or ""), title)
        link = {"url": url, "kind": "youtube", "label": tracks.LINK_LABELS["youtube"]} if url else None
    on_deck_id = on_deck_row["id"] if on_deck_row else None
    where = f", from {chosen['name']}" if chosen else ""
    by = f" by {author}" if author and medium == "book" else ""
    said = f"Try {title}{by}{where}: {reason}."
    if medium == "book":
        said += f" {free_note(pick.get('year'))}"
    elif link is None:
        said += " I couldn't find a link."
    said += " Want me to add it?"
    _store({"medium": medium, "title": title, "author": author or None,
            "category_id": chosen["id"] if chosen else None, "on_deck_id": on_deck_id, "link": link})
    return said, link


def accept(pick, weekdays_given=False, weekdays=None):
    """Write the waiting pick. A book joins the queue with its category (and
    starts reading when nothing is). A podcast or video becomes a simple
    track carrying its link, on the days he said."""
    if pick["medium"] == "book":
        said = tracks.add_to_queue(pick["title"], pick["author"], pick["category_id"],
                                   from_id=pick["on_deck_id"], summary=f"adding {pick['title']}")
    else:
        link = pick["link"] or {}
        said = tracks.add_track(name=pick["title"], title=pick["title"], kind="simple", weekdays=weekdays,
                                link=link.get("url"), link_kind=link.get("kind"),
                                summary=f"adding the {pick['title']} track")
    clear()
    return said
