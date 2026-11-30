"""Tracks, books, categories and recommendations as tools (migration 053).

Each mutating tool here is the one tool of its intent actions (see
task_intent.ACTION_TOOL) and writes only what the intent step validated: the
plan in AUTHORIZED_PLAN carries the operation and every id and value, and the
model's own arguments only have to name the same operation. A tool called
with no validated plan changes nothing. Every write logs its own undoable
change, and every refusal is spoken word for word (SpokenNotice).

tracks_read is the read only side: the shelf, the read list, the chapter,
the cycle, the categories, the latest episode.
"""

import recommend
import tracks
from lists_tasks import SpokenNotice
from tools import AUTHORIZED_PLAN, Permission, tool

_OP = {"type": "string", "description": "The operation the request asks for"}
_WORDS = {"type": "string", "description": "What he named, in his words"}


def _plan(op_kinds):
    plan = AUTHORIZED_PLAN.get() or {}
    if plan.get("op") not in op_kinds:
        raise SpokenNotice("Nothing was changed. Please say that again.")
    return plan


def _run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except tracks.TrackRefused as exc:
        raise SpokenNotice(exc.said) from None


TRACK_OPS = ("swap", "set_item", "add", "remove", "follow", "unfollow", "link")


@tool(
    name="track_edit",
    description=("Change one of his tracks (his recurring shows, slots and reading routines): switch a slot "
                 "to another show, set the episode it is on, add a new track, remove a track, follow or stop "
                 "following the latest episode, or link a slot to a URL. Call this for 'switch science to Show B', "
                 "'Show C is on season 5 episode 3', 'add a new track for Show E every Tuesday' or 'remove the "
                 "Show B track'."),
    input_schema={"type": "object", "properties": {"op": {**_OP, "enum": list(TRACK_OPS)}, "target": _WORDS},
                  "required": ["op"]},
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def track_edit_tool(op, target=""):
    plan = _plan(TRACK_OPS)
    op = plan["op"]
    if op == "swap":
        return _run(tracks.swap, plan["track_id"], plan["title"], season=plan.get("season"),
                    item=plan.get("item"), item_label=plan.get("item_label"), day=plan.get("day"))
    if op == "set_item":
        return _run(tracks.set_item, plan["track_id"], item=plan["item"], season=plan.get("season"),
                    item_label=plan.get("item_label"), day=plan.get("day"))
    if op == "add":
        return _run(tracks.add_track, name=plan["name"], title=plan["title"], kind=plan["kind"],
                    weekdays=plan.get("weekdays"), item=plan.get("item"), season=plan.get("season"),
                    item_label=plan.get("item_label"), day=plan.get("day"))
    if op == "remove":
        return _run(tracks.remove_track, plan["track_id"])
    if op in ("follow", "unfollow"):
        return _run(tracks.set_follow, plan["track_id"], op == "follow")
    # link: the check reads the network, so it runs here on the tool's
    # thread, never in the intent step.
    import media_links
    url, kind_or_reason = media_links.check_link(plan["url"], plan["names"])
    if url is None:
        raise SpokenNotice(f"Nothing was changed. {kind_or_reason}")
    return _run(tracks.set_link, plan["track_id"], url, kind_or_reason)


BOOK_OPS = ("set_chapter", "read_chapter", "finish", "extra", "toc", "chapter_length", "reorder",
            "queue_add", "read_add", "skimmed", "app", "category", "on_deck")


@tool(
    name="book_edit",
    description=("Change his books: the chapter he is on, a chapter read, a finished book, 'I read both', "
                 "chapter start pages from the table of contents, a chapter's length, the queue order, a "
                 "book added to the reading list or to books he has read, skimmed, which app it is in, its "
                 "category, or the on deck list. Call this for 'I'm on chapter 4', 'I read both' or 'add "
                 "Book A to my reading list'."),
    input_schema={"type": "object", "properties": {"op": {**_OP, "enum": list(BOOK_OPS)}, "target": _WORDS},
                  "required": ["op"]},
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def book_edit_tool(op, target=""):
    plan = _plan(BOOK_OPS)
    op = plan["op"]
    if op == "set_chapter":
        return _run(tracks.set_chapter, plan["book_id"], plan["chapter"])
    if op == "read_chapter":
        return _run(tracks.read_chapter, plan["book_id"], plan["chapter"])
    if op == "finish":
        said = _run(tracks.finish_book, plan["book_id"])
        return said
    if op == "extra":
        return _run(tracks.read_extra, plan.get("day"))
    if op == "toc":
        return _run(tracks.set_toc, plan["book_id"], {int(k): v for k, v in plan["starts"].items()},
                    plan.get("last_page"))
    if op == "chapter_length":
        return _run(tracks.set_chapter_length, plan["book_id"], plan["chapter"], plan["pages"])
    if op == "reorder":
        return _run(tracks.reorder, plan["book_id"], plan.get("after_id"))
    if op == "queue_add":
        return _run(tracks.add_to_queue, plan["title"], None, plan.get("category_id"))
    if op == "read_add":
        return _run(tracks.add_read, plan["title"])
    if op == "skimmed":
        return _run(tracks.mark_skimmed, plan["book_id"])
    if op == "app":
        return _run(tracks.set_app, plan["book_id"], plan["app"])
    if op == "category":
        return _run(tracks.put_in_category, plan["book_id"], plan["category_id"])
    return _run(tracks.add_on_deck, plan["title"], plan["category_id"])


CATEGORY_OPS = ("add", "rename", "remove", "weight")


@tool(
    name="category_edit",
    description=("Add, rename or remove one of his book categories, or change a category's weight. Call this "
                 "for 'add a category history' or 'weight history double'."),
    input_schema={"type": "object", "properties": {"op": {**_OP, "enum": list(CATEGORY_OPS)}, "target": _WORDS},
                  "required": ["op"]},
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def category_edit_tool(op, target=""):
    plan = _plan(CATEGORY_OPS)
    op = plan["op"]
    if op == "add":
        return _run(tracks.add_category, plan["name"])
    if op == "rename":
        return _run(tracks.rename_category, plan["category_id"], plan["name"])
    if op == "remove":
        return _run(tracks.remove_category, plan["category_id"])
    return _run(tracks.set_weight, plan["category_id"], plan["weight"])


@tool(
    name="recommend",
    description=("Recommend one book, podcast or video series for him, from the category he has gone "
                 "longest without, or the one he names. Call this for 'recommend a book' or 'give me "
                 "something from history instead'."),
    input_schema={"type": "object", "properties": {
        "op": {**_OP, "enum": ["recommend"]},
        "medium": {"type": "string", "enum": list(recommend.MEDIA)},
        "category": {"type": "string", "description": "The category he named, or empty"}},
        "required": ["op"]},
    # It only stages a pick in memory; nothing is stored until he accepts.
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def recommend_tool(op="recommend", medium="book", category=""):
    plan = _plan(("recommend",))
    try:
        said, _link = recommend.recommend(plan.get("medium", "book"), plan.get("category"))
    except tracks.TrackRefused as exc:
        raise SpokenNotice(exc.said) from None
    return said


@tool(
    name="recommend_accept",
    description="Add the recommendation he just accepted. Call this for 'yes' or 'add it' after a recommendation.",
    input_schema={"type": "object", "properties": {"op": {**_OP, "enum": ["accept"]}}, "required": ["op"]},
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def recommend_accept_tool(op="accept"):
    plan = _plan(("accept",))
    pick = recommend.pending()
    if pick is None or pick["title"] != plan["title"]:
        raise SpokenNotice("Nothing was changed. That recommendation is no longer waiting.")
    try:
        return recommend.accept(pick, weekdays=plan.get("weekdays"))
    except tracks.TrackRefused as exc:
        raise SpokenNotice(exc.said) from None


READS = ("shelf", "read_list", "queue", "chapter", "chapter_pages", "cycle", "categories", "tracks", "latest")


@tool(
    name="tracks_read",
    description=("Read his reading and tracks: 'shelf' (main book, queue, passive book), 'read_list' (books he "
                 "has read), 'queue' (to reorder), 'chapter' (what chapter am I on), 'chapter_pages', 'cycle' "
                 "(which Bible cycle), 'categories', 'tracks', or 'latest' with name (the newest episode of "
                 "a slot). Call this for 'what's on my shelf' or 'what chapter am I on'."),
    input_schema={"type": "object", "properties": {
        "what": {"type": "string", "enum": list(READS)},
        "name": {"type": "string", "description": "For latest, the slot's name"}},
        "required": ["what"]},
    permission=Permission.READ,
    returns_to_model=True,
    min_tier="hokage",
)
def tracks_read_tool(what, name=""):
    return tracks.describe(what, name)
