"""The intent step for tracks, books, categories and recommendations
(migration 053, piece B of docs/work/tasks-editing-reading-contract.md).

task_intent.validate hands these actions here after its common checks (one
change at a time, the permission floor). Code reads what is asked from his
words, not from the model's: the model only names the kind of request, and
every title, number, day, link and id in the plan comes from the words and
the database. Each verdict binds one tool (tracks_tools) to that plan, and
the tool writes only the plan. F13 stays: timing he said that was not
captured as timing writes nothing.

Answers to the questions Nova asks (the table of contents, a chapter's
length, "Want a recommendation", "Want me to add it?", "How often?") are read
here from the question she asked, so they never depend on the model.
"""

import re

import database
import recommend
import task_matching
import task_scheduling
import tracks

ACTION_TOOL = {
    "track_swap": "track_edit", "track_set_item": "track_edit", "track_add": "track_edit",
    "track_remove": "track_edit", "track_follow": "track_edit", "track_link": "track_edit",
    "book_edit": "book_edit", "category_edit": "category_edit",
    "recommend": "recommend", "recommend_accept": "recommend_accept",
}
ACTIONS = tuple(ACTION_TOOL)

DESCRIPTIONS = (
    "track_swap (switch or swap one of his slots or shows to another show), track_set_item (a show or slot "
    "is on a season, episode or chapter), track_add (add a new track), track_remove (remove a track), "
    "track_follow (follow, or stop following, the latest episode of a slot), track_link (link a slot to a "
    "URL), book_edit (his books: the chapter he is on, a chapter or book he finished, 'I read both', "
    "chapter start pages, a chapter's length, reordering the queue, adding to his reading list or to books "
    "he has read, skimmed, which app a book is in, a book's category, the on deck list), category_edit "
    "(add, rename or remove a book category, or its weight), recommend (recommend a book, podcast or "
    "video), recommend_accept (yes or add it after a recommendation)")

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_UNDER_100 = rf"(?:(?:{'|'.join(_TENS)})(?:[- ](?:{'|'.join(_ONES[1:10])}))?|{'|'.join(_ONES[1:])})"
_HUNDREDS = rf"(?:(?:a|{'|'.join(_ONES[1:10])}) hundred(?:(?: and)? {_UNDER_100})?)"
NUM = (rf"(?:{_HUNDREDS}|\d+|(?:{'|'.join(_TENS)})(?:[- ](?:{'|'.join(_ONES[1:10])}))?|{'|'.join(_ONES)})")


def number(text):
    """An int from digits or number words (up to nine hundred ninety nine),
    else None."""
    words = (text or "").strip().casefold().replace("-", " ").split()
    if "hundred" in words:
        at = words.index("hundred")
        lead, rest = words[:at], words[at + 1:]
        if lead == ["a"]:
            hundreds = 1
        elif len(lead) == 1 and lead[0] in _ONES[1:10]:
            hundreds = _ONES.index(lead[0])
        else:
            return None
        if rest[:1] == ["and"]:
            # "one hundred and" with nothing after it was cut off, not 100.
            if len(rest) == 1:
                return None
            rest = rest[1:]
        if not rest:
            return hundreds * 100
        tail = number(" ".join(rest))
        return hundreds * 100 + tail if tail is not None and 0 < tail < 100 else None
    if len(words) == 1 and words[0].isdigit():
        return int(words[0])
    if len(words) == 1 and words[0] in _ONES:
        return _ONES.index(words[0])
    if words and words[0] in _TENS:
        tens = 10 * (_TENS.index(words[0]) + 2)
        if len(words) == 1:
            return tens
        if len(words) == 2 and words[1] in _ONES[1:10]:
            return tens + _ONES.index(words[1])
    return None


def _text(utterance):
    text = " ".join((utterance or "").split()).strip(" .!?,")
    text = re.sub(r"^(?:please|hey nova|nova)[, ]+", "", text, flags=re.I)
    text = re.sub(r"^(?:can|could|would|will) you (?:please )?", "", text, flags=re.I)
    return re.sub(r",? please$", "", text, flags=re.I)


def _verdict():
    import task_intent
    return task_intent


def _refuse(text):
    return _verdict().Verdict("refuse", f"Nothing was changed. {text}")


def _act(action, plan, *, forced=True):
    """The gate for one validated plan. The model's call must name the same
    operation; it is then run exactly as validated. forced=False for a
    destructive change: a missing or wrong model call is refused, never
    replaced."""
    ti = _verdict()
    tool = ACTION_TOOL[action]
    call = {"op": plan["op"]}
    return ti.Verdict("act", gate=ti.IntentGate(tool, action, lambda args: args.get("op") == plan["op"],
                                                plan=plan, call=call if forced else None, clean_call=call))


def _clean(words):
    from lists_tasks import written_form
    words = " ".join((words or "").split()).strip(" .!?,\"“”")
    return written_form(words)


def _said_title(group, intent):
    """The title as he said it: the model's tidied target when it is the
    same words, else the words themselves."""
    from task_intent import _words
    if intent.target and _words(intent.target) == _words(group):
        return _clean(intent.target)
    return _clean(group)


def _conn():
    return tracks._reader()


def _stray_timing(intent, utterance, *values):
    """F13: a time or day he said that the intent did not capture as timing."""
    import task_intent
    folded = task_intent.Intent(intent.action, intent.target,
                                " ".join(p for p in (intent.timing, intent.new_value, *values) if p),
                                intent.more, intent.new_value)
    return task_intent._uncaptured_timing(folded, utterance)


def _plain(utterance, *parts):
    import task_intent
    return task_intent._plain_command(utterance, *parts)


# ── Which track, which book ──

def _track(target, kinds=None):
    with _conn() as conn:
        found = tracks.match_track(conn, target, kinds=kinds)
    if found.kind == "one":
        return found.row["track"], None
    if found.kind in ("ask", "many"):
        return None, _verdict().Verdict("ask", f"Nothing was changed. {found.text}")
    return None, _refuse(f"No track matches '{target}'.")


def _book(target, statuses=None, roles=None):
    with _conn() as conn:
        found = tracks.match_book(conn, target, statuses=statuses, roles=roles)
    if found.kind == "one":
        return found.row, None
    if found.kind in ("ask", "many"):
        return None, _verdict().Verdict("ask", f"Nothing was changed. {found.text}")
    return None, _refuse(f"No book matches '{target}'.")


def _category(target):
    with _conn() as conn:
        found = tracks.match_category(conn, target)
        names = [c["name"] for c in sorted(tracks.category_ranking(conn), key=lambda c: (c["position"], c["id"]))]
    if found.kind == "one":
        return found.row, None
    if found.kind in ("ask", "many"):
        return None, _verdict().Verdict("ask", f"Nothing was changed. {found.text}")
    listed = f" Your categories: {', '.join(names)}." if names else " You don't have any categories yet."
    return None, _refuse(f"No category matches '{target}'.{listed}")


def _reading(role="main"):
    with _conn() as conn:
        return tracks.reading_book(conn, role)


# ── Schedules ──

def _weekdays(phrase):
    """(weekdays or None for every day, None) or (None, question)."""
    phrase = " ".join((phrase or "").split())
    if not phrase:
        return None, "How often?"
    problem = task_scheduling.repeat_problem(phrase)
    if problem:
        return None, problem
    daily = task_scheduling._DAILY.search(phrase) or re.fullmatch(r"(?:every|each) day|daily", phrase, re.I)
    found = None if daily else task_scheduling.weekday_repeat(phrase)
    if not daily and found is None:
        return None, "How often? Say it like 'every Tuesday' or 'every day'."
    # The whole answer must be a recurrence a track can keep: a clock time, a
    # start condition or any other timing left over is asked about, not dropped.
    clause = daily or found[0]
    leftover = f"{phrase[:clause.start()]} {phrase[clause.end():]}"
    if task_scheduling._CLOCK_TIME.search(leftover) or task_scheduling._TIMING_HINT.search(leftover) \
            or re.search(r"\d", leftover):
        return None, "How often? I can only repeat on days, not at a set time. Say it like 'every Tuesday'."
    if daily:
        return None, None
    days = list(found[1])
    return (days if len(days) < 7 else None), None


# ── Item words: "season 5 episode 3", "starting episode 1", "chapter 4" ──

_ITEM = re.compile(rf"(?:\bseason (?P<season>{NUM}),? )?\b(?P<label>episode|chapter|part|lesson|video|week|"
                   rf"module)s? (?P<item>{NUM})\b", re.I)


def _item(text):
    found = _ITEM.search(text)
    if not found:
        return None
    season = number(found["season"]) if found["season"] else None
    return {"item": number(found["item"]), "season": season, "item_label": found["label"].casefold(),
            "span": found.span()}


# ── Tracks ──

def _swap(intent, utterance, today):
    text = _text(utterance)
    found = re.search(r"\b(?:switch|swap|change|replace)\s+(?:out\s+)?(?:my\s+|the\s+)?(?P<old>.+?)\s+"
                      r"(?:to|for|with)\s+(?P<new>.+)$", text, re.I)
    if not found:
        return _refuse("Say it like 'switch science to Show B'.")
    old, new = found["old"], found["new"]
    old = re.sub(r"\s+(?:track|slot)$", "", old, flags=re.I)
    item = None
    starting = re.search(r"\s*,?\s*\bstarting(?: (?:at|with|on|from))?\s+(.+)$", new, re.I)
    if starting:
        item = _item(starting[1])
        if item is None:
            return _refuse("Which episode does it start on? Say it like 'starting episode 1'.")
        new = new[:starting.start()]
    new = re.sub(r"\s+instead$", "", new, flags=re.I)
    if not new.strip():
        return _refuse("What should it switch to?")
    stray = _stray_timing(intent, utterance, starting[0] if starting else "")
    if stray:
        return _refuse(f"I can't set '{stray}' on a track. Say just the show.")
    if not _plain(utterance, old, new):
        return _refuse("I was not sure you wanted to switch it. Say it like 'switch science to Show B'.")
    track, problem = _track(old)
    if problem:
        return problem
    if track["kind"] in tracks.BUILT_IN:
        return _refuse(f"Switching your {track['name']} track to something else isn't supported. "
                       f"You can remove it.")
    plan = {"op": "swap", "track_id": track["id"], "title": _said_title(new, _new_value(intent)),
            "day": today.isoformat()}
    if item:
        plan.update(item=item["item"], season=item["season"], item_label=item["item_label"])
    return _act("track_swap", plan)


def _new_value(intent):
    import task_intent
    return task_intent.Intent(intent.action, intent.new_value)


def _set_item(intent, utterance, today):
    text = _text(utterance)
    item = _item(text)
    if item is None or item["item"] is None:
        return _refuse("Which episode is it on? Say it like 'Show C is on season 5 episode 3'.")
    rest = (text[:item["span"][0]] + " " + text[item["span"][1]:]).strip()
    named = re.search(r"^(?P<name>.+?)\s+(?:is|are|'s)\s+(?:now\s+)?(?:on|at|up to)\s*$", rest, re.I) or \
        re.search(r"\bof\s+(?P<name>.+)$", rest, re.I) or \
        re.search(r"^(?:set|put)\s+(?:my\s+|the\s+)?(?P<name>.+?)\s+(?:to|on|at)\s*$", rest, re.I)
    target = named["name"] if named else intent.target
    target = re.sub(r"^(?:i'?m|i am)\s+on\s*", "", target or "", flags=re.I).strip()
    if not target:
        return _refuse("Which show do you mean?")
    if not _plain(utterance, target):
        return _refuse("Say it like 'Show C is on season 5 episode 3'.")
    track, problem = _track(target)
    if problem:
        return problem
    if track["kind"] not in ("series", "simple"):
        if track["kind"] == "book":
            return _refuse("For your book, say 'I'm on chapter 4'.")
        return _refuse(f"Your {track['name']} track counts its own place, so I can't set it that way.")
    return _act("track_set_item", {"op": "set_item", "track_id": track["id"], "item": item["item"],
                                   "season": item["season"], "item_label": item["item_label"],
                                   "day": today.isoformat()})


def _add(intent, utterance, today, timing=None):
    text = _text(utterance)
    found = re.search(r"\b(?:add|create|start)\s+(?:a\s+)?(?:new\s+)?track\s+(?:for|called|named|to)?\s*"
                      r"(?P<rest>.+)$", text, re.I)
    if not found:
        return _refuse("Say it like 'add a new track for Show E every Tuesday'.")
    rest = found["rest"]
    item = _item(rest)
    starting = re.search(r"\s*,?\s*\bstarting(?: (?:at|with|on|from))?\s+(?:season \S+,? )?(?:episode|chapter|part|"
                         r"lesson|video|week|module)s? \S+", rest, re.I)
    phrase = timing if timing is not None else intent.timing
    if phrase and timing is None:
        from task_intent import _words
        if _words(phrase) not in _words(utterance):
            return _refuse("I didn't hear that timing. Please say it again.")
    name = rest
    if starting:
        name = name[:starting.start()] + name[starting.end():]
    if phrase:
        name = re.sub(re.escape(phrase), " ", name, flags=re.I)
    repeat = task_scheduling.weekday_repeat(name)
    if repeat is not None:
        if not phrase:
            phrase = repeat[0][0]
        name = name[:repeat[0].start()] + name[repeat[0].end():]
    name = re.sub(r"\s+(?:every|each)\s+day$|\s+daily$", "", " ".join(name.split()), flags=re.I)
    if not phrase and re.search(r"\b(?:every|each) day\b|\bdaily\b", rest, re.I):
        phrase = "every day"
    name = _clean(name)
    if intent.target and task_matching.normalize(intent.target) == task_matching.normalize(name):
        name = _clean(intent.target)
    if not name:
        return _refuse("What should the track be called?")
    stray = _stray_timing(intent, utterance if timing is None else f"{utterance} {timing}", phrase or "",
                          starting[0] if starting else "")
    if stray:
        return _refuse(f"I can't set '{stray}' on a track. How often should it be? Say it like 'every Tuesday'.")
    weekdays, question = _weekdays(phrase)
    if question:
        return _refuse(question)
    plan = {"op": "add", "name": name, "title": name, "kind": "series" if item else "simple",
            "weekdays": weekdays, "day": today.isoformat()}
    if item:
        plan.update(item=item["item"], season=item["season"], item_label=item["item_label"])
    return _act("track_add", plan)


def _remove(intent, utterance):
    text = _text(utterance)
    found = re.search(r"\b(?:remove|delete|archive|drop|stop)\s+(?:the\s+|my\s+)?(?P<name>.+?)\s+track\b", text, re.I)
    if not found:
        return _refuse("Say it like 'remove the Show B track'.")
    if not _plain(utterance, found["name"]):
        return _refuse("Say it like 'remove the Show B track'.")
    track, problem = _track(found["name"])
    if problem:
        return problem
    return _act("track_remove", {"op": "remove", "track_id": track["id"]}, forced=False)


def _follow(intent, utterance):
    text = _text(utterance)
    stop = re.search(r"\bstop following\s+(?:the\s+latest\s+(?:episodes?\s+)?(?:of|from)\s+)?(?P<name>.+)$", text, re.I)
    start = re.search(r"\bfollow\s+(?:the\s+)?(?:latest|newest)\s+(?:episodes?|ones?|videos?)?\s*(?:of|from)\s+"
                      r"(?P<name>.+)$", text, re.I)
    found = stop or start
    if not found:
        return _refuse("Say it like 'follow the latest episode of Show B'.")
    track, problem = _track(found["name"], kinds=("series", "simple"))
    if problem:
        return problem
    return _act("track_follow", {"op": "unfollow" if stop else "follow", "track_id": track["id"]})


def _link(intent, utterance):
    import media_links
    text = " ".join((utterance or "").split())
    found = re.search(r"\blink\s+(?:my\s+|the\s+)?(?P<name>.+?)\s+to\s+(?P<url>\S+)", text, re.I)
    if not found:
        return _refuse("Say it like 'link Show C to' and the link.")
    url = found["url"].rstrip(".,!?)")
    if media_links.host_kind(url) is None:
        return _refuse("I can only keep https links on youtube.com, youtu.be or podcasts.apple.com.")
    track, problem = _track(found["name"], kinds=("series", "simple"))
    if problem:
        return problem
    return _act("track_link", {"op": "link", "track_id": track["id"], "url": url,
                               "names": [track["name"], track["title"]]})


# ── Books ──

_APPS = (("kindle", r"kindle"), ("libby", r"libby"), ("books", r"apple books|the books app|ibooks|books"))


def book_op(utterance):
    """Whether the words are one of the book phrases, for routing a
    completion that is about a book ("I read both", "I finished my book")."""
    text = _text(utterance).casefold()
    return bool(re.search(r"^i read (?:both|the next (?:one|chapter) too)$|^i (?:just )?finished (?:my|the) book$|"
                          rf"^i read chapter {NUM} of |^i'?m on chapter |^i am on chapter ", text))


def _book_edit(intent, utterance, today):
    text = _text(utterance)
    low = text.casefold()
    if re.search(r"^i (?:also )?read (?:both|the next (?:one|chapter) too)$", low):
        return _act("book_edit", {"op": "extra", "day": today.isoformat()})
    found = re.search(rf"^(?:i'?m|i am|i'm now|i am now) on chapter (?P<n>{NUM})(?: of (?P<title>.+))?$", text, re.I)
    if found:
        return _chapter_op("set_chapter", found, intent)
    found = re.search(rf"^i (?:just )?(?:read|finished) chapter (?P<n>{NUM}) of (?P<title>.+)$", text, re.I)
    if found:
        return _chapter_op("read_chapter", found, intent)
    found = re.search(r"^i (?:just )?finished (?:reading )?(?P<title>.+)$", text, re.I)
    if found:
        title = found["title"]
        if re.fullmatch(r"(?:my|the) book", title, re.I):
            book = _reading()
            if book is None:
                return _refuse("You're not reading a main book right now.")
        else:
            book, problem = _book(title, statuses=("reading",))
            if problem:
                return problem
        return _act("book_edit", {"op": "finish", "book_id": book["id"]}, forced=False)
    pairs = parse_toc(text)
    if pairs is not None:
        return _toc_verdict(pairs)
    if _TOC_START.search(text):
        return _refuse(_TOC_UNCLEAR)
    found = re.search(rf"^chapter (?P<n>{NUM}) (?:was|is|had) (?P<p>{NUM}|\d+) pages?(?: long)?$", text, re.I)
    if found:
        book = _reading()
        if book is None:
            return _refuse("You're not reading a main book right now.")
        return _length_verdict(book, number(found["n"]), number(found["p"]))
    found = re.search(r"^(?:put|move) (?P<title>.+?) (?:next|first|to the front)(?: in (?:my|the) queue)?$", text, re.I)
    after = re.search(r"^(?:put|move) (?P<title>.+?) after (?P<after>.+)$", text, re.I)
    if found or after:
        return _reorder(found or after, after is not None)
    found = re.search(r"^(?:add|put) (?P<title>.+?) (?:to|on) (?:my |the )?reading list(?: in (?P<cat>.+?)"
                      r"(?: category)?)?$", text, re.I)
    if found:
        return _queue_add(found, intent)
    found = re.search(r"^add (?P<title>.+?) to (?:the |my )?(?:list of )?books i(?:'ve| have)? read$", text, re.I)
    if found:
        title = _said_title(found["title"], intent)
        return _act("book_edit", {"op": "read_add", "title": title})
    found = re.search(r"^mark (?P<title>.+?) (?:as )?skimmed$", text, re.I)
    if found:
        book, problem = _book(found["title"], statuses=("finished",))
        if problem:
            return problem
        return _act("book_edit", {"op": "skimmed", "book_id": book["id"]})
    found = re.search(r"^add (?P<title>.+?) to (?:my |the )?on deck(?: list)? (?:in|for|under) (?P<cat>.+?)"
                      r"(?: category)?$", text, re.I)
    if found:
        category, problem = _category(found["cat"])
        if problem:
            return problem
        return _act("book_edit", {"op": "on_deck", "title": _said_title(found["title"], intent),
                                  "category_id": category["id"]})
    found = re.search(r"^put (?P<title>.+?) in (?:the )?(?P<cat>.+?)(?: category)?$", text, re.I)
    if found:
        book, problem = _book(found["title"])
        if problem:
            return problem
        category, problem = _category(found["cat"])
        if problem:
            return problem
        return _act("book_edit", {"op": "category", "book_id": book["id"], "category_id": category["id"]})
    return _app(text)


_APP_PATTERNS = [
    (r"^i have (?:the |a )?(?:physical|print|paper|hard) ?(?:copy|book|cover)? of (?P<title>.+)$", "physical"),
    (r"^i borrowed (?P<title>.+?) (?:on|from|through) libby$", "libby"),
    (r"^(?P<title>.+?) is (?:in|on) (?P<app>kindle|libby|apple books|the books app|ibooks|books)$", None),
    (r"^i'?m reading (?P<title>.+?) (?:in|on) (?P<app>kindle|libby|apple books|the books app|ibooks|books)$", None),
]


def _app(text):
    for pattern, app in _APP_PATTERNS:
        found = re.search(pattern, text, re.I)
        if found:
            if app is None:
                said = found["app"].casefold()
                app = next(key for key, words in _APPS if re.fullmatch(words, said))
            book, problem = _book(found["title"], statuses=("reading", "queued", "on_deck", "finished"))
            if problem:
                return problem
            return _act("book_edit", {"op": "app", "book_id": book["id"], "app": app})
    return _refuse("I didn't catch what to change about your books.")


def _chapter_op(op, found, intent):
    chapter = number(found["n"])
    if found["title"]:
        book, problem = _book(found["title"], statuses=("reading",))
        if problem:
            return problem
    else:
        book = _reading()
        if book is None:
            return _refuse("You're not reading a main book right now.")
    top = book["chapter_count"] or tracks.UNKNOWN_MAX_CHAPTER
    if chapter is None or not 1 <= chapter <= top:
        return _refuse(f"{book['title']} has chapters 1 to {top}.")
    return _act("book_edit", {"op": op, "book_id": book["id"], "chapter": chapter})


_TOC_PAIR = re.compile(rf"\bchapter (?P<c>{NUM})(?: (?:is|starts|begins))?(?: (?:on|at))? page (?P<p>\d+|{NUM})\b",
                       re.I)
_LAST_PAGE = re.compile(rf"\b(?:the )?last page(?: is| was)?(?: page)? (?P<p>\d+|{NUM})\b", re.I)


def parse_toc(text):
    """({chapter: start page}, last page) from "chapter 1 page 1, chapter 2
    page 19, last page 240", or None when the words hold neither."""
    # A number that ends in a conjunction ("page one hundred and") was cut
    # off, so the answer is incomplete: ask again rather than save 100.
    if re.search(r"\b(?:and|plus)\s*[,;.]*\s*$", text, re.I) or re.search(r"\bhundred and\s*[,;.]", text, re.I):
        return None
    starts = {}
    for found in _TOC_PAIR.finditer(text):
        starts[number(found["c"])] = number(found["p"])
    last = _LAST_PAGE.search(text)
    if not starts and not last:
        return None
    # The whole answer must be understood: anything left over (a number phrase
    # that was only partly read) means nothing is saved.
    rest = _LAST_PAGE.sub(" ", _TOC_PAIR.sub(" ", text))
    if re.sub(r"\b(?:and|then|also|next|after that)\b|[\s,;.]+", "", rest, flags=re.I):
        return None
    if None in starts or None in starts.values():
        return None
    return starts, number(last["p"]) if last else None


_TOC_UNCLEAR = ("I didn't catch those page numbers. Say each chapter with its page, like "
                "'chapter 3 starts on page 120'.")


def _toc_verdict(pairs):
    starts, last = pairs
    book = _reading()
    if book is None:
        return _refuse("You're not reading a main book right now.")
    with _conn() as conn:
        known = {n: c["start_page"] for n, c in tracks._chapters(conn, book["id"]).items() if c["start_page"]}
    merged = {**known, **starts}
    ordered = sorted(merged.items())
    for (prev, prev_page), (chapter, page) in zip(ordered, ordered[1:]):
        if page <= prev_page:
            return _refuse(f"Chapter {chapter} starts on page {page}, which isn't after chapter {prev} on page "
                           f"{prev_page}. Which page does chapter {chapter} start on?")
    if last is not None and not ordered:
        return _refuse("Which page does chapter 1 start on?")
    return _act("book_edit", {"op": "toc", "book_id": book["id"], "starts": {str(k): v for k, v in starts.items()},
                              "last_page": last})


def _length_verdict(book, chapter, pages):
    if chapter is None or pages is None:
        return _refuse("How many pages was it? Say it like 'nine pages'.")
    if not 1 <= pages <= 500:
        return _refuse("That doesn't sound like a chapter length.")
    return _act("book_edit", {"op": "chapter_length", "book_id": book["id"], "chapter": chapter, "pages": pages})


def _reorder(found, after):
    with _conn() as conn:
        waiting = tracks.queue(conn)
    if not waiting:
        return _refuse("Your queue is empty.")
    rows = [dict(b, text=b["title"]) for b in waiting]
    pick = task_matching.choose(found["title"], rows)
    if pick.kind != "one":
        return _refuse(f"No book in your queue matches '{found['title']}'." if pick.kind == "none"
                       else pick.text)
    after_id = None
    if after:
        other = task_matching.choose(found["after"], rows)
        if other.kind != "one":
            return _refuse(f"No book in your queue matches '{found['after']}'." if other.kind == "none"
                           else other.text)
        after_id = other.row["id"]
    return _act("book_edit", {"op": "reorder", "book_id": pick.row["id"], "after_id": after_id})


def _queue_add(found, intent):
    title = _said_title(found["title"], intent)
    category_id = None
    if found["cat"]:
        category, problem = _category(found["cat"])
        if problem:
            return problem
        category_id = category["id"]
    with _conn() as conn:
        existing = tracks.match_book(conn, title, statuses=("queued", "reading"))
    if existing.kind == "one" and task_matching.score(title, existing.row["title"]) >= 0.9:
        return _refuse(f"{existing.row['title']} is already on your reading list.")
    return _act("book_edit", {"op": "queue_add", "title": title, "category_id": category_id})


# ── Categories ──

def _category_edit(intent, utterance):
    text = _text(utterance)
    found = re.search(r"^(?:add|create) (?:a |the )?(?:new )?(?:book )?category (?:called |named |for )?(?P<name>.+)$",
                      text, re.I)
    if found:
        return _act("category_edit", {"op": "add", "name": _said_title(found["name"], intent)})
    found = re.search(r"^rename (?:the )?(?:category (?P<a>.+?)|(?P<b>.+?) category) to (?P<new>.+)$", text, re.I)
    if found:
        category, problem = _category(found["a"] or found["b"])
        if problem:
            return problem
        return _act("category_edit", {"op": "rename", "category_id": category["id"],
                                      "name": _clean(found["new"])})
    found = re.search(r"^(?:remove|delete|archive) (?:the )?(?:category (?P<a>.+)|(?P<b>.+?) category)$", text, re.I)
    if found:
        category, problem = _category(found["a"] or found["b"])
        if problem:
            return problem
        return _act("category_edit", {"op": "remove", "category_id": category["id"]}, forced=False)
    weight = None
    found = re.search(r"^(?:weight|double the weight of|double) (?P<name>.+?)(?: double| twice)?$", text, re.I)
    if found and re.search(r"\b(?:double|twice)\b", text, re.I):
        weight = 2.0
    else:
        found = re.search(r"^(?:normal|reset the) weight (?:for|of) (?P<name>.+)$", text, re.I)
        if found:
            weight = 1.0
        else:
            found = re.search(rf"^set (?:the )?(?P<name>.+?) (?:category )?weight to (?P<w>[\d.]+|{NUM}|a quarter|"
                              r"a half|half)$", text, re.I)
            if found:
                spoken = found["w"].casefold()
                weight = {"a quarter": 0.25, "a half": 0.5, "half": 0.5}.get(spoken)
                if weight is None:
                    try:
                        weight = float(spoken)
                    except ValueError:
                        weight = float(number(spoken)) if number(spoken) is not None else None
    if found and weight is not None:
        if not 0.25 <= weight <= 4:
            return _refuse("A weight goes from a quarter to four.")
        category, problem = _category(found["name"])
        if problem:
            return problem
        return _act("category_edit", {"op": "weight", "category_id": category["id"], "weight": weight})
    return _refuse("I didn't catch what to change about your categories.")


# ── Recommendations ──

def _recommend(intent, utterance):
    text = _text(utterance)
    low = text.casefold()
    medium = "podcast" if re.search(r"\bpodcasts?\b", low) else (
        "video" if re.search(r"\b(?:videos?|youtube|channel)\b", low) else "book")
    named = re.search(r"\b(?:something|one|a \w+(?: series)?) (?:from|in) (?:the )?(?P<cat>.+?)(?: category)?(?: instead)?$",
                      text, re.I) or re.search(r"\bfrom (?:the )?(?P<cat>.+?)(?: category)?(?: instead)?$", text, re.I)
    category = None
    if named:
        found, problem = _category(named["cat"])
        if problem:
            return problem
        category = found["name"]
    else:
        about = re.search(r"\babout (?P<cat>.+)$", text, re.I)
        if about:
            with _conn() as conn:
                found = tracks.match_category(conn, about["cat"])
            category = found.row["name"] if found.kind == "one" else None
    return _act("recommend", {"op": "recommend", "medium": medium, "category": category})


_YES = re.compile(r"(?:yes|yeah|yep|yup|sure|ok|okay|please|do it|go ahead|sounds good|let's do it|"
                  r"(?:(?:yes|yeah|sure|ok|okay),? )?(?:please )?add (?:it|that|that one|this one)(?: please)?|"
                  r"yes please)(?:,? (?:please|thanks|thank you|do it|go ahead))?", re.I)
_DEFER = re.compile(r"\b(?:but|not|no|nope|don'?t|do not|wait|later|yet|except|unless|first|if|maybe|actually|"
                    r"hold on|never|instead|only)\b", re.I)


def _yes(said):
    """A whole, unambiguous yes. A reply that goes on to refuse, defer or
    condition it ("okay, but not yet") is not one."""
    said = " ".join((said or "").split()).strip(" .!?,")
    return bool(_YES.fullmatch(said)) and not _DEFER.search(said)
_NO = re.compile(r"^(?:no|nope|nah|not now|no thanks|skip|never mind)\b", re.I)


def accept_phrase(utterance):
    return bool(re.fullmatch(r"(?:(?:yes|yeah|sure|ok|okay),? )?(?:please )?add (?:it|that|that one|this one)"
                             r"(?: please)?", _text(utterance), re.I))


def _accept(intent, utterance, timing=None):
    pick = recommend.pending()
    if pick is None:
        return _refuse("There's no recommendation waiting to add.")
    plan = {"op": "accept", "title": pick["title"]}
    if pick["medium"] == "book":
        return _act("recommend_accept", plan)
    phrase = timing if timing is not None else intent.timing
    if not phrase:
        return _refuse("How often?")
    stray = _stray_timing(intent, f"{utterance} {timing or ''}", phrase)
    if stray:
        return _refuse(f"I can't set '{stray}' on a track. How often? Say it like 'every Tuesday'.")
    weekdays, question = _weekdays(phrase)
    if question:
        return _refuse(question)
    plan["weekdays"] = weekdays
    return _act("recommend_accept", plan)


# ── Answers to her own questions ──

def answer(followup, today):
    """A verdict for an answer to a question Nova asked about tracks, read
    from the question's words, or None when the question was not one of hers."""
    import task_intent
    question, said = followup.question, " ".join(followup.answer.split()).strip(" .!?")
    if tracks.TOC_QUESTION in question or "what's the last page?" in question:
        if _NO.match(said):
            return _refuse("I'll leave the chapter pages unknown.")
        pairs = parse_toc(said)
        if pairs is None and _TOC_START.search(said):
            return _refuse(_TOC_UNCLEAR)
        if pairs is None and (n := number(re.sub(r"^(?:the )?last page(?: is)?\s*|^page\s*", "", said, flags=re.I))):
            pairs = ({}, n) if re.search(r"\blast\b", said, re.I) else None
        return _toc_verdict(pairs) if pairs is not None else None
    asked = re.search(r"How many pages was chapter (\d+)\?", question)
    if asked:
        if _NO.match(said):
            return _refuse(f"I'll leave chapter {asked[1]}'s length unknown.")
        found = re.search(rf"(?P<p>\d+|{NUM})(?: pages?)?(?: long)?$", said, re.I)
        book = _reading()
        if not found or book is None:
            return None
        return _length_verdict(book, int(asked[1]), number(found["p"]))
    if tracks.RECOMMEND_QUESTION in question:
        if _yes(said):
            return _act("recommend", {"op": "recommend", "medium": "book", "category": None})
        if _NO.match(said):
            return task_intent.Verdict("none")
        return None
    if question.endswith("Want me to add it?"):
        if _yes(said):
            return _accept(task_intent.Intent("recommend_accept"), said)
        if _NO.match(said):
            recommend.clear()
            return task_intent.Verdict("none")
        return None
    if question.rstrip().endswith("How often?") or "How often? Say it like" in question:
        # The answer goes to the operation that asked: the words before the
        # question say which. A recommendation waiting from earlier is not it.
        earlier = followup.earlier or ""
        if _yes(earlier) or accept_phrase(earlier):
            pick = recommend.pending()
            if pick is not None and pick["medium"] != "book":
                return _accept(task_intent.Intent("recommend_accept"), earlier, timing=said)
            return None
        if re.search(r"\btrack\b", earlier, re.I):
            return _add(task_intent.Intent("track_add"), earlier, today, timing=said)
    return None


# ── Entry ──

def precedence(utterance):
    """The action his words name regardless of the model's reading, checked
    before the generic add (contract: precedence for overlapping phrases)."""
    text = _text(utterance)
    if re.search(r"^(?:add|put) .+? (?:to|on) (?:my |the )?reading list\b", text, re.I):
        return "book_edit"
    if re.search(r"^add .+? to (?:the |my )?(?:list of )?books i(?:'ve| have)? read$", text, re.I):
        return "book_edit"
    if re.search(r"^(?:add|create|start) (?:a )?(?:new )?track\b", text, re.I):
        return "track_add"
    if recommend.pending() is not None and accept_phrase(text):
        return "recommend_accept"
    # Phrases only a book or a recommendation can mean. Every value in them is
    # read from the words, so the model's reading is not needed; on Nov 29
    # 2026 it filed these under no_change (or two changes, or nothing) and
    # the turns never reached the book or recommend tools.
    if book_op(text) or code_book_phrase(text):
        return "book_edit"
    if _RECOMMEND_PHRASE.search(text):
        return "recommend"
    return None


_TOC_START = re.compile(rf"^(?:chapter {NUM}(?: (?:is|starts|begins))?(?: (?:on|at))? page\b|(?:the )?last page\b)",
                        re.I)
_CHAPTER_LENGTH = re.compile(rf"^chapter {NUM} (?:was|is|had) (?:{NUM}|\d+) pages?(?: long)?$", re.I)
_RECOMMEND_PHRASE = re.compile(
    r"^(?:recommend|suggest)(?: me)? (?:a |an |some |one )?(?:new )?(?:book|podcast|video|youtube|something)\b|"
    r"^give me (?:something|one|a \w+(?: series)?) (?:from|in) ", re.I)


def code_book_phrase(text):
    """A table of contents, a chapter's length, or which app a book is in."""
    if _TOC_START.search(text):      # a half understood one is answered with a question
        return True
    if _CHAPTER_LENGTH.search(text):
        return True
    return any(re.search(pattern, text, re.I) for pattern, _app_name in _APP_PATTERNS)


def validate(intent, utterance, today):
    action = intent.action
    if action == "track_swap":
        return _swap(intent, utterance, today)
    if action == "track_set_item":
        return _set_item(intent, utterance, today)
    if action == "track_add":
        return _add(intent, utterance, today)
    if action == "track_remove":
        return _remove(intent, utterance)
    if action == "track_follow":
        return _follow(intent, utterance)
    if action == "track_link":
        return _link(intent, utterance)
    if action == "book_edit":
        return _book_edit(intent, utterance, today)
    if action == "category_edit":
        return _category_edit(intent, utterance)
    if action == "recommend":
        return _recommend(intent, utterance)
    if action == "recommend_accept":
        return _accept(intent, utterance)
    return _refuse("I didn't catch what you wanted to change. Please say it again.")
