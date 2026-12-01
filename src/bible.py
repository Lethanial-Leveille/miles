"""The Bible chapter table behind the Bible track (migration 053).

Public reference data: the 66 books of the Protestant canon in canonical
order with their chapter counts, 1,189 chapters in all (a test checks the
total). The order he reads them in is never here: cycle 1 opens with the
books named in his private seed file, and the rest are shuffled once by the
seed (see tracks.shuffled_rest). Proverbs has its own track, numbered by the
day of the month, so the rotation is the other 65.
"""

CHAPTERS = {
    "Genesis": 50, "Exodus": 40, "Leviticus": 27, "Numbers": 36, "Deuteronomy": 34,
    "Joshua": 24, "Judges": 21, "Ruth": 4, "1 Samuel": 31, "2 Samuel": 24,
    "1 Kings": 22, "2 Kings": 25, "1 Chronicles": 29, "2 Chronicles": 36, "Ezra": 10,
    "Nehemiah": 13, "Esther": 10, "Job": 42, "Psalms": 150, "Proverbs": 31,
    "Ecclesiastes": 12, "Song of Solomon": 8, "Isaiah": 66, "Jeremiah": 52, "Lamentations": 5,
    "Ezekiel": 48, "Daniel": 12, "Hosea": 14, "Joel": 3, "Amos": 9,
    "Obadiah": 1, "Jonah": 4, "Micah": 7, "Nahum": 3, "Habakkuk": 3,
    "Zephaniah": 3, "Haggai": 2, "Zechariah": 14, "Malachi": 4,
    "Matthew": 28, "Mark": 16, "Luke": 24, "John": 21, "Acts": 28,
    "Romans": 16, "1 Corinthians": 16, "2 Corinthians": 13, "Galatians": 6, "Ephesians": 6,
    "Philippians": 4, "Colossians": 4, "1 Thessalonians": 5, "2 Thessalonians": 3, "1 Timothy": 6,
    "2 Timothy": 4, "Titus": 3, "Philemon": 1, "Hebrews": 13, "James": 5,
    "1 Peter": 5, "2 Peter": 3, "1 John": 5, "2 John": 1, "3 John": 1,
    "Jude": 1, "Revelation": 22,
}

# The rotation: every book but Proverbs, which is its own daily track.
ROTATION = tuple(book for book in CHAPTERS if book != "Proverbs")


def canonical(name):
    """The table's spelling of a book name, ignoring case and spacing, or None."""
    wanted = " ".join(str(name or "").split()).casefold()
    for book in CHAPTERS:
        if book.casefold() == wanted:
            return book
    return None


# ── Links (piece A4 of docs/work/pause-schedules-coach-contract.md) ──
# Built from a task's assignment, never from its title. USFM codes are the
# YouVersion book codes, in the same order as CHAPTERS.
USFM = dict(zip(CHAPTERS, (
    "GEN EXO LEV NUM DEU JOS JDG RUT 1SA 2SA 1KI 2KI 1CH 2CH EZR NEH EST JOB PSA PRO ECC SNG ISA JER LAM "
    "EZK DAN HOS JOL AMO OBA JON MIC NAM HAB ZEP HAG ZEC MAL MAT MRK LUK JHN ACT ROM 1CO 2CO GAL EPH PHP "
    "COL 1TH 2TH 1TI 2TI TIT PHM HEB JAS 1PE 2PE 1JN 2JN 3JN JUD REV").split()))

YOUVERSION_BIBLE_ID = 116   # NLT


def chapter_link(book, chapter):
    """A universal link the YouVersion app opens when it is installed (Safari
    opens the chapter otherwise), or None for an unknown book or chapter."""
    book = canonical(book)
    if book is None or not isinstance(chapter, int) or not 1 <= chapter <= CHAPTERS[book]:
        return None
    return {"url": f"https://www.bible.com/bible/{YOUVERSION_BIBLE_ID}/{USFM[book]}.{chapter}.NLT",
            "kind": "youversion", "label": "Open in YouVersion"}


def overview_link(book):
    """A YouTube search for the BibleProject overview of a book. A search
    link, so it can never name a wrong video (the owner's decision)."""
    from urllib.parse import quote_plus
    book = canonical(book)
    if book is None:
        return None
    return {"url": "https://www.youtube.com/results?search_query=" + quote_plus(f"BibleProject overview {book}"),
            "kind": "youtube", "label": "Find on YouTube"}


def link_for_assignment(assignment):
    """The link an assignment string carries, or None. Shapes: proverbs:<day>,
    bible:c<cycle>:<Book>:<chapter>, bible_overview:c<cycle>:<Book>."""
    if not isinstance(assignment, str):
        return None
    head, _, rest = assignment.partition(":")
    if head == "proverbs":
        return chapter_link("Proverbs", int(rest)) if rest.isdigit() else None
    if head == "bible":
        middle, _, chapter = rest.rpartition(":")
        _cycle, _, book = middle.partition(":")
        return chapter_link(book, int(chapter)) if chapter.isdigit() else None
    if head == "bible_overview":
        _cycle, _, book = rest.partition(":")
        return overview_link(book)
    return None
