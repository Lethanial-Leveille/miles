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
