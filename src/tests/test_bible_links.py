"""A4 of docs/work/pause-schedules-coach-contract.md: Bible links built from a
task's assignment, never from its title."""

import random
from datetime import datetime, timezone

import pytest

import bible
import database
import media_links
import tasks_view
import tracks

# Wednesday Nov 25 2026, noon in New York.
NOON_UTC = datetime(2026, 11, 25, 17, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(database, "_utc_now", lambda: NOON_UTC)
    monkeypatch.setattr(tracks, "RANDOM", random.Random(7))
    monkeypatch.setattr(media_links, "FETCH", lambda url, timeout: pytest.fail(f"network read: {url}"))


def test_the_table_has_a_code_for_every_one_of_the_66_books():
    assert len(bible.USFM) == 66 and len(set(bible.USFM.values())) == 66
    assert bible.USFM["1 Samuel"] == "1SA" and bible.USFM["Song of Solomon"] == "SNG"
    assert bible.USFM["Psalms"] == "PSA" and bible.USFM["3 John"] == "3JN" and bible.USFM["Revelation"] == "REV"


@pytest.mark.parametrize("book, chapter, url", [
    ("Acts", 3, "https://www.bible.com/bible/116/ACT.3.NLT"),
    ("1 Samuel", 12, "https://www.bible.com/bible/116/1SA.12.NLT"),
    ("2 Thessalonians", 1, "https://www.bible.com/bible/116/2TH.1.NLT"),
    ("Proverbs", 31, "https://www.bible.com/bible/116/PRO.31.NLT"),
])
def test_chapter_links_use_the_usfm_code_and_the_nlt(book, chapter, url):
    assert bible.chapter_link(book, chapter) == {"url": url, "kind": "youversion", "label": "Open in YouVersion"}


def test_an_unknown_book_or_chapter_has_no_link():
    assert bible.chapter_link("Gizmo", 1) is None and bible.chapter_link("Acts", 99) is None
    assert bible.chapter_link("Acts", 0) is None and bible.link_for_assignment("series:7") is None


def test_the_overview_link_is_an_encoded_search_never_a_video():
    link = bible.overview_link("Acts")
    assert link == {"url": "https://www.youtube.com/results?search_query=BibleProject+overview+Acts",
                    "kind": "youtube", "label": "Find on YouTube"}
    numbered = bible.overview_link("1 Corinthians")
    assert numbered["url"] == "https://www.youtube.com/results?search_query=BibleProject+overview+1+Corinthians"
    assert " " not in numbered["url"]


@pytest.mark.parametrize("assignment, kind, tail", [
    ("proverbs:25", "youversion", "/PRO.25.NLT"),
    ("bible:c1:Acts:3", "youversion", "/ACT.3.NLT"),
    ("bible:c1:1 Samuel:12", "youversion", "/1SA.12.NLT"),
    ("bible_overview:c1:Acts", "youtube", "overview+Acts"),
    ("bible_overview:c2:2 Kings", "youtube", "overview+2+Kings"),
])
def test_links_come_from_the_assignment_string(assignment, kind, tail):
    link = bible.link_for_assignment(assignment)
    assert link["kind"] == kind and link["url"].endswith(tail)


def test_the_proverbs_and_bible_tasks_carry_their_links(db):
    with tracks.creating() as (conn, change):
        proverbs = tracks.insert_track(conn, change, kind="proverbs", name="proverbs", title="Proverbs")
        bible_track = tracks.insert_bible(conn, change, name="bible", opening=("Acts", "Jude"))
    day_tasks = tasks_view.overview()["days"][0]["tasks"]
    by_track = {t["track"]["id"]: t for t in day_tasks if t["track"]}
    assert by_track[proverbs]["title"] == "Proverbs 25"
    assert by_track[proverbs]["link"] == {"url": "https://www.bible.com/bible/116/PRO.25.NLT",
                                          "kind": "youversion", "label": "Open in YouVersion"}
    roles = {t["title"]: t["link"] for t in day_tasks if t["track"] and t["track"]["id"] == bible_track}
    chapter = next(link for title, link in roles.items() if title.startswith("Read Acts"))
    assert chapter["url"] == "https://www.bible.com/bible/116/ACT.1.NLT" and chapter["kind"] == "youversion"
    overview = next(link for title, link in roles.items() if "overview" in title)
    assert overview == bible.overview_link("Acts")


def test_every_other_task_still_has_a_null_link(db):
    task = db.add_task("Plain", "daily")
    assert tasks_view.one(task)["link"] is None
