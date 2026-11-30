"""Voice and chat for tracks, books, categories, recommendations and links
(piece B of docs/work/tasks-editing-reading-contract.md and its amendments).
Each phrase goes through the intent step, the gate and the one bound tool,
and the reply is the tool's own words. Offline: a fake intent model, a fake
picker and a fake HTTP fetcher, with fake titles only."""

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest

import brain
import database
import media_links
import recommend
import task_changes
import tasks_view
import tracks
from task_intent import Intent
from test_task_intent import block, turn  # noqa: F401  (turn is a fixture)
from test_tracks import feed, make, make_bible, make_books, rows, track_tasks

NOON_UTC = datetime(2026, 11, 25, 17, 0, tzinfo=timezone.utc)
DAY = "2026-11-25"


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    state = {"now": NOON_UTC}
    monkeypatch.setattr(database, "_utc_now", lambda: state["now"])
    monkeypatch.setattr(brain, "_last_exchange", {})
    media_links._FEEDS.clear()
    recommend.clear()
    fetched = []

    def no_network(url, timeout):
        fetched.append(url)
        raise media_links.FetchFailed("no network in tests")
    monkeypatch.setattr(media_links, "FETCH", no_network)
    return state


def say(turn, words, blocks=(), intent=None):
    return asyncio.run(turn.run(words, list(blocks), intent=intent)).text


def changes(db):
    return rows(db, "SELECT * FROM task_changes ORDER BY id")


def track_row(db, track_id):
    return rows(db, "SELECT * FROM tracks WHERE id = ?", track_id)[0]


# ── Editing tracks ──

def test_switch_my_science_thing_to_show_b(turn, db):
    track_id = make("series", name="science", title="Show A", item=4, item_label="episode")
    said = say(turn, "switch my science thing to Show B")
    assert said == "Switched science to Show B. Today's title is Show B."
    assert (track_row(db, track_id)["title"], track_row(db, track_id)["item"]) == ("Show B", None)
    assert tasks_view.one(track_tasks(db, track_id)[0]["id"])["title"] == "Show B"


def test_swap_show_c_for_show_d_starting_episode_one(turn, db):
    track_id = make("simple", name="Show C", title="Show C")
    said = say(turn, "swap Show C for Show D starting episode 1")
    assert said == "Switched Show C to Show D episode 1. Today's title is Show D episode 1."
    row = track_row(db, track_id)
    assert (row["name"], row["kind"], row["item"], row["item_label"]) == ("Show D", "series", 1, "episode")


def test_switch_proverbs_to_psalms_writes_nothing(turn, db):
    make("proverbs", name="proverbs", title="Proverbs")
    before = changes(db)
    said = say(turn, "switch Proverbs to Psalms")
    assert said == ("Nothing was changed. Switching your proverbs track to something else isn't supported. "
                    "You can remove it.")
    assert changes(db) == before


def test_show_c_is_on_season_five_episode_three(turn, db):
    track_id = make("series", name="Show C", title="Show C", item=1, item_label="episode")
    assert say(turn, "Show C is on season 5 episode 3") == "Show C is now on season 5 episode 3."
    assert (track_row(db, track_id)["season"], track_row(db, track_id)["item"]) == (5, 3)


def test_science_is_on_chapter_four(turn, db):
    track_id = make("simple", name="science", title="Course A")
    assert say(turn, "science is on chapter four") == "science is now on chapter 4."
    assert tasks_view.one(track_tasks(db, track_id)[0]["id"])["title"] == "Course A chapter 4"


def test_add_a_new_track_every_tuesday(turn, db):
    said = say(turn, "add a new track for Show E every Tuesday")
    assert said == "Added the Show E track, every Tuesday: Show E."
    track = rows(db, "SELECT * FROM tracks")[0]
    assert (track["kind"], track["weekdays"], track["name"]) == ("simple", "2", "Show E")
    [task] = track_tasks(db, track["id"])
    assert (task["weekdays"], task["track_role"], task["recurrence"]) == ("2", "main", "daily")


def test_add_a_series_track_when_the_words_give_an_item(turn, db):
    said = say(turn, "add a new track for Show F starting episode 1 every Sunday")
    assert said == "Added the Show F track, every Sunday: Show F episode 1."


def test_a_track_without_timing_asks_how_often_then_the_answer_adds_it(turn, db):
    said = say(turn, "add a new track for Show E")
    assert said == "Nothing was changed. How often?"
    assert rows(db, "SELECT * FROM tracks") == []
    said = say(turn, "every Tuesday")
    assert said == "Added the Show E track, every Tuesday: Show E."


def test_f13_a_track_at_a_time_writes_nothing(turn, db):
    said = say(turn, "add a new track for Show E every Tuesday at 9",
               intent=Intent("track_add", "Show E", "every Tuesday"))
    assert said.startswith("Nothing was changed. I can't set 'at 9' on a track.")
    assert rows(db, "SELECT * FROM tracks") == []


def test_remove_the_track_then_undo(turn, db):
    track_id = make("simple", name="Podcast C", title="Listen to Podcast C")
    said = say(turn, "remove the Podcast C track", [block("track_edit", {"op": "remove"})])
    assert said == "Removed the Podcast C track. Its history is kept."
    assert track_row(db, track_id)["archived_at"] is not None
    assert say(turn, "undo that") == "Undid removing the Podcast C track."
    assert track_row(db, track_id)["archived_at"] is None


def test_removing_or_renaming_a_track_task_points_to_the_track(turn, db):
    make("simple", name="Podcast C", title="Listen to Podcast C")
    before = changes(db)
    assert say(turn, "remove Listen to Podcast C for good") == (
        "Nothing was changed. That's your Podcast C track; say 'remove the Podcast C track'.")
    assert say(turn, "rename Listen to Podcast C to Podcast D") == (
        "Nothing was changed. That title comes from your Podcast C track; say 'switch Podcast C to ...'.")
    assert say(turn, "stop repeating Listen to Podcast C") == (
        "Nothing was changed. That's your Podcast C track; say 'remove the Podcast C track'.")
    assert changes(db) == before


def test_make_a_track_task_every_sunday_edits_the_track(turn, db):
    track_id = make("simple", name="Podcast C", title="Listen to Podcast C")
    said = say(turn, "make Listen to Podcast C every Sunday instead",
               [block("task_repeat_edit", {"task": "Listen to Podcast C", "weekdays": [7]})])
    assert said == "Listen to Podcast C now repeats every Sunday."
    assert track_row(db, track_id)["weekdays"] == "7" and track_tasks(db, track_id)[0]["weekdays"] == "7"


def test_complete_a_bible_task_by_voice_advances(turn, db):
    track_id = make_bible(("Genesis",))
    said = say(turn, "mark Read Genesis 1 done", [block("task_complete", {"task": "Read Genesis 1"})])
    assert said == "Marked done: Read Genesis 1."
    assert json.loads(track_row(db, track_id)["state"])["chapter"] == 2
    assert say(turn, "undo") == "Undid marking Read Genesis 1 done."
    assert json.loads(track_row(db, track_id)["state"])["chapter"] == 1


def test_follow_and_stop_following(turn, db):
    track_id = make("simple", name="Show B", title="Watch Show B",
                    link="https://www.youtube.com/playlist?list=PLfakeplaylist01", link_kind="youtube")
    assert say(turn, "follow the latest episode of Show B").startswith("Following the latest episode of Show B.")
    assert track_row(db, track_id)["follow"] == "latest"
    assert say(turn, "stop following Show B").startswith("Stopped following Show B.")
    assert track_row(db, track_id)["follow"] is None


# ── Links he gives ──

@pytest.fixture
def web(monkeypatch):
    pages = {}
    calls = []

    def fetch(url, timeout):
        assert timeout == 5
        calls.append(url)
        for prefix, answer in pages.items():
            if url.startswith(prefix):
                if isinstance(answer, Exception):
                    raise answer
                return answer
        return 404, ""
    monkeypatch.setattr(media_links, "FETCH", fetch)
    return pages, calls


def test_a_spotify_link_is_refused_and_nothing_is_fetched(turn, db, web):
    make("simple", name="Show C", title="Show C")
    said = say(turn, "link Show C to https://open.spotify.com/show/fake")
    assert said == "Nothing was changed. I can only keep https links on youtube.com, youtu.be or podcasts.apple.com."
    assert web[1] == []


def test_a_channel_link_is_accepted_on_a_matching_200_page_and_refused_on_404(turn, db, web):
    track_id = make("simple", name="Show C", title="Show C")
    pages, _ = web
    pages["https://www.youtube.com/@fakeshowc"] = (200, "<html><title>Show C - YouTube</title></html>")
    assert say(turn, "link Show C to https://www.youtube.com/@fakeshowc") == "Linked Show C. Its task opens it now."
    assert (track_row(db, track_id)["link"], track_row(db, track_id)["link_kind"]) == (
        "https://www.youtube.com/@fakeshowc", "youtube")
    said = say(turn, "link Show C to https://www.youtube.com/@fakemissing")
    assert said == "Nothing was changed. I couldn't check that link."
    assert track_row(db, track_id)["link"] == "https://www.youtube.com/@fakeshowc"


def test_a_playlist_link_needs_a_matching_oembed_title(turn, db, web):
    track_id = make("simple", name="Show C", title="Show C")
    pages, _ = web
    pages["https://www.youtube.com/oembed"] = (200, json.dumps({"title": "Show Z", "type": "rich"}))
    said = say(turn, "link Show C to https://www.youtube.com/playlist?list=PLfake0001")
    assert said == "Nothing was changed. That link is for something else."
    assert track_row(db, track_id)["link"] is None


# ── Books by voice ──

def main_books(db, *extra):
    ids, track_id = make_books({"title": "Book A", "status": "reading"}, *extra)
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE books SET toc_asked = 1 WHERE id = ?", (ids[0],))
    return ids, track_id


def test_im_on_chapter_four(turn, db):
    (book,), _ = main_books(db)
    assert say(turn, "I'm on chapter 4") == "You're on chapter 4 of Book A."
    assert say(turn, "I'm on chapter 900") == "Nothing was changed. Book A has chapters 1 to 200."


def test_passive_book_by_voice(turn, db):
    main_books(db, {"title": "Book C", "role": "passive", "status": "reading"})
    assert say(turn, "I read chapter 3 of Book C") == "Got it. Next up in Book C is chapter 4."
    assert say(turn, "I'm on chapter 6 of Book C") == "You're on chapter 6 of Book C."
    said = say(turn, "I finished Book C", [block("book_edit", {"op": "finish"})],
               intent=Intent("task_complete", "Book C"))
    assert said == "That finishes Book C. It's on your read list."


def test_i_finished_my_book_with_an_unknown_count(turn, db):
    main_books(db, {"title": "Book B", "status": "queued", "position": 1})
    said = say(turn, "I finished my book", [block("book_edit", {"op": "finish"})])
    assert said == f"That finishes Book A. Next is Book B. {tracks.TOC_QUESTION}"


def test_i_read_both(turn, db):
    (book,), track_id = main_books(db)
    [task] = track_tasks(db, track_id)
    assert say(turn, "I read both").startswith("Nothing was changed. Check off today's chapter first")
    database.complete_task(task["id"])
    assert say(turn, "I read both").startswith("Nice. Chapter 2 of Book A counts too.")


def test_table_of_contents_over_two_messages(turn, db):
    (book,), _ = main_books(db)
    said = say(turn, "chapter 1 page 1, chapter 2 page 19")
    assert said == "Saved the start pages for chapters 1 and 2. What page does the next chapter start on, or what's the last page?"
    said = say(turn, "the last page is 40")
    assert said == "Saved the last page. Book A has 2 chapters."
    assert rows(db, "SELECT chapter_count FROM books")[0]["chapter_count"] == 2


def test_a_non_increasing_table_of_contents_is_refused(turn, db):
    main_books(db)
    said = say(turn, "chapter 1 page 10, chapter 2 page 4")
    assert said.startswith("Nothing was changed. Chapter 2 starts on page 4")
    assert rows(db, "SELECT * FROM book_chapters") == []


def test_a_spoken_three_digit_page_is_read_whole(turn, db):
    main_books(db)
    said = say(turn, "chapter three starts on page one hundred and twenty")
    assert said.startswith("Saved the start page for chapter 3")
    assert rows(db, "SELECT chapter, start_page FROM book_chapters") == [{"chapter": 3, "start_page": 120}]
    assert tracks_intent_number("a hundred") == 100 and tracks_intent_number("two hundred fifty") == 250


def test_a_page_phrase_that_is_not_fully_understood_saves_nothing(turn, db):
    main_books(db)
    said = say(turn, "chapter three starts on page one thousand")
    assert said.startswith("Nothing was changed. I didn't catch those page numbers")
    said = say(turn, "chapter 1 page 1, chapter 2 page 19 or so, whatever")
    assert said.startswith("Nothing was changed. I didn't catch those page numbers")
    assert rows(db, "SELECT * FROM book_chapters") == []


def test_a_page_number_cut_off_at_a_conjunction_asks_again(turn, db):
    main_books(db)
    said = say(turn, "chapter three starts on page one hundred and")
    assert said.startswith("Nothing was changed. I didn't catch those page numbers")
    said = say(turn, "chapter 1 page 1, chapter 2 page one hundred and, chapter 3 page 140")
    assert said.startswith("Nothing was changed. I didn't catch those page numbers")
    said = say(turn, "the last page is one hundred and")
    assert said.startswith("Nothing was changed. I didn't catch those page numbers")
    assert rows(db, "SELECT * FROM book_chapters") == []
    assert tracks_intent_number("one hundred and") is None


def tracks_intent_number(words):
    import track_intent
    return track_intent.number(words)


def test_how_many_pages_answer_is_stored(turn, db):
    (book,), track_id = main_books(db)
    [task] = track_tasks(db, track_id)
    assert say(turn, "mark Read Book A chapter 1 done",
               [block("task_complete", {"task": "Read Book A chapter 1"})]) == "Marked done: Read Book A chapter 1. How many pages was chapter 1?"
    assert say(turn, "nine") == "Saved: chapter 1 of Book A was 9 pages."
    assert rows(db, "SELECT pages FROM book_chapters")[0]["pages"] == 9


def test_a_tasks_tab_check_off_asks_its_length_question_once_in_the_next_turn(turn, db):
    from fastapi.testclient import TestClient
    import server
    (book,), track_id = main_books(db)
    [task] = track_tasks(db, track_id)
    server.app.dependency_overrides[server.get_current_user] = lambda: "fake-actor"
    try:
        done = TestClient(server.app).post(f"/tasks/{task['id']}/complete", json={"day": DAY})
    finally:
        server.app.dependency_overrides.clear()
    assert done.status_code == 200
    # Asked in his next turn, whatever it was about, after the reply.
    reply = asyncio.run(turn.run("thanks", [], draft="You're welcome.")).text
    assert reply == "You're welcome. How many pages was chapter 1?"
    assert say(turn, "nine") == "Saved: chapter 1 of Book A was 9 pages."
    assert rows(db, "SELECT pages FROM book_chapters")[0]["pages"] == 9
    # Once only.
    assert asyncio.run(turn.run("thanks", [], draft="You're welcome.")).text == "You're welcome."


def test_a_queued_question_waits_when_the_reply_asks_its_own(turn, db):
    (book,), track_id = main_books(db)
    [task] = track_tasks(db, track_id)
    database.complete_task(task["id"])
    tracks.queue_question("How many pages was chapter 1?", task["id"], DAY)
    assert asyncio.run(turn.run("hello", [], draft="Want to hear the news?")).text == "Want to hear the news?"
    assert tracks.queued_question() is not None
    tasks_view.apply_completion(task["id"], DAY, complete=False)
    # Reopened since: the question no longer applies and is dropped.
    assert asyncio.run(turn.run("thanks", [], draft="You're welcome.")).text == "You're welcome."


def test_reorder_by_voice(turn, db):
    main_books(db, {"title": "Book B", "status": "queued", "position": 1},
               {"title": "Book D", "status": "queued", "position": 2})
    assert say(turn, "put Book D next") == "Your queue is now: Book D, Book B."
    assert say(turn, "move Book D after Book B") == "Your queue is now: Book B, Book D."
    assert say(turn, "put Book Z next").startswith("Nothing was changed. No book in your queue matches")


def test_reading_list_books_ive_read_and_skimmed(turn, db):
    main_books(db)
    assert say(turn, "add Book E to my reading list") == "Added Book E to your reading list."
    assert say(turn, "add Book F to books I've read") == "Added Book F to the books you've read."
    assert say(turn, "mark Book F as skimmed") == "Marked Book F as skimmed. It's off your read list."


@pytest.mark.parametrize("words, app", [("Book A is in Kindle", "kindle"), ("Book A is in Apple Books", "books"),
                                        ("I borrowed Book A on Libby", "libby"),
                                        ("I have the physical copy of Book A", "physical")])
def test_which_app_a_book_is_in(turn, db, words, app):
    main_books(db)
    say(turn, words)
    assert rows(db, "SELECT app FROM books")[0]["app"] == app


# ── Categories ──

def test_category_phrases(turn, db):
    assert say(turn, "add a category History") == "Added the History category."
    assert say(turn, "add a category Fiction") == "Added the Fiction category."
    assert say(turn, "rename category History to World history") == "Renamed the History category to World history."
    assert say(turn, "weight World history double") == "World history now has weight 2."
    assert say(turn, "normal weight for World history") == "World history is back to normal weight."
    assert say(turn, "set World history weight to 3") == "World history now has weight 3."
    assert say(turn, "set World history weight to 9") == "Nothing was changed. A weight goes from a quarter to four."
    said = say(turn, "remove category Fiction", [block("category_edit", {"op": "remove"})])
    assert said == "Removed the Fiction category."
    assert say(turn, "undo") == "Undid removing the Fiction category."


def test_put_a_book_in_a_category_and_on_deck(turn, db):
    main_books(db)
    tracks.add_category("History")
    assert say(turn, "put Book A in History") == "Put Book A in History."
    assert say(turn, "add Book G to my on deck list in History") == "Added Book G to your on deck list in History."
    assert rows(db, "SELECT status FROM books WHERE title = 'Book G'")[0]["status"] == "on_deck"
    assert database.tasks_today() and all("Book G" not in r[1] for r in database.tasks_today())


# ── Recommendations ──

@pytest.fixture
def picker(monkeypatch):
    picks, seen = [], []

    def pick(context):
        seen.append(context)
        return picks.pop(0) if picks else None
    monkeypatch.setattr(recommend, "PICKER", pick)
    return picks, seen


def book_pick(title, year=2011, url=""):
    return {"title": title, "author": "Author Q", "year": year, "reason": "it fits", "url": url}


def test_recommend_a_book_then_yes_queues_it(turn, db, picker):
    picks, seen = picker
    main_books(db)
    tracks.add_category("History")
    picks.append(book_pick("Novel N"))
    said = say(turn, "recommend a book")
    assert said == ("Try Novel N by Author Q, from History: it fits. Check Libby for a free loan. Want me to add it?")
    assert seen[0]["category"] == "History"
    assert say(turn, "yes") == "Added Novel N to your reading list."
    book = rows(db, "SELECT * FROM books WHERE title = 'Novel N'")[0]
    assert (book["status"], book["category_id"]) == ("queued", 1)


def test_the_public_domain_note_says_likely(db, picker):
    picks, _ = picker
    picks.append(book_pick("Book P", year=1903))
    said, link = recommend.recommend("book")
    assert "Likely public domain (first published 1903), so it's probably free on Apple Books or Kindle." in said
    assert link is None and "is on Libby" not in said and "is free" not in said


def test_a_recommendation_never_returns_a_book_in_any_row_and_retries_once(db, picker):
    picks, seen = picker
    make_books({"title": "Book A", "status": "reading"}, {"title": "Book B", "status": "queued", "position": 1})
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("INSERT INTO books (title, role, status, skimmed) VALUES ('Book S', 'main', 'finished', 1)")
    picks.extend([book_pick("Book S"), book_pick("Book B")])
    said, _ = recommend.recommend("book")
    assert said == "I couldn't find a new pick right now."
    assert "Book S" in seen[1]["exclude"] and recommend.pending() is None
    picks.extend([book_pick("Book A"), book_pick("Novel N")])
    said, _ = recommend.recommend("book")
    assert said.startswith("Try Novel N")


def on_deck_rows(db, *titles):
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        for title in titles:
            conn.execute("INSERT INTO books (title, role, status, category_id) VALUES (?, 'main', 'on_deck', 1)",
                         (title,))


def test_a_subtitled_copy_of_a_held_book_is_not_offered_again(db, picker):
    picks, _ = picker
    make_books({"title": "Deep Work", "status": "reading"})
    picks.extend([book_pick("Deep Work Rules"), book_pick("Novel N")])
    said, _ = recommend.recommend("book")
    assert said.startswith("Try Novel N")


def test_an_on_deck_pick_resolves_one_exact_row_and_speaks_its_title(db, picker):
    picks, _ = picker
    tracks.add_category("History")
    on_deck_rows(db, "Atlas Workbook", "Atlas")
    picks.append(book_pick("Atlas"))
    said, _ = recommend.recommend("book")
    pending = recommend.pending()
    assert said.startswith("Try Atlas by") and pending["title"] == "Atlas"
    assert rows(db, "SELECT title FROM books WHERE id = ?", pending["on_deck_id"])[0]["title"] == "Atlas"


def test_an_ambiguous_on_deck_pick_is_not_offered(db, picker):
    picks, _ = picker
    tracks.add_category("History")
    on_deck_rows(db, "Atlas Of Roads", "Atlas Of Rivers")
    picks.extend([book_pick("Atlas"), book_pick("Novel N")])
    said, _ = recommend.recommend("book")
    assert said.startswith("Try Novel N") and recommend.pending()["on_deck_id"] is None


def test_accepting_a_pick_whose_on_deck_row_moved_changes_nothing(db, picker):
    picks, _ = picker
    tracks.add_category("History")
    tracks.add_on_deck("Atlas", 1)
    picks.append(book_pick("Atlas"))
    recommend.recommend("book")
    pending = recommend.pending()
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE books SET status = 'finished' WHERE id = ?", (pending["on_deck_id"],))
    with pytest.raises(tracks.TrackRefused):
        recommend.accept(pending)
    assert rows(db, "SELECT status FROM books")[0]["status"] == "finished"


def test_an_on_deck_pick_is_allowed_and_preferred(db, picker):
    picks, seen = picker
    tracks.add_category("History")
    tracks.add_on_deck("Book G", 1)
    picks.append(book_pick("Book G"))
    said, _ = recommend.recommend("book")
    assert said.startswith("Try Book G") and seen[0]["on_deck"] == ["Book G"]
    assert recommend.pending()["on_deck_id"] is not None


def test_accepting_an_on_deck_pick_starts_reading_when_the_queue_is_empty(turn, db, picker):
    picks, _ = picker
    make_books(track=True)
    tracks.add_category("History")
    tracks.add_on_deck("Book G", 1)
    picks.append(book_pick("Book G"))
    say(turn, "recommend a book")
    said = say(turn, "add it")
    assert said.startswith("Added Book G. You're reading it now")
    assert [b["status"] for b in rows(db, "SELECT status FROM books")] == ["reading"]


def test_recommendations_ignore_pending_memories(db, picker):
    picks, seen = picker
    database.save_memory("Fake approved reading note", category="reading")
    database.save_memory("Fake pending reading note", category="reading", status="pending")
    picks.append(book_pick("Novel N"))
    recommend.recommend("book")
    assert seen[0]["memories"] == ["Fake approved reading note"]


def test_skimmed_books_are_excluded_from_recommendations(db, picker):
    picks, seen = picker
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("INSERT INTO books (title, role, status, skimmed) VALUES ('Book S', 'main', 'finished', 1)")
    picks.append(book_pick("Novel N"))
    recommend.recommend("book")
    assert "Book S" in seen[0]["exclude"] and seen[0]["skimmed"] == ["Book S"]


def test_the_override_picks_from_the_named_category_and_an_unknown_one_lists_them(turn, db, picker):
    picks, seen = picker
    tracks.add_category("History")
    tracks.add_category("Science")
    picks.append(book_pick("Novel N"))
    said = say(turn, "give me something from Science instead")
    assert said.startswith("Try Novel N by Author Q, from Science") and seen[0]["category"] == "Science"
    said = say(turn, "give me something from Poetry instead")
    assert said == "Nothing was changed. No category matches 'Poetry'. Your categories: History, Science."


def test_a_podcast_link_comes_from_the_lookup_never_the_model(turn, db, picker, web):
    picks, _ = picker
    pages, _ = web
    pages["https://itunes.apple.com/search"] = (200, json.dumps({"results": [
        {"collectionName": "Podcast Q", "artistName": "Host Q",
         "collectionViewUrl": "https://podcasts.apple.com/us/podcast/podcast-q/id100?uo=4"}]}))
    picks.append(book_pick("Podcast Q", url="https://evil.example/podcast"))
    said, link = recommend.recommend("podcast")
    assert link == {"url": "https://podcasts.apple.com/us/podcast/podcast-q/id100", "kind": "apple_podcasts",
                    "label": "Open in Apple Podcasts"}
    assert "evil" not in said


def test_a_lookup_timeout_says_no_link(db, picker, web):
    picks, _ = picker
    pages, _ = web
    pages["https://itunes.apple.com/search"] = media_links.FetchFailed("timeout")
    picks.append(book_pick("Podcast Q"))
    said, link = recommend.recommend("podcast")
    assert link is None and said.endswith("I couldn't find a link. Want me to add it?")


def test_a_video_url_that_fails_oembed_or_mismatches_is_dropped(db, picker, web):
    picks, _ = picker
    pages, _ = web
    picks.append(book_pick("Show Q", url="https://www.youtube.com/playlist?list=PLfake404"))
    assert recommend.recommend("video")[1] is None
    pages["https://www.youtube.com/oembed"] = (200, json.dumps({"title": "Show Other"}))
    picks.append(book_pick("Show Q", url="https://www.youtube.com/playlist?list=PLfake0002"))
    assert recommend.recommend("video")[1] is None
    pages["https://www.youtube.com/oembed"] = (200, json.dumps({"title": "Show Q"}))
    picks.append(book_pick("Show Q", url="https://www.youtube.com/playlist?list=PLfake0003"))
    assert recommend.recommend("video")[1]["url"] == "https://www.youtube.com/playlist?list=PLfake0003"


def test_a_recommendation_excludes_an_existing_or_archived_track_title(db, picker):
    picks, seen = picker
    old = make("simple", name="Podcast C", title="Podcast C")
    tracks.remove_track(old)
    picks.extend([book_pick("Podcast C"), book_pick("Radio Hour")])
    said, _ = recommend.recommend("podcast")
    assert said.startswith("Try Radio Hour")


def test_an_accepted_podcast_pick_asks_how_often_and_writes_nothing_until_answered(turn, db, picker, web):
    picks, _ = picker
    pages, _ = web
    pages["https://itunes.apple.com/search"] = (200, json.dumps({"results": [
        {"collectionName": "Podcast Q", "collectionViewUrl": "https://podcasts.apple.com/us/podcast/q/id100?uo=4"}]}))
    picks.append(book_pick("Podcast Q"))
    say(turn, "recommend a podcast")
    before = changes(db)
    assert say(turn, "yes") == "Nothing was changed. How often?"
    assert changes(db) == before and rows(db, "SELECT * FROM tracks") == []
    assert say(turn, "every Tuesday") == "Added the Podcast Q track, every Tuesday: Podcast Q."
    track = rows(db, "SELECT * FROM tracks")[0]
    assert (track["link"], track["link_kind"], track["weekdays"]) == (
        "https://podcasts.apple.com/us/podcast/q/id100", "apple_podcasts", "2")


def test_a_how_often_answer_goes_to_the_track_just_asked_for_not_an_old_recommendation(turn, db, picker, web):
    picks, _ = picker
    pages, _ = web
    pages["https://itunes.apple.com/search"] = (200, json.dumps({"results": [
        {"collectionName": "Podcast Q", "collectionViewUrl": "https://podcasts.apple.com/us/podcast/q/id100?uo=4"}]}))
    picks.append(book_pick("Podcast Q"))
    say(turn, "recommend a podcast")                      # left unanswered
    assert say(turn, "add a new track for Show E") == "Nothing was changed. How often?"
    assert say(turn, "every Tuesday") == "Added the Show E track, every Tuesday: Show E."
    assert [t["name"] for t in rows(db, "SELECT name FROM tracks")] == ["Show E"]


@pytest.mark.parametrize("reply", ["Okay, but not yet.", "yes but later", "sure if it's free", "okay, wait"])
def test_a_deferred_yes_does_not_add_the_book(turn, db, picker, reply):
    picks, _ = picker
    main_books(db)
    picks.append(book_pick("Novel N"))
    say(turn, "recommend a book")
    before = changes(db)
    say(turn, reply)
    assert changes(db) == before
    assert rows(db, "SELECT * FROM books WHERE title = 'Novel N'") == []


def test_a_timing_answer_with_a_clock_time_asks_again_and_writes_nothing(turn, db):
    assert say(turn, "add a new track for Show E") == "Nothing was changed. How often?"
    said = say(turn, "every Tuesday at 9")
    assert said.startswith("Nothing was changed. How often?")
    assert rows(db, "SELECT * FROM tracks") == []


def test_after_finishing_the_last_book_yes_runs_the_recommender(turn, db, picker):
    picks, _ = picker
    (book,), track_id = main_books(db)
    with closing(sqlite3.connect(db.DB_PATH)) as conn, conn:
        conn.execute("UPDATE books SET chapter_count = 1")
    said = say(turn, "mark Read Book A chapter 1 done", [block("task_complete", {"task": "Read Book A chapter 1"})])
    assert said.endswith("Want a recommendation for your next book?")
    picks.append(book_pick("Novel N"))
    assert say(turn, "yes").startswith("Try Novel N")
    assert say(turn, "yes").startswith("Added Novel N. You're reading it now")


def test_the_recommendation_reply_carries_its_link(turn, db, picker, web):
    picks, _ = picker
    pages, _ = web
    pages["https://itunes.apple.com/search"] = (200, json.dumps({"results": [
        {"collectionName": "Podcast Q", "collectionViewUrl": "https://podcasts.apple.com/us/podcast/q/id100?uo=4"}]}))
    picks.append(book_pick("Podcast Q"))
    result = asyncio.run(turn.run("recommend a podcast", [], channel="text", device="app"))
    assert result.text.startswith("Try Podcast Q")
    assert result.link == {"url": "https://podcasts.apple.com/us/podcast/q/id100", "kind": "apple_podcasts",
                           "label": "Open in Apple Podcasts"}
    # An ordinary turn carries none.
    assert asyncio.run(turn.run("add a category History", [], channel="text", device="app")).link is None


# ── The real model's misreadings (Nov 29 2026 scenario run) ──
# Each phrase below only a book or a recommendation can mean, and code reads
# every value from the words, so a no_change, a "two changes" or an
# unparseable intent still reaches the right tool.

def test_im_on_chapter_four_read_as_no_change(turn, db):
    main_books(db)
    assert say(turn, "I'm on chapter 4", intent=Intent("no_change")) == "You're on chapter 4 of Book A."


def test_a_table_of_contents_read_as_two_changes_is_one(turn, db):
    main_books(db)
    said = say(turn, "Chapter 1 page 1, chapter 2 page 19", intent=Intent("book_edit", "", "", True))
    assert said.startswith("Saved the start pages for chapters 1 and 2.")
    assert len(rows(db, "SELECT * FROM book_chapters")) == 2


def test_a_table_of_contents_with_no_intent_reading_is_still_read(db):
    import task_intent
    main_books(db)
    verdict = task_intent.validate(None, "Chapter 1 page 10, chapter 2 page 4")
    assert verdict.kind == "refuse" and verdict.text.startswith("Nothing was changed. Chapter 2 starts on page 4")


def test_an_unparsed_intent_is_still_refused_for_anything_else(db):
    import task_intent
    verdict = task_intent.validate(None, "add call the bank")
    assert verdict.text == "Nothing was changed. I didn't catch what you wanted to change. Please say it again."


def test_the_physical_copy_read_as_no_change(turn, db):
    main_books(db)
    say(turn, "I have the physical copy of Book A", intent=Intent("no_change"))
    assert rows(db, "SELECT app FROM books")[0]["app"] == "physical"


def test_an_unknown_category_read_as_no_change_lists_them(turn, db, picker):
    tracks.add_category("History")
    said = say(turn, "Give me something from Poetry instead", intent=Intent("no_change"))
    assert said == "Nothing was changed. No category matches 'Poetry'. Your categories: History."


def test_recommend_a_book_read_as_no_change_is_said_by_code(turn, db, picker):
    picks, _ = picker
    tracks.add_category("History")
    picks.append(book_pick("Novel N"))
    said = say(turn, "Recommend a book", intent=Intent("no_change"))
    assert said == "Try Novel N by Author Q, from History: it fits. Check Libby for a free loan. Want me to add it?"
    assert rows(db, "SELECT * FROM books") == []


def test_a_podcast_read_as_no_change_then_yes_asks_how_often(turn, db, picker, web):
    picks, _ = picker
    picks.append(book_pick("Podcast Q"))
    said = say(turn, "Recommend a podcast", intent=Intent("no_change"))
    assert said.endswith("Want me to add it?")
    assert say(turn, "Yes") == "Nothing was changed. How often?"


def test_what_books_have_i_read_is_said_by_code_with_no_claim_word(turn, db):
    with tracks.creating() as (conn, change):
        book = tracks.insert_book(conn, change, title="Book F", status="finished")
        conn.execute("UPDATE books SET finished_on = '2026-10-01' WHERE id = ?", (book,))
    said = say(turn, "What books have I read", intent=Intent("no_change"))
    assert said == "Books you've read: Book F (October 1, 2026)."
    assert turn.offered == [] and "finished" not in said.lower()
