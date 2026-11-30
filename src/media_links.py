"""Links for shows, podcasts and videos, checked by code and never typed by
the model (contract amendment "Media and links", Nov 29 2026).

Every network read goes through one fetcher, FETCH, so tests replace it and
never touch the network. A fetch has a 5 second timeout; a timeout, an error
status or an unreadable answer all count as "no link".

What the probe recorded (read only, no keys):
- iTunes Search (itunes.apple.com/search?media=podcast&term=...) answers
  collectionName, artistName and collectionViewUrl; the right show was first.
- YouTube oEmbed (youtube.com/oembed?url=...&format=json) answers 200 with
  title and author_name for a real video or playlist, 400 for a made up one,
  and does not take channel URLs.
- A channel page (youtube.com/@handle) answers 200 with a <title> of
  "<channel name> - YouTube", 404 for a made up handle.
- A playlist feed (youtube.com/feeds/videos.xml?playlist_id=...) is Atom with
  yt:videoId, title and published per entry.
"""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree

import task_matching

TIMEOUT_S = 5.0
FEED_CACHE_S = 3600

# Hosts a link may be on. Spotify is not allowed: he uses Apple Podcasts and YouTube.
YOUTUBE_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"})
PODCAST_HOSTS = frozenset({"podcasts.apple.com"})


class FetchFailed(Exception):
    """The fetch timed out, failed, or could not be read."""


def _real_fetch(url, timeout=TIMEOUT_S):
    """(status, body text). An HTTP error status is returned, not raised; a
    timeout or a connection failure raises FetchFailed."""
    request = urllib.request.Request(url, headers={"User-Agent": "miles-links/1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(2_000_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, ""
    except Exception as exc:
        raise FetchFailed(type(exc).__name__) from None


# The one seam. A test sets media_links.FETCH to a function (url, timeout) -> (status, text).
FETCH = _real_fetch


def _get(url):
    try:
        return FETCH(url, TIMEOUT_S)
    except FetchFailed:
        raise
    except Exception as exc:
        raise FetchFailed(type(exc).__name__) from None


def matches(name, title):
    """The matching rule, either way round: the pick's name and the title the
    service answered name the same thing (an exact or contained match)."""
    return max(task_matching.score(name, title), task_matching.score(title, name)) >= 0.9


# ── Podcasts: iTunes Search ──

def podcast_link(title):
    """The Apple Podcasts URL for a show, from iTunes Search, or None. The
    first result whose name matches is used, with ?uo=4 removed."""
    url = ("https://itunes.apple.com/search?" +
           urllib.parse.urlencode({"media": "podcast", "term": title, "limit": 10}))
    try:
        status, body = _get(url)
        if status != 200:
            return None
        results = json.loads(body).get("results", [])
    except (FetchFailed, ValueError, AttributeError):
        return None
    for result in results if isinstance(results, list) else []:
        if not isinstance(result, dict):
            continue
        name, view = result.get("collectionName"), result.get("collectionViewUrl")
        if isinstance(name, str) and isinstance(view, str) and matches(title, name):
            return _without_uo(view)
    return None


def _without_uo(url):
    parts = urllib.parse.urlsplit(url)
    query = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query) if k != "uo"]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


def _podcast_id(url):
    found = re.search(r"/id(\d+)", urllib.parse.urlsplit(url).path)
    return found[1] if found else None


# ── YouTube ──

def oembed_title(url):
    """The title oEmbed answers for a video or playlist URL, or None."""
    query = urllib.parse.urlencode({"url": url, "format": "json"})
    try:
        status, body = _get(f"https://www.youtube.com/oembed?{query}")
        if status != 200:
            return None
        title = json.loads(body).get("title")
    except (FetchFailed, ValueError, AttributeError):
        return None
    return title if isinstance(title, str) and title.strip() else None


def video_link(url, title):
    """The model's proposed YouTube URL, kept only when it is on an allowed
    host, oEmbed answers 200, and the answered title matches the pick."""
    if host_kind(url) != "youtube":
        return None
    answered = oembed_title(url)
    return url if answered and matches(title, answered) else None


def channel_title(url):
    """The channel name a /@handle page answers in its <title>, or None."""
    try:
        status, body = _get(url)
    except FetchFailed:
        return None
    if status != 200:
        return None
    found = re.search(r"<title>(.*?)</title>", body or "", re.S | re.I)
    if not found:
        return None
    name = re.sub(r"\s*-\s*YouTube\s*$", "", found[1].strip())
    return name or None


def host_kind(url):
    """'youtube' or 'apple_podcasts' for an https link on an allowed host, else None."""
    try:
        parts = urllib.parse.urlsplit(str(url or "").strip())
    except ValueError:
        return None
    host = (parts.hostname or "").casefold()
    if parts.scheme != "https" or parts.username or parts.password or parts.port not in (None, 443):
        return None
    if host in YOUTUBE_HOSTS:
        return "youtube"
    if host in PODCAST_HOSTS:
        return "apple_podcasts"
    return None


def playlist_id(url):
    """The list= id of a YouTube playlist URL, or None."""
    if host_kind(url) != "youtube":
        return None
    values = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("list")
    value = values[0] if values else None
    return value if value and re.fullmatch(r"[A-Za-z0-9_-]{2,64}", value) else None


def check_link(url, names):
    """(url, kind) when a link he gave passes its check against the slot, or
    (None, reason) with why not. names are the slot's name and title; the
    service's answer must match one of them by the matching rule.

    - YouTube channel (/@handle): the page answers 200 and its title matches.
    - YouTube video or playlist: oEmbed answers 200 and its title matches.
    - Apple Podcasts: iTunes Search for the slot finds the same show id."""
    kind = host_kind(url)
    if kind is None:
        return None, "I can only keep https links on youtube.com, youtu.be or podcasts.apple.com."
    url = str(url).strip()
    names = [n for n in names if n]
    if kind == "youtube":
        path = urllib.parse.urlsplit(url).path
        if path.startswith("/@"):
            answered = channel_title(url)
        else:
            answered = oembed_title(url)
        if answered is None:
            return None, "I couldn't check that link."
        if not any(matches(name, answered) for name in names):
            return None, "That link is for something else."
        return url, kind
    wanted = _podcast_id(url)
    for name in names:
        found = podcast_link(name)
        if found and wanted and _podcast_id(found) == wanted:
            return _without_uo(url), kind
    return None, "I couldn't match that link to the show."


# ── Follow the latest episode ──

_ATOM = "{http://www.w3.org/2005/Atom}"
_YT = "{http://www.youtube.com/xml/schemas/2015}"

# playlist id -> (fetched at, entries or None for a failed fetch)
_FEEDS = {}


def clock():
    """Monotonic seconds; a test replaces it to move past the hour."""
    return time.monotonic()


def _parse_feed(body):
    """[(video id, title, published)] newest first. Raises ValueError on
    malformed XML, which is handled like a failed fetch."""
    if "<!DOCTYPE" in body or "<!ENTITY" in body:
        # No document type or entities from a feed, ever.
        raise ValueError("feed declares a doctype")
    try:
        root = ElementTree.fromstring(body)
    except ElementTree.ParseError as exc:
        raise ValueError("malformed feed") from exc
    entries = []
    for entry in root.findall(f"{_ATOM}entry"):
        video = (entry.findtext(f"{_YT}videoId") or "").strip()
        title = (entry.findtext(f"{_ATOM}title") or "").strip()
        published = (entry.findtext(f"{_ATOM}published") or "").strip()
        if re.fullmatch(r"[A-Za-z0-9_-]{6,20}", video) and title:
            entries.append((video, title, published))
    entries.sort(key=lambda e: e[2], reverse=True)
    return entries


def feed_entries(playlist):
    """The playlist's entries newest first, or None when the feed could not be
    read. Read at most once an hour per playlist, failures included."""
    cached = _FEEDS.get(playlist)
    if cached is not None and clock() - cached[0] < FEED_CACHE_S:
        return cached[1]
    url = "https://www.youtube.com/feeds/videos.xml?" + urllib.parse.urlencode({"playlist_id": playlist})
    try:
        status, body = _get(url)
        entries = _parse_feed(body) if status == 200 else None
    except (FetchFailed, ValueError):
        entries = None
    _FEEDS[playlist] = (clock(), entries)
    return entries


def watch_url(video_id):
    return f"https://www.youtube.com/watch?v={video_id}"
