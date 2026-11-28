import re
import time
import threading
import requests
import sqlite3
from datetime import datetime, timedelta, timezone
from config import DEFAULT_LOCATION, PUSH_KINDS, db_path
from tools import Permission, tool
from parsing import words_for_number
from database import due_reminders, complete_reminder
import alerts
import push
import apple_keys
import turn_location


def _plural(amount, unit):
    """Singularize a unit for an amount of one.

    The tool hands units in already pluralized, because that is what the enum
    offers, so "1 minutes timer is up" was announced on every single one minute
    timer."""
    return unit[:-1] if amount == 1 and unit.endswith("s") else unit


def _spoken_amount(amount):
    """Spelled out when it can be, because Nova says this aloud."""
    try:
        return words_for_number(amount)
    except ValueError:
        return str(amount)


def _attributive(unit):
    """Singular, for a unit used as a modifier rather than as a quantity.

    "Timer set for five minutes" is a quantity and stays plural. "Your five
    minutes timer is up" is a modifier on `timer` and is simply wrong; English
    wants "your five minute timer". Two different grammatical roles, so two
    different helpers, rather than one that is right half the time."""
    return unit[:-1] if unit.endswith("s") else unit


# ── Weather ──

# Apple's WeatherKit and Maps Server API since Nov 21 2026, signed with the
# same key as push (see apple_keys), replacing OpenWeatherMap and its own key.
_WEATHER_URL = "https://weatherkit.apple.com/api/v1/weather/en/{lat}/{lon}"
_GEOCODE_URL = "https://maps-api.apple.com/v1/geocode"
_TIMEZONE = "America/New_York"

# Coordinates for a place name do not change, and geocoding was previously run
# on every single request. Caching for the life of the process removes one HTTP
# call per lookup.
_GEOCODE_CACHE = {}

# Results are ranked near here, so "Gainesville" is the one in Florida rather
# than Georgia, and other bare city names prefer the nearer match.
_NEAR = "29.6516,-82.3248"

# An hour counts as wet when Apple gives it an even chance or better. Lower
# than that is the 30% chance most days carry in summer, and announcing it
# every time teaches him to ignore the warning.
_PRECIP_CHANCE = 0.5

# Hourly steps, so twelve is the same twelve hours the old three hour forecast
# covered, now to the hour. It still cannot say "it stops in twenty minutes".
_FORECAST_HOURS = 12

# conditionCode values that mean something is falling right now. WeatherKit's
# precipitationIntensity says the same when it is above zero; either is enough.
_WET_CODES = {
    "Drizzle", "Rain", "HeavyRain", "Showers", "ScatteredShowers", "IsolatedThunderstorms",
    "ScatteredThunderstorms", "StrongStorms", "Thunderstorms", "Snow", "HeavySnow",
    "Flurries", "SnowShowers", "Sleet", "FreezingRain", "FreezingDrizzle", "Hail",
    "MixedRainAndSleet", "MixedRainAndSnow", "MixedRainfall", "MixedSnowAndSleet",
    "WintryMix", "Blizzard", "BlowingSnow", "TropicalStorm", "Hurricane",
}


def _geocode(location, near=None):
    """Resolve a place name to (lat, lon, name). Cached per process when it is
    resolved near the default city; a search near some other point is not
    cached, because the same name resolves differently from there."""
    if near is None and location in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[location]

    r = requests.get(
        _GEOCODE_URL,
        params={"q": location, "searchLocation": _NEAR if near is None else f"{near[0]},{near[1]}"},
        headers={"Authorization": f"Bearer {apple_keys.maps_access_token()}"},
        timeout=10,
    )
    rows = r.json().get("results", [])
    if not rows:
        return None

    top = rows[0]
    lines = top.get("formattedAddressLines") or [location]
    found = (top["coordinate"]["latitude"], top["coordinate"]["longitude"], lines[0])
    if near is None:
        _GEOCODE_CACHE[location] = found
    return found


def _condition(code):
    """"MostlyCloudy" read as "mostly cloudy"."""
    return re.sub(r"(?<!^)(?=[A-Z])", " ", code or "").lower()


def _f(celsius):
    return round(celsius * 9 / 5 + 32)


def _wet_hour(hour):
    return (hour.get("precipitationType", "clear") != "clear"
            and hour.get("precipitationChance", 0) >= _PRECIP_CHANCE)


def _precip_outlook(hours, raining_now, now=None):
    """When precipitation starts or stops in the next twelve hours.

    Returns a short phrase, or None when there is nothing to say. None is the
    common case and it matters: a tool that always returns a rain field invites
    Nova to mention rain on a clear day."""
    now = now or datetime.now(timezone.utc)
    ahead = []
    for hour in hours:
        start = datetime.fromisoformat(hour["forecastStart"].replace("Z", "+00:00"))
        if start > now:
            ahead.append((start, hour))
    ahead = ahead[:_FORECAST_HOURS]
    if not ahead:
        return None

    def when(start):
        return start.astimezone().strftime("%-I %p")

    if raining_now:
        for start, hour in ahead:
            if not _wet_hour(hour):
                return f"easing off around {when(start)}"
        return "continuing through the next several hours"

    for start, hour in ahead:
        if _wet_hour(hour):
            return f"{hour['precipitationType']} likely around {when(start)}"
    return None


def fetch_weather(location=None):
    """Current conditions as structured data.

    Public, like set_timer and cancel_reminder, because local_intent calls it
    directly to answer a weather turn without Claude. The tool wrapper below is
    one of two callers, not the only one.

    Deliberately a dict rather than a sentence. The previous version returned a
    finished English paragraph carrying four facts, so Nova read the paragraph
    aloud, every time, whatever was asked. Telling her to be brief fought the
    data she was handed; changing the data is the lever that actually works."""
    # A place he named wins. Otherwise the app's location for this turn, rounded
    # to about a kilometre (never the precise fix), then the default city.
    here = None if location else turn_location.coarse()
    location = location or DEFAULT_LOCATION
    if not apple_keys.configured():
        return {"error": "Weather is not set up: the Apple key is missing on the Pi."}

    if here is not None:
        found = (here[0], here[1], "where he is now")
    else:
        found = _geocode(location)
    if found is None:
        return {"error": f"Could not find location: {location}"}

    lat, lon, name = found
    r = requests.get(
        _WEATHER_URL.format(lat=lat, lon=lon),
        params={"dataSets": "currentWeather,forecastHourly", "timezone": _TIMEZONE},
        headers={"Authorization": f"Bearer {apple_keys.weatherkit_token()}"},
        timeout=10,
    )
    d = r.json()
    now = d["currentWeather"]

    raining_now = (now.get("precipitationIntensity", 0) > 0
                   or now.get("conditionCode") in _WET_CODES)
    try:
        precip = _precip_outlook(d.get("forecastHourly", {}).get("hours", []), raining_now)
    except Exception:
        # A bad forecast must not fail the whole lookup. Current conditions
        # are still worth answering with.
        precip = None
    return {
        "location": name,
        "temp": _f(now["temperature"]),
        "feels_like": _f(now["temperatureApparent"]),
        "condition": _condition(now.get("conditionCode")),
        "humidity": round(now["humidity"] * 100),
        "wind_mph": round(now["windSpeed"] / 1.609344),
        "precip": precip,
    }


@tool(
    name="get_weather",
    description=(
        "Current outdoor conditions, plus whether rain is starting or stopping "
        "in the next twelve hours. Call this whenever Lethanial asks about the "
        "weather, the temperature, whether it is going to rain, whether rain "
        "will stop, or whether he needs a jacket or an umbrella. "
        # Interpolated rather than written out, so the description and
        # DEFAULT_LOCATION can never disagree. Naming the city explicitly is
        # load bearing: Lethanial's memories mention more than one place he
        # lives, so "his home location" was genuinely ambiguous and the model
        # correctly refused to guess, asking him where every single time
        # instead of calling the tool.
        f"Location is optional. When he does not name one, omit the parameter "
        f"and the place the app says he is now is used when it shared one, "
        f"else {DEFAULT_LOCATION}, where he lives during the school year. Never ask him which place he means, even though his memories "
        f"mention more than one: for an unqualified weather question, omit "
        f"location, and asking spends a whole turn of his to learn "
        f"something already known. "
        "Returns temperature and feels_like in Fahrenheit, a condition "
        "description, humidity as a percentage, wind_mph, and precip. "
        "Report only what was actually asked: temperature and the precip "
        "outlook are what he usually wants. Humidity and wind are there for "
        "when he asks for them specifically and should not be volunteered. "
        "A precip of null means nothing is coming, so say nothing about rain "
        "at all rather than saying it will not rain."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "City name only, no state or country, since "
                               "the geocoder works best that way. Omit this "
                               "entirely unless he named a different city; "
                               "omitting it uses the app's current location "
                               f"when there is one, otherwise {DEFAULT_LOCATION}.",
            },
        },
        "required": [],
    },
    permission=Permission.READ,
    returns_to_model=True,
)
def get_weather_tool(location=None):
    return fetch_weather(location)


@tool(
    name="distance_from_here",
    description=(
        "How far a named place is from where he is right now, in a straight "
        "line, in miles. Call this only when he asks how far away something is "
        "or how far he is from it. It needs the app's location for this turn; "
        "when there is none it says so, and the answer is that you do not know "
        "where he is. It is a straight line, not a drive, so never give a drive "
        "time from it. Never say his coordinates."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "place": {"type": "string", "description": "The place's name, as he said it."},
        },
        "required": ["place"],
    },
    permission=Permission.READ,
    returns_to_model=True,
)
def distance_from_here(place):
    """The one tool that reads his precise fix. The result carries the place name
    and miles only, because tool results are logged and a coordinate must not be."""
    here = turn_location.precise()
    if here is None:
        return {"error": "I do not know where he is right now."}
    if not apple_keys.configured():
        return {"error": "Distances are not set up: the Apple key is missing on the Pi."}
    # Search near where he is (the coarse fix), so a generic place resolves to
    # the nearest one and not the one near the default city.
    found = _geocode(place, near=turn_location.coarse())
    if found is None:
        return {"error": f"Could not find place: {place}"}
    miles = turn_location.miles_between(here, (found[0], found[1]))
    return {"place": found[2], "miles": round(miles, 1)}


# ── Timer ──

def set_timer(duration_str):
    parts = duration_str.lower().strip().split()
    if len(parts) < 2:
        return "Could not parse timer duration."

    try:
        amount = int(parts[0])
    except ValueError:
        word_to_num = {
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
            "forty five": 45, "fifty": 50, "sixty": 60,
        }
        amount = word_to_num.get(parts[0], 0)
        if amount == 0:
            return "Could not parse timer duration."

    unit = parts[1]
    if "hour" in unit:
        seconds = amount * 3600
    elif "min" in unit:
        seconds = amount * 60
    elif "sec" in unit:
        seconds = amount
    else:
        return f"Unknown time unit: {unit}"

    spoken_unit = _plural(amount, unit)

    # A row, fired by the poller, since Sep 16 2026. It was a thread sleeping in
    # whichever process set it, so a timer set from the app slept in
    # miles-server, whose alert queue nothing drains, and never went off; and a
    # restart dropped every running timer. The same bug reminders had until
    # Sep 6, with the same fix: the row is the only state.
    due = datetime.now() + timedelta(seconds=seconds)
    conn = sqlite3.connect(db_path())
    conn.execute(
        "INSERT INTO reminders (content, due_at, created_at, kind) VALUES (?, ?, ?, 'timer')",
        (f"{amount} {_attributive(unit)} timer", due.isoformat(), datetime.now().isoformat()))
    conn.commit()
    conn.close()
    return f"Timer set for {amount} {spoken_unit} ({seconds} seconds)."


def _timer_alert(content, late):
    """(text, summary) for a timer row, whose content reads like "10 minute timer".

    The amount is spelled out for speech, which is why it is parsed back rather
    than stored as a sentence."""
    amount, rest = content.split(" ", 1)
    spoken = f"{_spoken_amount(int(amount))} {rest}"
    if late:
        return (f"[calmly] Lethanial, your {spoken} went off while you were away.",
                f"the {content} went off while he was away")
    return (f"[calmly] Lethanial, your {spoken} is up.",
            f"the {content} just finished")


# ── Reminders ──

# How often the poller asks the table what is due. Twenty seconds was chosen
# for reminders, which are set to the minute. Timers moved into the same table
# on Sep 16 2026 and are set to the second, so a ten second timer could have
# rung thirty seconds in. Five keeps a timer within five seconds, and each pass
# is still one indexed query against a small local SQLite file.
REMINDER_POLL_S = 5

# Past this much lateness, the announcement says so. A reminder delivered four
# hours after it was due is still worth hearing, but presenting it as though it
# had just come due is a small lie that makes the clock look broken.
REMINDER_LATE_S = 3600


def set_reminder(content, due_time=None):
    """Save a reminder. Firing is the poller's job, not this function's.

    This used to spawn a threading.Thread that slept until the due time and
    fired from there. That made the thread the real state and the row merely a
    record of it: the row survived a restart and the thread did not, so every
    pending reminder was silently dropped on any deploy or crash, and
    Restart=always makes both routine. Nothing scanned the table at boot, so a
    reminder set for tomorrow morning simply never happened.

    It also meant a reminder set through the app fired inside the uvicorn
    process, where its alert queued into that process's alerts._pending and was
    delivered only if another chat message arrived inside the fifteen second
    fold window. Otherwise it was lost without even reaching alert_log.

    Now the row is the only state and poll_reminders is the only thing that
    fires, which fixes both: a restart re reads the table, and it does not
    matter which process wrote the row.

    A due time already in the past is stored and fires on the next pass rather
    than being quietly dropped. It is a bug when it happens, almost always the
    clock guidance in the prompt being ignored, and the whole argument in
    alerts.py is that a silent non delivery is the worst available outcome. So
    it announces, late, and says it is late."""
    if due_time:
        # Validated here so an unparseable string is refused at the point it can
        # still be corrected, rather than being stored and skipped forever by a
        # poller that cannot read it.
        try:
            datetime.fromisoformat(due_time)
        except (TypeError, ValueError):
            return (f"Could not read '{due_time}' as a date and time, so "
                    f"nothing was saved. Use YYYY-MM-DDTHH:MM:SS.")

    conn = sqlite3.connect(db_path())
    c = conn.cursor()
    c.execute(
        "INSERT INTO reminders (content, due_at, created_at) VALUES (?, ?, ?)",
        (content, due_time, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()

    if due_time and datetime.fromisoformat(due_time) <= datetime.now():
        return (f"Reminder saved: {content}. That time has already passed, so "
                f"it will announce now.")

    return f"Reminder saved: {content}" + (f" (due: {due_time})" if due_time else "")


def _push_reminder(reminder_id, kind, content):
    """Also send a reminder or timer to his phone.

    After alerts.fire, so the room is never kept waiting on Apple, and onto its
    own thread for the same reason. The text is the plain content: the room
    version is written for speech, with a [calmly] cue and his name, and neither
    belongs on a lock screen."""
    if kind not in PUSH_KINDS:
        return
    if kind == "timer":
        title, body = "Timer", f"Your {content} is up"
    else:
        title, body = "Reminder", content
    push.notify_async(title, body, kind=kind, data={"reminder_id": reminder_id},
                      collapse_id=f"reminder-{reminder_id}")


def poll_reminders(now=None):
    """One pass over the table. Returns how many fired.

    Marks delivered BEFORE queueing the alert, and that order is deliberate.
    complete_reminder returns whether it actually changed a row, so the UPDATE
    doubles as a claim: two passes racing the same reminder cannot both win it.

    The two orderings fail differently. Firing first and completing second is at
    least once, and its failure mode is a reminder that announces every twenty
    seconds forever if the completion keeps failing, which is unusable. Claiming
    first is at most once, and its failure mode is losing one reminder if the
    process dies in the microseconds between the commit and the in memory
    append. The second failure is rarer and far less bad, so the loss window is
    accepted on purpose."""
    now = now or datetime.now()
    fired = 0

    for reminder_id, content, due_at, kind in due_reminders(now.isoformat()):
        if not complete_reminder(reminder_id):
            continue                    # another pass already claimed it

        try:
            late_seconds = (now - datetime.fromisoformat(due_at)).total_seconds()
        except (TypeError, ValueError):
            late_seconds = 0

        if kind == "timer":
            # Queued, never spoken from here, like every alert: the poller
            # cannot tell an open mic from an idle room. alerts.py explains.
            text, summary = _timer_alert(content, late_seconds > REMINDER_LATE_S)
            print(f"\n*** TIMER DONE: {content} ***", flush=True)
            alerts.fire(kind="timer", text=text, summary=summary)
            _push_reminder(reminder_id, "timer", content)
            fired += 1
            continue

        if late_seconds > REMINDER_LATE_S:
            text = (f"[calmly] Lethanial, a reminder that came due while you "
                    f"were away. {content}.")
            summary = f"a reminder came due while he was away: {content}"
        else:
            text = f"[calmly] Lethanial, a reminder. {content}."
            summary = f"a reminder just came due: {content}"

        print(f"\n*** REMINDER: {content} ***", flush=True)
        alerts.fire(kind="reminder", text=text, summary=summary)
        _push_reminder(reminder_id, "reminder", content)
        fired += 1

    return fired


_poller_started = False


def start_reminder_poller(interval=REMINDER_POLL_S):
    """Start the one thread that fires reminders.

    Called from the voice loop only, never from the server. Both processes can
    create reminders, but exactly one may deliver them: a poller in each would
    race for the same rows, and the claim in poll_reminders would keep them
    correct while the alert still landed in whichever process won, which for the
    server is a queue nothing drains.

    Guarded against a second start rather than left to the caller, because two
    pollers in one process is a bug with no symptom other than reminders
    announcing twice."""
    global _poller_started
    if _poller_started:
        return False

    def loop():
        while True:
            try:
                poll_reminders()
            except Exception as exc:
                # A poller that dies takes every future reminder with it, and
                # silently, which is the failure this whole change exists to
                # remove. Log and keep the thread alive.
                print(f"Reminder poll failed ({type(exc).__name__}): {exc}",
                      flush=True)
            time.sleep(interval)

    threading.Thread(target=loop, daemon=True).start()
    _poller_started = True
    return True


def cancel_reminder(content, kind=None):
    conn = sqlite3.connect(db_path())
    c = conn.cursor()
    if kind is None:
        c.execute(
            "DELETE FROM reminders WHERE content LIKE ? AND completed = 0",
            (f"%{content}%",)
        )
    else:
        c.execute(
            "DELETE FROM reminders WHERE content LIKE ? AND completed = 0 AND kind = ?",
            (f"%{content}%", kind)
        )
    deleted = c.rowcount
    conn.commit()
    conn.close()
    if deleted > 0:
        return f"Removed {deleted} reminder(s) matching '{content}'."
    return f"No active reminders found matching '{content}'."


# ── Tool registrations for the fire and forget actions ──
#
# All four carry returns_to_model=False. Nothing they return is worth a second
# Claude call: the confirmation Nova already said alongside the call is the
# answer, and a follow up round trip would add a second of latency to "set a
# timer for ten minutes" in exchange for rephrasing "Timer set."
#
# Each wraps the existing implementation rather than replacing it, so the
# parsing and threading that were already tested stay tested.

@tool(
    name="set_timer",
    description=(
        "Start a countdown timer that speaks aloud when it finishes. Call this "
        "when Lethanial asks to set a timer or to be told when some amount of "
        "time has passed. The timer announces itself, so the spoken "
        "confirmation is all that is needed from you."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "amount": {"type": "integer", "description": "How many units, e.g. 10"},
            "unit": {"type": "string", "enum": ["seconds", "minutes", "hours"]},
        },
        "required": ["amount", "unit"],
    },
    permission=Permission.WRITE,
    returns_to_model=False,
)
def set_timer_tool(amount, unit):
    # Sep 16 2026: asked to cancel a timer, with no tool that said it could,
    # Nova set a zero second timer instead, which rang at once. A timer of
    # nothing is never what he asked for, so it is refused out loud.
    if not isinstance(amount, int) or amount < 1:
        raise ValueError("a timer needs a length of at least one; to stop a "
                         "timer, use cancel_reminder")
    # Reuses the string parser rather than duplicating the threading, and a
    # structured amount plus unit always satisfies it, so the word number
    # fallback inside it is now dead weight the tag path still needs.
    return set_timer(f"{amount} {unit}")


@tool(
    name="set_reminder",
    description=(
        "Save a reminder, optionally with a time at which it speaks aloud. "
        "Call this when Lethanial asks to be reminded of something. Compute "
        "due from the clock supplied with his message, never from an example "
        "and never from a guess: a reminder dated in the past is saved and "
        "then never fires, which fails silently. Omit due when he gives no "
        "time, which saves the reminder without scheduling it."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "content": {"type": "string",
                        "description": "What to remind him about, in his words"},
            "due": {"type": "string",
                    "description": "ISO 8601, YYYY-MM-DDTHH:MM:SS, computed "
                                   "from the supplied clock. A time in the "
                                   "past never fires."},
        },
        "required": ["content"],
    },
    permission=Permission.WRITE,
    returns_to_model=False,
)
def set_reminder_tool(content, due=None):
    return set_reminder(content, due)


@tool(
    name="cancel_reminder",
    description=(
        "Cancel running timers or saved reminders matching a phrase. Call "
        "this when Lethanial cancels, stops, removes, or says never mind about a "
        "timer or a reminder. A timer's saved text reads like '10 minute timer', "
        "so 'timer' matches every running timer and '10 minute' matches that "
        "one. For a reminder, match on its distinctive words rather than the "
        "whole sentence. Never set a new timer to cancel one."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "content": {"type": "string",
                        "description": "Words to match against saved reminders"},
        },
        "required": ["content"],
    },
    permission=Permission.WRITE,
    returns_to_model=False,
)
def cancel_reminder_tool(content):
    result = cancel_reminder(content)
    # Nothing matched is a failure, not a quiet success. Returned as a string it
    # reached the "Done." fallback; raised, it becomes an is_error result, which
    # always goes back to Nova so she can say what she could not find.
    if result.startswith("No active reminders"):
        raise LookupError(result)
    return result


@tool(
    name="ignore",
    description=(
        "Stay silent and end the turn. Call this when what you heard was not "
        "addressed to you at all: Lethanial talking to someone else in the "
        "room, a fragment of a conversation you are not part of, a television, "
        "or speech that only makes sense as part of an exchange you cannot "
        "see. The follow up window stays open after a turn, so it does pick up "
        "the room.\n\n"
        "Never call this for a clear question or request in a message marked "
        "\"Your wake word was heard just before this\": he most likely asked you "
        "by name. "
        "The mark alone, on a message that asks nothing of you, does not make it "
        "yours.\n\n"
        "Say NOTHING alongside this call. Not an explanation, not an offer to "
        "help, not a single word. Announcing that you are not part of a "
        "conversation is itself joining it, and it is worse than silence "
        "because he then has to wait through it.\n\n"
        "Writing a sentence like 'I'm not part of that conversation' WITHOUT "
        "calling this tool is the specific failure to avoid. If that sentence "
        "is what you were about to say, this tool is what you actually meant, "
        "and the sentence should not be said at all. There is no case where "
        "explaining your non participation out loud is the better answer.\n\n"
        "Do not use this merely because a request is unclear or you lack the "
        "information to answer. Asking him to repeat himself is right when he "
        "was talking to you. This is only for when he was not.\n\n"
        "Unclear means a short turn that may have been meant for you. A long "
        "stretch of conversation, one side of a phone call, or several people "
        "talking is not an unclear request. Answering it with what you caught, "
        "such as 'I only caught fragments', is the same failure as announcing "
        "that you are not part of it."
    ),
    input_schema={"type": "object", "properties": {}, "required": []},
    permission=Permission.CONTROL,
    returns_to_model=False,
)
def ignore_tool():
    # A state change, not work. brain.py reads the call itself; there is
    # nothing to execute and nothing to say.
    return ""


@tool(
    name="dismiss",
    description=(
        "End the conversation. Call this when Lethanial is signing off rather "
        "than asking for anything: thanks, that's all, I'm good, goodbye, "
        "alright I'm done, or anything that reads as closing rather than "
        "continuing. Judge the intent, not the words. Do not call it when a "
        "similar phrase sits inside a larger thought, such as later meaning "
        "afterward, or I'm good answering how he is. When in doubt do not call "
        "it: staying available costs him nothing and cutting him off mid "
        "thought does. Say a short natural goodbye alongside it, varied rather "
        "than a stock line."
    ),
    input_schema={"type": "object", "properties": {}, "required": []},
    permission=Permission.CONTROL,
    returns_to_model=False,
)
def dismiss_tool():
    """Executes nothing. The state transition happens in brain.py, which reads
    the call and exits the follow up loop.

    It is a tool rather than a bracket tag because it is a real state change,
    unlike an emotion cue, and because keeping it as a tag would have meant
    keeping the whole tag parser alive for exactly one case. As a tool it also
    lands in tool_call_log, which finally makes it measurable how often Nova
    ends a session while Lethanial is still talking."""
    return "dismissed"
