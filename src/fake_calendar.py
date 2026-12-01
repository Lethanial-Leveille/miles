"""A fake Google Calendar for the nightly review's tests: calendars, events
with the fields the review reads, and a record of every write and every read
of one event. Nothing here touches Google."""

import copy
import datetime
from types import SimpleNamespace

import httplib2
from googleapiclient.errors import HttpError

PRIMARY = "primary.fake@example.com"
MILES = "fake-calendar-06@example.com"
ACM = "fake-calendar-05@example.com"
NSBE = "fake-calendar-04@example.com"
HOLIDAYS = "fake-holidays@example.com"
IMPORTED = "fake-calendar-09@example.com"


def http_error(status):
    return HttpError(httplib2.Response({"status": status}), b"")


class _Exec:
    def __init__(self, value=None, error=None, apply=None):
        self.value, self.error, self.apply = value, error, apply
        # As googleapiclient's HttpRequest: a caller may add If-Match here.
        self.headers = {}

    def execute(self):
        if self.error:
            raise self.error
        if self.apply is not None:
            return self.apply(self.headers)
        return self.value


def _aware(value):
    return value.astimezone() if value.tzinfo is None else value


def _bounds(event):
    if "date" in event["start"]:
        return (_aware(datetime.datetime.fromisoformat(event["start"]["date"])),
                _aware(datetime.datetime.fromisoformat(event["end"]["date"])))
    return (datetime.datetime.fromisoformat(event["start"]["dateTime"]),
            datetime.datetime.fromisoformat(event["end"]["dateTime"]))


class FakeCalendar:
    CALENDARS = [
        (PRIMARY, "primary.fake@example.com", "owner", True),
        (MILES, "MILES", "owner", False),
        (ACM, "UF ACM Events", "reader", False),
        (NSBE, "General NSBE Member Events", "reader", False),
        (HOLIDAYS, "Holidays in United States", "reader", False),
        (IMPORTED, "Calendar", "reader", False),
    ]

    def __init__(self):
        self.events = {cid: {} for cid, *_ in self.CALENDARS}
        self.writes = []          # (verb, calendar id, event id) of every write
        self.inserts = []         # (calendar id, body) of every insert
        self.gets = []
        self._n = 0
        # Each event's version, as Google's etag: changed by every write here
        # and by touch() (a change made elsewhere, such as Evallo's sync).
        self.versions = {}

    def etag(self, calendar_id, event_id):
        return f'"v{self.versions.get((calendar_id, event_id), 0)}"'

    def touch(self, calendar_id, event_id):
        key = (calendar_id, event_id)
        self.versions[key] = self.versions.get(key, 0) + 1

    # building the calendar
    def add(self, calendar_id, event_id, title, start, end, **extra):
        """A timed event, from naive local datetimes."""
        self.events[calendar_id][event_id] = {
            "id": event_id, "summary": title,
            "start": {"dateTime": _aware(start).isoformat()},
            "end": {"dateTime": _aware(end).isoformat()}, **extra}
        return event_id

    def add_all_day(self, calendar_id, event_id, title, first, last_exclusive, **extra):
        self.events[calendar_id][event_id] = {
            "id": event_id, "summary": title,
            "start": {"date": first.isoformat()}, "end": {"date": last_exclusive.isoformat()},
            **extra}
        return event_id

    def remove(self, calendar_id, event_id):
        """He deletes it in Google, outside this code."""
        del self.events[calendar_id][event_id]

    def written(self, verbs=("patch", "delete")):
        return [w for w in self.writes if w[0] in verbs]

    # the client
    def calendarList(self):
        items = [{"id": cid, "summary": name, "selected": True, "accessRole": role,
                  **({"primary": True} if primary else {})}
                 for cid, name, role, primary in self.CALENDARS]
        return SimpleNamespace(list=lambda pageToken=None: _Exec({"items": items}))

    def calendars(self):
        raise AssertionError("MILES exists; nothing should create a calendar")

    def events_(self):
        fake = self

        def list_(calendarId, timeMin, timeMax, **_):
            lo = datetime.datetime.fromisoformat(timeMin)
            hi = datetime.datetime.fromisoformat(timeMax)
            found = [e for e in fake.events[calendarId].values()
                     if _bounds(e)[0] < hi and lo < _bounds(e)[1]]
            return _Exec({"items": found})

        def get(calendarId, eventId):
            fake.gets.append((calendarId, eventId))
            event = fake.events.get(calendarId, {}).get(eventId)
            if event is None:
                return _Exec(None, http_error(404))
            # A copy, as Google's answer is: a later change does not reach it.
            return _Exec({**copy.deepcopy(event), "etag": fake.etag(calendarId, eventId)})

        def insert(calendarId, body):
            fake._n += 1
            event_id = f"evt{fake._n}"
            fake.writes.append(("insert", calendarId, event_id))
            fake.inserts.append((calendarId, body))
            fake.events[calendarId][event_id] = {"id": event_id, **body}
            return _Exec({"id": event_id})

        def _precondition(calendarId, eventId, headers):
            # Google answers 412 when If-Match names an older version.
            wanted = headers.get("If-Match")
            if wanted is not None and wanted != fake.etag(calendarId, eventId):
                fake.writes.append(("refused_412", calendarId, eventId))
                raise http_error(412)

        def patch(calendarId, eventId, body):
            def apply(headers):
                _precondition(calendarId, eventId, headers)
                fake.writes.append(("patch", calendarId, eventId))
                fake.events[calendarId][eventId].update(body)
                fake.touch(calendarId, eventId)
                return {}
            return _Exec(apply=apply)

        def delete(calendarId, eventId):
            def apply(headers):
                _precondition(calendarId, eventId, headers)
                fake.writes.append(("delete", calendarId, eventId))
                fake.events[calendarId].pop(eventId, None)
                fake.touch(calendarId, eventId)
                return ""
            return _Exec(apply=apply)

        return SimpleNamespace(list=list_, get=get, insert=insert, patch=patch, delete=delete)


class Service:
    """What calendar_tools._service() returns: the fake's client."""

    def __init__(self, fake):
        self._fake = fake

    def calendarList(self):
        return self._fake.calendarList()

    def calendars(self):
        return self._fake.calendars()

    def events(self):
        return self._fake.events_()
