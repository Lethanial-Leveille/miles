"""Where he is for the length of one app turn, and nowhere else.

The app may send a location fix with a chat message. It is held in a context
variable for that turn only: never written to the database, the conversation
history, the request receipts or the logs, and never put in the prompt. Tools
read it through the two functions below, and the split is the privacy rule:

  coarse()   rounded to about a kilometre. For anything that only needs a
             neighbourhood, like the weather.
  precise()  as sent. Only the distance tool reads it.

A context variable is copied into tool worker threads (asyncio.to_thread), so a
tool sees the fix of the turn it runs in, and a turn without one sees nothing.
"""

import contextlib
import contextvars
import math

# Two decimal places of latitude is about 1.1 km. Rounding happens here, in
# code, whatever the app sent, so the weather path can never hold more than that.
COARSE_DECIMALS = 2

_fix = contextvars.ContextVar("turn_location", default=None)


@contextlib.contextmanager
def for_turn(latitude, longitude):
    """Hold a fix for the length of a turn. None means the turn has no location."""
    if latitude is None or longitude is None:
        yield
        return
    token = _fix.set((float(latitude), float(longitude)))
    try:
        yield
    finally:
        _fix.reset(token)


def coarse():
    """(latitude, longitude) rounded to about a kilometre, or None."""
    fix = _fix.get()
    if fix is None:
        return None
    return (round(fix[0], COARSE_DECIMALS), round(fix[1], COARSE_DECIMALS))


def precise():
    """(latitude, longitude) exactly as sent, or None. Distance questions only."""
    return _fix.get()


def miles_between(a, b):
    """Straight line distance in miles between two (latitude, longitude) pairs."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 3958.8 * 2 * math.asin(math.sqrt(h))
