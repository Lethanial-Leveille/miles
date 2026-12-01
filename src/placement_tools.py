"""Calendar placement as tools (migration 055, piece B).

schedule_item and unschedule_item are the one tool each of the intent
actions place_set and place_clear (see placement_intent). They write only
what the intent step validated: the plan in AUTHORIZED_PLAN carries the item,
the duration and the window, and the model's own arguments only have to name
the same operation. Each write logs its own undoable change.

The reply says what was stored. The blocks themselves are put on the MILES
calendar by the run that follows in the background (placement.reconcile), so
no reply waits on Google; the Tasks tab shows has_block, or the note
"Couldn't find a time today."
"""

from lists_tasks import SpokenNotice
from parsing import words_for_number
import placement
from tools import AUTHORIZED_PLAN, Permission, tool

_OP = {"type": "string", "description": "The operation the request asks for"}
_WORDS = {"type": "string", "description": "What he named, in his words"}


def _plan(op):
    plan = AUTHORIZED_PLAN.get() or {}
    if plan.get("op") != op:
        raise SpokenNotice("Nothing was changed. Please say that again.")
    return plan


def length_words(minutes):
    """"forty five minutes", "an hour", "an hour and a half", "two hours and
    fifteen minutes": spelled, as Nova says numbers."""
    hours, rest = divmod(minutes, 60)
    if hours == 0:
        return f"{words_for_number(rest)} minute{'s' if rest != 1 else ''}"
    lead = "an hour" if hours == 1 else f"{words_for_number(hours)} hours"
    if rest == 0:
        return lead
    if rest == 30:
        return f"{lead} and a half" if hours == 1 else f"{words_for_number(hours)} and a half hours"
    return f"{lead} and {words_for_number(rest)} minute{'s' if rest != 1 else ''}"


def clock_words(hhmm):
    """"seven AM", "nine thirty PM", "noon"."""
    hours, minutes = (int(part) for part in hhmm.split(":"))
    if (hours, minutes) == (12, 0):
        return "noon"
    if (hours, minutes) == (0, 0):
        return "midnight"
    meridiem = "AM" if hours < 12 else "PM"
    twelve = hours % 12 or 12
    if minutes == 0:
        return f"{words_for_number(twelve)} {meridiem}"
    spelled = f"oh {words_for_number(minutes)}" if minutes < 10 else words_for_number(minutes)
    return f"{words_for_number(twelve)} {spelled} {meridiem}"


@tool(
    name="schedule_item",
    description=("Put one of his tasks or tracks on his MILES calendar each day it is due, at the earliest "
                 "free time in its window. Call this for 'schedule Run B', 'schedule Run B for 45 minutes "
                 "between 6 and 8 PM'."),
    input_schema={"type": "object", "properties": {"op": {**_OP, "enum": ["set"]}, "target": _WORDS},
                  "required": ["op"]},
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def schedule_item_tool(op, target=""):
    plan = _plan("set")
    try:
        made = placement.set_item(plan["kind"], plan["target_id"], plan["duration"], plan.get("window"))
    except placement.PlacementRefused as exc:
        raise SpokenNotice(exc.said) from None
    start, end = plan["shown_window"]
    return (f"Okay. I'll keep {length_words(plan['duration'])} for {made['title']} on your calendar, "
            f"between {clock_words(start)} and {clock_words(end)}, on the days it's due.")


@tool(
    name="unschedule_item",
    description="Stop putting one of his tasks or tracks on his calendar. Call this for 'unschedule Run B'.",
    input_schema={"type": "object", "properties": {"op": {**_OP, "enum": ["clear"]}, "target": _WORDS},
                  "required": ["op"]},
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def unschedule_item_tool(op, target=""):
    plan = _plan("clear")
    try:
        made = placement.clear_item(plan["kind"], plan["target_id"])
    except placement.PlacementRefused as exc:
        raise SpokenNotice(exc.said) from None
    return f"Okay. {made['title']} is off your calendar from now on."
