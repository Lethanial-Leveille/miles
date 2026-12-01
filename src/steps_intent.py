"""The intent step for the daily steps goal (Amendment 1 of
docs/work/pause-schedules-coach-contract.md).

task_intent.validate hands steps_goal_set here after its common checks, as it
does the pause and placement actions. Code reads the number from his words and
finds the steps track in the database; the model only names the kind of
request. The verdict binds one tool (steps_tools) to the plan.

  "set my step goal to 9,000"      writes the target (1,000 to 50,000), undoable

"how many steps today" is a read that code answers word for word (read_for).
"pause steps" is an ordinary pause (pause_intent).
"""

import re

import metrics
import track_intent

ACTION_TOOL = {"steps_goal_set": "steps_goal"}
ACTIONS = tuple(ACTION_TOOL)

DESCRIPTIONS = "steps_goal_set (set his daily step goal to a number of steps)"

_GOAL = re.compile(
    r"^(?:please\s+)?(?:set|change|make|update|put|raise|lower|bump)\s+(?:my\s+|the\s+)?(?:daily\s+)?step\s*"
    r"(?:goal|target)\s*(?:to|at|up to|down to)?\s*(?P<rest>.*)$", re.I)
_NUMBER = re.compile(r"^(?P<n>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?P<unit>k|thousand)?(?:\s+steps?)?$", re.I)

_STEPS_READ = re.compile(
    r"^(?:how many steps(?: (?:do i have|have i (?:taken|done|walked|got|made)|did i (?:take|do|walk|get|make)|"
    r"am i at|i have))?(?: so far)?(?: today)?|what(?:'s| is) my step count(?: today| so far)?|"
    r"how are my steps(?: today)?|what(?:'s| is) my steps? (?:today|so far))$", re.I)


def _ti():
    import task_intent
    return task_intent


def _refuse(text):
    return _ti().Verdict("refuse", f"Nothing was changed. {text}")


def precedence(utterance):
    return "steps_goal_set" if _GOAL.match(track_intent._text(utterance)) else None


def number(text):
    """The step count in "9,000", "9000" or "9k", or None."""
    found = _NUMBER.match(" ".join((text or "").split()).strip(" .,"))
    if not found:
        return None
    value = float(found["n"].replace(",", ""))
    if found["unit"]:
        value *= 1000
    return int(value) if value == int(value) else None


def _act(plan):
    ti = _ti()
    call = {"op": plan["op"]}
    return ti.Verdict("act", gate=ti.IntentGate(ACTION_TOOL["steps_goal_set"], "steps_goal_set",
                                                lambda args: args.get("op") == plan["op"],
                                                plan=plan, call=call, clean_call=call))


def validate(intent, utterance, today):
    found = _GOAL.match(track_intent._text(utterance))
    if not found:
        return _refuse("Say it like 'set my step goal to 9,000'.")
    target = number(found["rest"])
    if target is None:
        return _refuse("Say it like 'set my step goal to 9,000'.")
    if not metrics.MIN_TARGET <= target <= metrics.MAX_TARGET:
        return _refuse(f"The step goal has to be between {metrics.words(metrics.MIN_TARGET)} and "
                       f"{metrics.words(metrics.MAX_TARGET)}.")
    with track_intent._conn() as conn:
        found_tracks = metrics.metric_tracks(conn)
    if not found_tracks:
        return _refuse("You don't have a steps track.")
    return _act({"op": "set", "track_id": found_tracks[0]["id"], "target": target, "day": today.isoformat()})


def read_for(text):
    """("steps_read", {}) for "how many steps today" and its likes, else None."""
    return ("steps_read", {}) if _STEPS_READ.match(text) else None
