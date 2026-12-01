"""The steps goal and the steps read, as tools (Amendment 1).

steps_goal is the one tool of the intent action steps_goal_set. It writes only
the plan the intent step validated; a call with no validated plan changes
nothing. steps_read ("how many steps today") is read only and its text, with
the sync time Oura gave, is said as it stands.
"""

import metrics
import tracks
from lists_tasks import SpokenNotice
from tools import AUTHORIZED_PLAN, Permission, tool


@tool(
    name="steps_goal",
    description=("Set his daily step goal. Call this for 'set my step goal to 9,000'."),
    input_schema={"type": "object",
                  "properties": {"op": {"type": "string", "enum": ["set"],
                                        "description": "The operation the request asks for"}},
                  "required": ["op"]},
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def steps_goal_tool(op):
    plan = AUTHORIZED_PLAN.get() or {}
    if plan.get("op") != "set":
        raise SpokenNotice("Nothing was changed. Please say that again.")
    try:
        return tracks.set_target(plan["track_id"], plan["target"])
    except tracks.TrackRefused as exc:
        raise SpokenNotice(exc.said) from None


@tool(
    name="steps_read",
    description="Read today's steps from his Oura ring. Call this for 'how many steps today'.",
    input_schema={"type": "object", "properties": {}},
    permission=Permission.READ,
    returns_to_model=True,
    min_tier="hokage",
)
def steps_read_tool():
    return metrics.spoken_reading()
