"""Pause, resume and the two reads next to them, as tools (migration 054).

pause_item and resume_item are the one tool each of the intent actions
pause_set and pause_resume (see pause_intent). They write only what the intent
step validated: the plan in AUTHORIZED_PLAN carries the operation and every
id and day, and the model's own arguments only have to name the same
operation. A call with no validated plan changes nothing. Each write logs its
own undoable change, and every refusal is spoken word for word.

pauses_read ("what's paused") and week_read ("what's my week") are read only
and their text is said as it stands.
"""

import sqlite3
from contextlib import closing
from datetime import date, timedelta

import database
import hevy_resume  # noqa: F401  registers Skill A's resume card (piece C)
import pauses
import schedules
from lists_tasks import SpokenNotice
from tools import AUTHORIZED_PLAN, Permission, tool

_OP = {"type": "string", "description": "The operation the request asks for"}
_WORDS = {"type": "string", "description": "What he named, in his words"}
PAUSE_OPS = ("start", "change", "next_end")
RESUME_OPS = ("resume",)


def _plan(op_kinds):
    plan = AUTHORIZED_PLAN.get() or {}
    if plan.get("op") not in op_kinds:
        raise SpokenNotice("Nothing was changed. Please say that again.")
    return plan


@tool(
    name="pause_item",
    description=("Pause one of his tasks, tracks or his workouts for a number of days or weeks or until a "
                 "date, change how long a pause lasts, or set the next end after 'not yet'. Call this for "
                 "'pause Skill A for two weeks', 'pause workouts until Friday'."),
    input_schema={"type": "object", "properties": {"op": {**_OP, "enum": list(PAUSE_OPS)}, "target": _WORDS},
                  "required": ["op"]},
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def pause_item_tool(op, target=""):
    plan = _plan(PAUSE_OPS)
    op, today = plan["op"], plan["day"]
    try:
        if op == "next_end":
            ended = pauses.set_next_end(plan["pause_id"], plan["resume_day"])
            return f"Okay. {ended['title']} stays paused. It's back on {pauses.full_day(ended['resume_day'])}."
        if op == "change":
            changed = pauses.change_end(plan["kind"], plan["target_id"], plan["group"],
                                        resume_day=plan["resume_day"])
            return f"Changed the pause on {changed['title']}. It's back on {pauses.full_day(changed['resume_day'])}."
        started = pauses.start(plan["kind"], plan["target_id"], plan["group"], resume_day=plan["resume_day"])
    except pauses.PauseRefused as exc:
        raise SpokenNotice(exc.said) from None
    title = started["title"]
    if plan.get("mode") == "for":
        return f"Paused {title}. It's back on {pauses.full_day(started['resume_day'])}."
    last = (date.fromisoformat(started["resume_day"]) - timedelta(days=1)).isoformat()
    return (f"Paused {title} through {pauses.name_day(last, today)}. "
            f"It's back {pauses.name_day(started['resume_day'], today)}.")


@tool(
    name="resume_item",
    description=("Resume something that is paused, today. Call this for 'resume Skill A' or 'resume "
                 "workouts'."),
    input_schema={"type": "object", "properties": {"op": {**_OP, "enum": list(RESUME_OPS)}, "target": _WORDS},
                  "required": ["op"]},
    permission=Permission.WRITE,
    returns_to_model=False,
    min_tier="hokage",
)
def resume_item_tool(op, target=""):
    plan = _plan(RESUME_OPS)
    # An item whose pause has a resume action (piece C) goes to that action's
    # approval; it is never resumed directly.
    try:
        routed = pauses.resume_route(plan["pause_id"])
    except pauses.PauseRefused as exc:
        raise SpokenNotice(exc.said) from None
    if routed is not None:
        return "I've put the change in Nova for you to approve."
    try:
        ended = pauses.resume(plan["pause_id"], by="him")
    except pauses.PauseRefused as exc:
        raise SpokenNotice(exc.said) from None
    if ended["kind"] == "group":
        return f"Resumed {ended['title']}. They're back on your list today."
    return f"Resumed {ended['title']}. It's back on your list today."


@tool(
    name="pauses_read",
    description="Read what is paused and the day each item comes back. Call this for 'what's paused'.",
    input_schema={"type": "object", "properties": {}},
    permission=Permission.READ,
    returns_to_model=True,
    min_tier="hokage",
)
def pauses_read_tool():
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return pauses.said_list(conn, database.task_day(database.task_clock()))


@tool(
    name="week_read",
    description="Read the weekly layout and the times a week items. Call this for 'what's my week'.",
    input_schema={"type": "object", "properties": {}},
    permission=Permission.READ,
    returns_to_model=True,
    min_tier="hokage",
)
def week_read_tool():
    with closing(sqlite3.connect(database.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return schedules.week_text(conn, database.task_day(database.task_clock()))
