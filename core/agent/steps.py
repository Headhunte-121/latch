"""
Step by step: a long job is split into small steps, and each is done with a fresh, small
context. The model sees the overall request, short notes of what earlier steps found, and
only its current step's messages. This suits a small model or a small context window.

The planner writes the steps, and the user may change them before they run.
"""
import re
from typing import Any, Dict, List, Optional

from core.storage.models import SessionModel

from .history import without_thinking
from .tasks import ACTIVE, DONE, PENDING, save_tasks

MAX_PLAN_STEPS = 200
MAX_STEP_CHARS = 2000
MAX_CHECKS = 3            # times a step is sent back before its report is taken as it is
CALLS_BEFORE_SPLIT = 12   # model replies a step may take before it is split into smaller ones
MAX_NOTE_CHARS = 300
NOTES_SHOWN = 12

PLANNER = ("You plan work for an assistant that can read and change files in a project, run "
           "commands and use a web browser. Write the steps that do the whole request, one per "
           "line, numbered, from first to last. Put an action and its check in one step. Use at "
           "most 8 steps. The assistant sees one step at a time, so each step must name what it "
           "needs: the file, the web address, the values. Do not add steps the request does not "
           "ask for. Reply with the numbered list only.")
PLAN_TRIES = 3
SPLITTER = ("A step of a task turned out too big. Split it into 2 to 4 smaller steps, one per "
            "line, numbered, covering only what is left of it. Reply with the list only.")

_ITEM = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+(.+)$")


_NUMBERED = re.compile(r"^\s*\d{1,3}[.)]\s+(.+)$")
CHECKER = ("You check whether one step of a task was really done, from the screenshot and the "
           "assistant's report. Reply with one line: DONE, or NOT DONE: what is still to do. "
           "If the report shows the step cannot be done, reply DONE.")


def written_steps(request: str):
    """(steps, the rest) when the user numbered the steps themselves, else (None, request)."""
    steps, rest = [], []
    for line in request.splitlines():
        match = _NUMBERED.match(line)
        if match:
            steps.append(" ".join(match.group(1).split())[:MAX_STEP_CHARS])
        elif line.strip():
            rest.append(line.strip())
    if len(steps) < 2:
        return None, request
    return steps[:MAX_PLAN_STEPS], " ".join(rest) or "Follow the user's numbered steps."


def check_step(model, title: str, report: str, screen: str) -> Optional[str]:
    """What is still to do, or None. Raises ModelError."""
    reply = ""
    for event in model.stream_chat(
            [{"role": "system", "content": CHECKER},
             {"role": "user", "content": f"Step: {title}\nReport: {report[:600]}",
              "images": [{"media_type": "image/jpeg", "data": screen}]}], []):
        if event["type"] == "done":
            reply = without_thinking(event["content"]).strip()
    if reply.upper().lstrip("*# ").startswith("NOT DONE"):
        return reply.split(":", 1)[-1].strip()[:300] or "the step is not finished"
    return None


def read_list(text: str) -> List[str]:
    """The numbered or bulleted lines of a plan."""
    found = []
    for line in without_thinking(text).splitlines():
        match = _ITEM.match(line)
        if match:
            title = " ".join(match.group(1).replace("**", "").split())
            if title:
                found.append(title[:MAX_STEP_CHARS])
    return found[:MAX_PLAN_STEPS]


def clean_steps(value: Any) -> List[str]:
    """Steps as the user sent them back. Raises ValueError."""
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("run_plan must be a list of steps.")
    steps = [" ".join(item.split())[:MAX_STEP_CHARS] for item in value]
    steps = [item for item in steps if item]
    if not steps or len(steps) > MAX_PLAN_STEPS:
        raise ValueError(f"Give 1 to {MAX_PLAN_STEPS} steps.")
    return steps


def ask_planner(model, system: str, request: str, tries: int = 1) -> List[str]:
    """
    Ask for a list, without tools. A small model sometimes stops after the first line, so a
    list that short is asked for again, and the longest is kept. Raises ModelError.
    """
    best: List[str] = []
    for _ in range(tries):
        reply = ""
        for event in model.stream_chat([{"role": "system", "content": system},
                                        {"role": "user", "content": request}], []):
            if event["type"] == "done":
                reply = event["content"]
        found = read_list(reply)
        best = max(best, found, key=len)
        if len(best) > 1:
            break
    return best


def load(db, session_id: str) -> Optional[Dict[str, Any]]:
    return (db.query(SessionModel.step_run)
            .filter(SessionModel.session_id == session_id).scalar())


def save(db, session_id: str, run: Optional[Dict[str, Any]]) -> None:
    """Keep the run, and show its steps as the chat's task list. None ends it."""
    ended = run is None and load(db, session_id) is not None
    db.query(SessionModel).filter(SessionModel.session_id == session_id).update(
        {"step_run": run})
    db.commit()
    if run:
        save_tasks(db, session_id, task_list(run))
    elif ended:
        save_tasks(db, session_id, [])


def copy_running(db, session_id: str) -> Optional[Dict[str, Any]]:
    """A copy of the run in progress, or None. A copy, so saving it is seen as a change."""
    run = load(db, session_id)
    if not run or run["phase"] != "running":
        return None
    return {**run, "steps": [dict(step) for step in run["steps"]]}


def new_run(goal: str, titles: List[str]) -> Dict[str, Any]:
    return {"phase": "planned", "goal": goal[:6000], "current": 0, "after": 0, "calls": 0,
            "steps": [{"title": title, "note": "", "split": False} for title in titles]}


def task_list(run: Dict[str, Any]) -> List[Dict[str, str]]:
    current = run["current"] if run["phase"] != "planned" else -1
    return [{"title": step["title"],
             "status": DONE if number < current else ACTIVE if number == current else PENDING}
            for number, step in enumerate(run["steps"])]


def step_message(run: Dict[str, Any], browser_at: str = "") -> Dict[str, Any]:
    """What a step starts from, in place of the conversation so far."""
    current = run["current"]
    parts = [f"Overall request: {run['goal']}"]
    notes = [f"{number}. {step['title']}: {step['note'][:200]}"
             for number, step in enumerate(run["steps"][:current], 1)]
    if notes:
        parts.append("Notes from the steps already done:\n" + "\n".join(notes[-NOTES_SHOWN:]))
    if browser_at:
        parts.append(f"The browser is at {browser_at}")
    if run.get("qa"):
        parts.append(f"Test case now ({current + 1} of {len(run['steps'])}): "
                     f"{run['steps'][current]['title']}\nDo only this case, using the browser. "
                     "Then reply starting with PASS, FAIL or BLOCKED, followed by what you did "
                     "and saw, with the exact figures or messages. Do not ask questions.")
        return {"role": "user", "content": "\n\n".join(parts)}
    parts.append(f"Your step now ({current + 1} of {len(run['steps'])}): "
                 f"{run['steps'][current]['title']}\nDo only this step, using the tools. When it "
                 "is done, reply in one or two sentences with the result, including any bug or "
                 "problem you saw. If it cannot be done, say why. Do not ask questions.")
    return {"role": "user", "content": "\n\n".join(parts)}


def finish_step(run: Dict[str, Any], note: str, after: int) -> bool:
    """Keep the step's result and move on. True when that was the last one."""
    step = run["steps"][run["current"]]
    step["note"] = " ".join(without_thinking(note).split())[:MAX_NOTE_CHARS] or "No result given."
    run.update(current=run["current"] + 1, after=after, calls=0, checks=0)
    if run["current"] >= len(run["steps"]):
        run["phase"] = "done"
        return True
    return False


def split_step(run: Dict[str, Any], titles: List[str], after: int) -> bool:
    """Replace the current step with smaller ones. False if there is no room or nothing new."""
    room = MAX_PLAN_STEPS - len(run["steps"]) + 1
    titles = titles[:min(4, room)]
    if len(titles) < 2:
        run["steps"][run["current"]]["split"] = True
        return False
    at = run["current"]
    run["steps"][at:at + 1] = [{"title": t, "note": "", "split": True} for t in titles]
    run.update(after=after, calls=0)
    return True


def report(run: Dict[str, Any]) -> str:
    lines = [f"{number}. **{step['title']}**: {step['note']}"
             for number, step in enumerate(run["steps"], 1)]
    return "Every step has been run.\n\n" + "\n".join(lines)
