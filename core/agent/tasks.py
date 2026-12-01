"""
The task list: the short to-do list the agent keeps for longer work, so the user can see
where it is. One list per chat. A finished list is dropped when the next request starts.
"""
from typing import Any, Dict, List

from core.storage.models import SessionModel

PENDING = "pending"
ACTIVE = "in_progress"
DONE = "done"
STATUSES = (PENDING, ACTIVE, DONE)
MAX_TASKS = 20
MAX_TITLE = 200
# Other words small models use for the same three states.
_SAME = {"completed": DONE, "complete": DONE, "in-progress": ACTIVE, "in progress": ACTIVE,
         "todo": PENDING, "not_started": PENDING}


def read_tasks(value: List[Any]) -> List[Dict[str, str]]:
    """A task list as the model sent it, tidied. Raises ValueError saying what is wrong."""
    if len(value) > MAX_TASKS:
        raise ValueError(f"keep the list to {MAX_TASKS} tasks or fewer")
    tasks = []
    for number, item in enumerate(value, 1):
        if isinstance(item, str):
            item = {"title": item}
        if not isinstance(item, dict) or not isinstance(item.get("title"), str):
            raise ValueError(f"task {number} needs a title and a status")
        title = " ".join(item["title"].split())
        if not title:
            raise ValueError(f"task {number} has an empty title")
        status = str(item.get("status") or PENDING).strip().lower()
        status = _SAME.get(status, status)
        if status not in STATUSES:
            raise ValueError(f"the status of task {number} must be one of: {', '.join(STATUSES)}")
        tasks.append({"title": title[:MAX_TITLE], "status": status})
    return tasks


def unfinished(tasks: List[Dict[str, str]]) -> bool:
    return any(task["status"] != DONE for task in tasks)


def as_text(tasks: List[Dict[str, str]]) -> str:
    marks = {PENDING: "[ ]", ACTIVE: "[>]", DONE: "[x]"}
    return "\n".join(f"{marks[task['status']]} {task['title']}" for task in tasks)


def session_tasks(db, session_id: str) -> List[Dict[str, str]]:
    stored = (db.query(SessionModel.task_list)
              .filter(SessionModel.session_id == session_id).scalar())
    return stored or []


def save_tasks(db, session_id: str, tasks: List[Dict[str, str]]) -> None:
    db.query(SessionModel).filter(SessionModel.session_id == session_id).update(
        {"task_list": tasks or None})
    db.commit()


def drop_finished_tasks(db, session_id: str) -> None:
    tasks = session_tasks(db, session_id)
    if tasks and not unfinished(tasks):
        save_tasks(db, session_id, [])
