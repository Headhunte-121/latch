"""
The agent loop: ask the model, run the tools it requests, feed the results back,
until it answers, needs approval, or hits a safety limit.

`Agent.run` is a generator of events, so the UI can show progress as it happens.
Every step is saved as it completes; closing the generator (the Stop button) leaves
the stored conversation consistent.

A long task pauses after a number of steps, and the user can let it continue.

Messages the user sends meanwhile are queued, and read before the next model call.
Commands the user always allows are run and shown as part of the run. In plan mode the
agent only looks and replies with a plan, which the user can then start.

When the model hits a short rate limit the agent waits. When it stays unavailable the
agent switches to the fallback model, if one is chosen.
"""
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from core.inference.base import ModelError
from core.storage.models import ChatMessage, QueuedMessage

from .history import (estimate_correction, estimate_tokens, fit_to_budget, message_tokens,
                      to_messages, without_thinking)
from .images import has_images, with_image_data, without_images
from .mentions import attached_files
from .permissions import Permissions
from core.browser import BROWSER_TOOLS, READ as BROWSER_READ, SCROLL as BROWSER_SCROLL, screen_message

from .prompt import build_system_prompt, task_note, with_task_note
from . import qa as testing
from . import checking
from . import steps as stepping
from .summary import SUMMARY_TOKENS, summarize, with_notes
from .tasks import drop_finished_tasks, session_tasks
from .tools import BUILTIN_TOOLS, UPDATE_TASKS, ToolBox, names_in_message, result_limit_for

MAX_BROWSER_REPEATS = 5    # the same browser action on the same page before a reply stops
GOING_IN_CIRCLES = ("Not done: you have already made this exact action on this page. Do something "
                    "different, such as the next item on your list.")
MAX_STEPS = 200            # replies in one go, unless LATCH_MAX_STEPS says otherwise
MAX_LIST_STEPS = 6         # replies that only update the task list and cost no step
# What the model is told when the user starts a plan. It repeats the plan, so the plan
# survives when the planning messages no longer fit.
START_PLAN = ("I approve your plan below. Carry it out now. If it has three or more steps, "
              "track them with update_tasks.\n\nThe plan:\n")
MAX_IDENTICAL_CALLS = 3
MAX_WAIT_SECONDS = 30      # the longest rate-limit pause worth sitting through
# Words in a model's error that mean it would not take the images.
_IMAGE_REFUSAL = re.compile(r"image|vision|multimodal|modalit|content must be a string",
                            re.IGNORECASE)
CANNOT_SEE = "[An image was attached here, but this model cannot see images.]"


def step_limit() -> int:
    try:
        return min(200, max(1, int(os.environ["LATCH_MAX_STEPS"])))
    except (KeyError, ValueError):
        return MAX_STEPS


def paused(rows: List[ChatMessage]) -> bool:
    """Whether the chat ends where the agent paused at its step limit."""
    return bool(rows) and bool((rows[-1].metadata_json or {}).get("paused"))


def serialize_message(row: ChatMessage) -> Dict[str, Any]:
    meta = row.metadata_json
    if meta and "provider_data" in meta:  # only the provider needs this
        meta = {key: value for key, value in meta.items() if key != "provider_data"}
    return {
        "role": row.role,
        "content": row.content,
        "metadata": meta,
        "timestamp": row.created_at.isoformat() if row.created_at else None,
    }


def _identity(model) -> tuple:
    return getattr(model, "provider", "ollama"), getattr(model, "model", "")


def _is_cloud_model(model) -> bool:
    return getattr(model, "provider", "ollama") != "ollama"


def _result_limit(model) -> int:
    return result_limit_for(model.num_ctx, cloud=_is_cloud_model(model))


def _used_browser(messages: List[Dict[str, Any]]) -> bool:
    """Whether the latest step used the browser, so its screen is worth showing."""
    for message in reversed(messages):
        if message.get("tool_calls"):
            return False
        if message["role"] == "tool" and message.get("tool_name") in BROWSER_TOOLS:
            return True
    return False


def _refused_images(error: ModelError) -> bool:
    return (not error.rate_limited and not error.unavailable
            and bool(_IMAGE_REFUSAL.search(str(error))))


def _cannot_see(model) -> bool:
    """Only a model that can say so is known not to see images."""
    can_see = getattr(model, "can_see", None)
    return can_see is not None and can_see() is False


def session_rows(db, session_id: str) -> List[ChatMessage]:
    return (db.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
            .all())


def parse_text_tool_call(content: str, known: set) -> Optional[Dict[str, Any]]:
    """
    Fallback for models that write a call as text. Strict on purpose: the reply must be
    nothing but one JSON call, so examples and quoted file contents never run.
    """
    text = re.sub(r"</?tool(?:_call)?>", "", content or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    if not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    name = data.get("name") or data.get("tool")
    arguments = data.get("arguments", data.get("args", {}))
    if not isinstance(name, str) or name not in known or not isinstance(arguments, dict):
        return None
    return {"name": name, "arguments": arguments}


def _last_correction(rows: List[ChatMessage], model_name: str) -> float:
    """The estimate correction learned from this chat's last call, if the model is the same."""
    for row in reversed(rows):
        meta = row.metadata_json or {}
        stats = meta.get("stats")
        if stats:
            if meta.get("model", model_name) != model_name:
                break
            return estimate_correction(stats.get("prompt_tokens"), stats.get("estimated_tokens"))
    return 1.0


def pending_after_last_reply(rows: List[ChatMessage]) -> Optional[List[ChatMessage]]:
    """The tool rows that end the conversation, or None if it does not end in tool results."""
    trailing: List[ChatMessage] = []
    for row in reversed(rows):
        if row.role != "tool":
            break
        trailing.append(row)
    return trailing[::-1] or None


def queued_messages(db, session_id: str) -> List[QueuedMessage]:
    """Messages the user sent that the agent has not read yet, oldest first."""
    return (db.query(QueuedMessage)
            .filter(QueuedMessage.session_id == session_id)
            .order_by(QueuedMessage.id.asc())
            .all())


def _has_queued(db, session_id: str) -> bool:
    return (db.query(QueuedMessage.id)
            .filter(QueuedMessage.session_id == session_id).first()) is not None


def latest_request(rows: List[ChatMessage]) -> str:
    """What the user is asking for now: their last message, with any sent during that task."""
    said: List[str] = []
    for row in reversed(rows):
        if row.role == "user":
            said.append(row.content)
            if not (row.metadata_json or {}).get("mid_task"):
                break
    return "\n".join(reversed(said))


def plan_to_start(rows: List[ChatMessage]) -> Optional[str]:
    """
    The plan that ends the chat: a finished reply written in plan mode. None if there is none.
    """
    if not rows or rows[-1].role != "assistant":
        return None
    meta = rows[-1].metadata_json or {}
    if not meta.get("planned") or meta.get("tool_calls") or meta.get("empty"):
        return None
    return without_thinking(rows[-1].content) or None


def can_resume(db, session_id: str) -> bool:
    """
    True when nothing in the last step waits for a decision and the agent has something to
    act on: a queued message, the outcome of an approved request, or the user's reason for
    rejecting one. A command the user stopped is none of these, so the agent waits.
    """
    results = pending_after_last_reply(session_rows(db, session_id)) or []
    metas = [row.metadata_json or {} for row in results]
    if any(m.get("status") == "pending" for m in metas):
        return False
    return (_has_queued(db, session_id)
            or any((m.get("decision") == "approve" and not m.get("stopped")) or m.get("reason")
                   for m in metas))


class Agent:
    def __init__(self, model, mcp_manager, session_factory, commands: bool = True,
                 fallback=None, helper=None, sleep=time.sleep, start_command=None, web=None, browser=None,
                 worker=None):
        self.model = model
        self.mcp = mcp_manager
        self.session_factory = session_factory
        self.commands = commands  # whether the model may ask to run commands
        self.fallback = fallback  # used when the model is rate limited or unreachable
        self.helper = helper      # summarizes turns that no longer fit
        self.sleep = sleep
        # start_command(db, call_id, workspace) runs an allowed command and returns it, or
        # None if it could not start. Without it, every command waits for approval.
        self.start_command = start_command
        self.browser = browser
        self.web = web            # reads pages and searches; None leaves those tools out
        self.worker = worker      # takes reading jobs from the model; None leaves it out

    def _can_fall_back(self, model, error: ModelError) -> bool:
        spare = self.fallback
        return (spare is not None and error.worth_a_fallback and getattr(spare, "ready", True)
                and _identity(spare) != _identity(model))

    def _wait(self, error: ModelError) -> Iterator[Dict[str, Any]]:
        """Sit out a short rate limit. One event a second, so Stop still works."""
        seconds = int(error.retry_after) + 1
        yield {"type": "notice", "message": f"{error} Waiting {seconds} seconds."}
        for left in range(seconds, 0, -1):
            yield {"type": "waiting", "seconds": left}
            self.sleep(1)

    def _conversation(self, db, session_id: str, budget: int, run=None):
        """The messages that fit in `budget` tokens, and what had to be cut."""
        if run:  # step by step: only the request, the notes and this step's messages
            rows = [r for r in session_rows(db, session_id) if r.id > run["after"]]
            at = self.browser.current_url() if self.browser and self.browser.available() else ""
            messages, trimmed = fit_to_budget(
                [stepping.step_message(run, at), *to_messages(rows)], budget)
            return messages, trimmed
        history = to_messages(session_rows(db, session_id))
        messages, trimmed = fit_to_budget(history, budget)
        if trimmed["dropped_turns"] and self.helper and getattr(self.helper, "ready", True):
            messages, trimmed = fit_to_budget(history, max(500, budget - SUMMARY_TOKENS))
            dropped = history[:len(history) - len(messages)]
            notes = yield from summarize(self.helper, session_id, dropped)
            if notes:
                messages[0] = with_notes(messages[0], notes)
                trimmed["summarized"] = True
        return messages, trimmed

    def run(self, session_id: str, workspace: Optional[Path], prompt: Optional[str] = None,
            plan: Optional[str] = None,
            images: Optional[List[Dict[str, Any]]] = None, steps_first: bool = False,
            run_plan: Optional[List[str]] = None,
            qa: bool = False, verify: bool = False) -> Iterator[Dict[str, Any]]:
        """
        Handle a new user message, or start a plan the user approved, or else continue after
        approvals. The caller takes the chat out of plan mode before a plan is started.
        """
        db = self.session_factory()
        started = time.perf_counter()
        unanswered: List[Dict[str, Any]] = []   # requested tools that have no stored result
        partial: Dict[str, List[str]] = {"content": [], "thinking": []}
        try:
            if prompt is not None or plan is not None:
                yield from self._take_queued(db, session_id, workspace)  # older ones first
                drop_finished_tasks(db, session_id)
                if plan is not None:
                    row = self._save(db, session_id, "user", START_PLAN + plan, {"plan": True})
                else:
                    meta = {"images": images} if images else {}
                    if verify:
                        meta["verify"] = True
                    files = attached_files(prompt, workspace, int(self.model.num_ctx * 0.3))
                    if files:
                        meta["attachments"] = files
                    row = self._save(db, session_id, "user", prompt, meta or None)
                yield {"type": "user", "message": serialize_message(row)}
                stepping.save(db, session_id, None)  # a new message ends any earlier run
                if qa:
                    if not (yield from self._start_qa(db, session_id, prompt, row.id)):
                        return
                elif steps_first:
                    yield from self._plan_steps(db, session_id, prompt)
                    return
            elif run_plan is not None:
                drop_finished_tasks(db, session_id)
                planned = stepping.load(db, session_id)
                goal = (planned or {}).get("goal") or latest_request(session_rows(db, session_id))
                row = self._save(db, session_id, "user", "Run these steps:\n" + "\n".join(
                    f"{n}. {title}" for n, title in enumerate(run_plan, 1)))
                yield {"type": "user", "message": serialize_message(row)}
                planned = stepping.new_run(goal, run_plan)
                planned.update(phase="running", after=row.id)
                stepping.save(db, session_id, planned)
                yield {"type": "tasks", "tasks": stepping.task_list(planned)}

            model = self.model  # replaced by the fallback if this one cannot reply
            permissions, toolbox, specs, system = self._setup(db, session_id, workspace, model)
            known = {s["function"]["name"] for s in specs} | set(BUILTIN_TOOLS)
            planning = permissions.planning()
            seen: Dict[str, int] = {}
            fixed = estimate_tokens(system) + estimate_tokens(specs)
            correction = _last_correction(session_rows(db, session_id), _identity(model)[1])

            limit = step_limit()
            steps, list_steps = 0, 0
            blind = checked = False  # whether images are left out for this model
            # A step by step run goes on until its steps are done; Stop still ends it.
            stepwise = stepping.copy_running(db, session_id) is not None
            while stepwise or steps < limit:
                steps += 1
                if (yield from self._take_queued(db, session_id, workspace)):
                    toolbox.request_names = names_in_message(
                        latest_request(session_rows(db, session_id)))
                run = stepping.copy_running(db, session_id)
                offered = specs
                if run and run.get("qa") and self.browser:  # each case names its device
                    self.browser.device = testing.device_of(run["steps"][run["current"]]["title"])
                if run:
                    if (yield from self._watch_step(db, session_id, run, model, seen)):
                        return
                    stepping.save(db, session_id, run)
                    offered = [s for s in specs if s["function"]["name"] != UPDATE_TASKS]
                reply = None
                waited = retried = False
                while True:
                    # Keep a quarter of the window free locally; cloud keeps more before trimming.
                    fraction = 0.90 if _is_cloud_model(model) else 0.75
                    budget = int(model.num_ctx * fraction / correction) - fixed
                    messages, trimmed = yield from self._conversation(db, session_id,
                                                                      max(500, budget), run)
                    if has_images(messages) and not checked:
                        checked = True
                        if _cannot_see(model):
                            blind = True
                            yield {"type": "notice", "message":
                                   f"{_identity(model)[1]} cannot see images, so they were left "
                                   "out."}
                    if blind:
                        messages = without_images(messages, CANNOT_SEE)
                    messages = with_image_data(db, session_id, messages)
                    screen = self.browser.screens.get(session_id) if self.browser else None
                    if screen and not blind and _used_browser(messages) and not _cannot_see(model):
                        messages = [*messages, screen_message(screen)]
                    note = None if run else task_note(session_tasks(db, session_id), planning)
                    if note:
                        messages = with_task_note(messages, note)
                    estimated = fixed + sum(message_tokens(m) for m in messages)
                    partial = {"content": [], "thinking": []}
                    try:
                        stream = model.stream_chat(
                            [{"role": "system", "content": system}, *messages], offered)
                        for event in stream:
                            if event["type"] == "done":
                                reply = event
                            else:
                                partial[event["type"]].append(event["text"])
                                yield event
                        break
                    except ModelError as exc:
                        # Try again only if nothing was shown yet.
                        clean = not any(partial.values())
                        if (clean and not waited and exc.rate_limited and exc.retry_after is not None
                                and exc.retry_after <= MAX_WAIT_SECONDS):
                            waited = True
                            yield from self._wait(exc)
                        elif clean and has_images(messages) and _refused_images(exc):
                            blind = True
                            yield {"type": "notice", "message":
                                   f"{exc} Trying again without the images."}
                        elif clean and not retried and exc.transient:
                            retried = True
                            yield {"type": "notice", "message": f"{exc} Trying once more."}
                        elif clean and self._can_fall_back(model, exc):
                            model = self.fallback
                            waited = retried = blind = checked = False
                            correction = 1.0
                            toolbox.max_result_tokens = _result_limit(model)
                            toolbox.cloud = _is_cloud_model(model)
                            toolbox.default_line_count = 2000 if toolbox.cloud else 250
                            yield {"type": "notice", "message":
                                   f"{exc} Switching to {_identity(model)[1]} for the rest of "
                                   "this reply."}
                        else:
                            yield {"type": "error", "message": str(exc)}
                            yield {"type": "done", "reason": "error"}
                            return
                if reply is None:
                    yield {"type": "error", "message": "The model sent no reply."}
                    yield {"type": "done", "reason": "error"}
                    return

                content, calls = reply["content"], reply["tool_calls"]
                if not calls:
                    text_call = parse_text_tool_call(content, known)
                    if text_call:
                        calls, content = [text_call], ""

                stats = {**reply.get("stats", {}), **trimmed, "estimated_tokens": estimated}
                correction = estimate_correction(stats.get("prompt_tokens"), estimated)
                provider, name = _identity(model)
                meta: Dict[str, Any] = {
                    "duration_s": round(time.perf_counter() - started, 2),
                    "stats": stats,
                    "provider": provider,
                    "model": name,
                }
                if planning:
                    meta["planned"] = True
                if reply.get("provider_data"):
                    meta["provider_data"] = reply["provider_data"]
                if calls:
                    meta["tool_calls"] = calls
                if reply.get("thinking"):
                    meta["thinking"] = reply["thinking"]
                if not content and not calls:
                    content = "The model returned an empty reply."
                    meta["empty"] = True
                row = self._save(db, session_id, "assistant", content, meta)
                partial = {"content": [], "thinking": []}
                unanswered = list(calls)
                yield {"type": "assistant", "message": serialize_message(row)}

                if not calls and run:
                    screen = self.browser.screens.get(session_id) if self.browser else None
                    left = None
                    acted = any(r.role == "tool" and r.id > run["after"]
                                for r in session_rows(db, session_id))
                    if run.get("qa") and not acted and run.get("checks", 0) < stepping.MAX_CHECKS:
                        left = "You have not used the browser for this case. Look and try it first."
                    elif run.get("qa"):
                        left = None  # the judge below decides what the case showed
                    elif screen and run.get("checks", 0) < stepping.MAX_CHECKS and any(
                            r.role == "tool" and r.id > run["after"]
                            and (r.metadata_json or {}).get("tool_name") in BROWSER_TOOLS
                            for r in session_rows(db, session_id)):
                        try:
                            left = stepping.check_step(
                                model, run["steps"][run["current"]]["title"], content, screen)
                        except ModelError:
                            left = None
                    if left:
                        run["checks"] = run.get("checks", 0) + 1
                        stepping.save(db, session_id, run)
                        row = self._save(db, session_id, "user", f"Latch check: not done yet. {left}",
                                         {"mid_task": True, "check": True})
                        yield {"type": "user", "queued": False, "message": serialize_message(row)}
                        continue
                    seen.clear()
                    if run.get("qa"):
                        yield from self._judge(session_id, run, model, content, screen)
                    if (yield from self._next_step(db, session_id, run, content, row.id)):
                        return
                    continue

                if not calls:
                    if steps < limit and _has_queued(db, session_id):
                        continue  # the user said more while this was being written
                    if workspace and permissions.applies_changes():
                        if (yield from self._check_work(db, session_id, workspace, model)):
                            continue  # there is something to fix
                    yield {"type": "done", "reason": "complete"}
                    return

                toolbox.new_turn()
                waiting = repeating = halted = False
                while unanswered and not halted:
                    call = unanswered[0]
                    start = None
                    name, arguments = call["name"], call["arguments"]
                    yield {"type": "tool_start", "name": name, "arguments": arguments}
                    # A browser action repeats only if the page is the same too.
                    on_page = (self.browser.current_url()
                               if self.browser and name in BROWSER_TOOLS else "")
                    signature = json.dumps([name, arguments, on_page], sort_keys=True, default=str)
                    seen[signature] = seen.get(signature, 0) + 1
                    stop_at, circling = MAX_IDENTICAL_CALLS, False
                    if name in BROWSER_TOOLS:
                        # A browser model is told it is going in circles before it is stopped.
                        looking = name in (BROWSER_READ, BROWSER_SCROLL)
                        stop_at = MAX_BROWSER_REPEATS * (3 if looking else 1)
                        circling = not looking and MAX_IDENTICAL_CALLS <= seen[signature] < stop_at
                    if run and seen[signature] >= stop_at and name in BROWSER_TOOLS:
                        circling = True  # said again, never a stop
                    if circling:
                        row = self._save_result(db, session_id, call, "error", GOING_IN_CIRCLES, {})
                    elif seen[signature] >= stop_at:
                        repeating = True
                        row = self._save_result(db, session_id, call, "error",
                                                "Stopped: this exact call was repeated.", {})
                    else:
                        outcome = toolbox.execute(name, arguments)
                        start = outcome.meta.pop("start", None)
                        waiting = waiting or (outcome.status == "pending" and start is None)
                        if outcome.meta.get("auto") and "proposal" in outcome.meta:
                            seen.clear()  # the project changed: running a check again is fine
                        amended = outcome.meta.pop("amended", None)
                        if amended:
                            outcome.meta["part_of"] = amended["id"]
                            original = update_proposal_card(db, session_id, amended)
                            if original:
                                yield {"type": "tool_update", "message": serialize_message(original)}
                        row = self._save_result(db, session_id, call, outcome.status,
                                                outcome.content, outcome.meta)
                    unanswered.pop(0)
                    if start is None:
                        yield {"type": "tool", "message": serialize_message(row)}
                    else:
                        halted = yield from self._run_allowed(db, row, start, workspace)

                if halted:
                    while unanswered:
                        row = self._save_result(
                            db, session_id, unanswered.pop(0), "error",
                            "Not run: the user stopped the command before this.", {})
                        yield {"type": "tool", "message": serialize_message(row)}
                    yield {"type": "done", "reason": "stopped_command"}
                    return
                if waiting:
                    yield {"type": "done", "reason": "approval"}
                    return
                if repeating and run:
                    seen.clear()
                    last_id = session_rows(db, session_id)[-1].id
                    if (yield from self._next_step(db, session_id, run,
                                                   "Given up: it kept repeating the same action.",
                                                   last_id)):
                        return
                    continue
                if repeating:
                    yield {"type": "done", "reason": "loop"}
                    return
                if list_steps < MAX_LIST_STEPS and all(c["name"] == UPDATE_TASKS for c in calls):
                    list_steps += 1
                    steps -= 1

            # Remembered, so the user can continue even after the page is loaded again.
            last = session_rows(db, session_id)[-1]
            last.metadata_json = {**(last.metadata_json or {}), "paused": limit}
            db.commit()
            yield {"type": "done", "reason": "step_limit", "steps": limit}
        finally:
            # Reached with leftovers only when stopped part way through.
            try:
                for call in unanswered:
                    self._save_result(db, session_id, call, "error",
                                      "Stopped by the user before this ran.", {})
                text = "".join(partial["content"]).strip()
                if text:
                    self._save(db, session_id, "assistant", text, {"stopped": True})
            finally:
                db.close()

    def _check_work(self, db, session_id: str, workspace: Path, model):
        """Test and review what was changed. True if the agent was told to fix something."""
        rows = session_rows(db, session_id)
        asked = next((r for r in reversed(rows) if r.role == "user" and (r.metadata_json or {}).get("verify")), None)
        if asked is None or any(r.role == "user" and r.id > asked.id and not (r.metadata_json or {}).get("mid_task")
                                for r in rows):
            return False
        changes = checking.changes_since(db, session_id, asked.created_at)
        earlier = [r for r in rows if r.id > asked.id and (r.metadata_json or {}).get("check")]
        last_change_id = changes[-1].id if changes else None
        if earlier and (earlier[-1].metadata_json or {}).get("changes") == last_change_id:
            yield {"type": "notice", "message": "Check: nothing was changed to fix it, so it stops here."}
            return False
        yield {"type": "notice", "message": "Checking the work: running the tests…"}
        command, passed, tests = checking.run_tests(workspace)
        if not changes:
            if passed:
                yield {"type": "notice", "message": "Tests passed."}
                return False
            yield {"type": "notice", "message": "Tests failed (even though no files were changed)."}
            problems = ""
        else:
            yield {"type": "notice", "message": "Tests " + ("passed." if passed else "failed.") + " Reviewing the changes…"}
            try:
                problems = checking.review(self.worker or model, asked.content, changes, tests)
            except ModelError as exc:
                yield {"type": "notice", "message": f"The review could not run: {exc}"}
                problems = ""
        if passed and not problems:
            yield {"type": "notice", "message": "Check passed."}
            return False
        if len(earlier) >= checking.MAX_ROUNDS:
            yield {"type": "notice", "message": f"Still not right after {checking.MAX_ROUNDS} rounds of fixing."}
            return False
        row = self._save(db, session_id, "user", checking.feedback(command, passed, tests, problems),
                         {"mid_task": True, "check": True, "changes": last_change_id})
        yield {"type": "user", "queued": False, "message": serialize_message(row)}
        return True

    def _start_qa(self, db, session_id: str, request: str, after: int):
        """Plan the test cases and set them running, with no approval in between."""
        def stop(message):
            self._save(db, session_id, "assistant", message, None)
            return message

        hosts = testing.hosts_of(request)
        if not hosts:
            yield {"type": "error", "message": stop("Give the web address to test.")}
        elif self.browser is None or not (testing.devices_in(request) == ["ipad"]
                                          or self.browser.available() or self.browser.start()):
            yield {"type": "error", "message": stop("No test browser could be started.")}
        else:
            self.browser.device = "desktop"
            yield {"type": "notice", "message": "Planning the test cases…"}
            written, goal = stepping.written_steps(request)
            try:
                if not written:
                    try:
                        page = self.browser.run(session_id, "browser_open",
                                                {"url": testing.addresses(request)[0]})
                    except Exception as exc:  # planning can go on without the page
                        page = f"It could not be opened: {exc}"
                    written = testing.test_cases(self.model, request, page)
            except ModelError as exc:
                yield {"type": "error", "message": stop(str(exc))}
            else:
                # Each case sees the site's addresses and the general rules, not the other cases.
                goal = goal if goal != "Follow the user's numbered steps." else request
                devices = testing.devices_in(request)
                if devices != ["desktop"]:
                    written = [f"[{device}] {case}" for device in devices for case in written]
                self.browser.device = devices[0]
                run = stepping.new_run(goal, written)
                run.update(phase="running", after=after, qa=True, hosts=hosts, id=testing.new_id())
                stepping.save(db, session_id, run)
                yield {"type": "tasks", "tasks": stepping.task_list(run)}
                return True
        yield {"type": "done", "reason": "error"}
        return False

    def _judge(self, session_id: str, run, model, report: str, screen):
        """Keep a case's verdict and screenshot. A judge reads the page itself."""
        step = run["steps"][run["current"]]
        claimed = testing.verdict_of(report)
        step["shot"] = testing.keep_screenshot(run["id"], run["current"] + 1, screen)
        page = getattr(self.browser, "views", {}).get(session_id, "")
        try:
            verdict, why = testing.judge(model, step["title"], report, page, screen)
        except ModelError as exc:
            verdict, why = testing.UNCLEAR, f"The judge could not run: {exc}"
        if verdict == testing.UNCLEAR:
            verdict = claimed
        elif claimed == testing.FAIL and verdict == testing.PASS:
            verdict = testing.DOUBTFUL
        step["verdict"], step["why"] = verdict, why
        yield {"type": "notice", "message": f"Case {run['current'] + 1}: {verdict}. {why}"}

    def _plan_steps(self, db, session_id: str, request: str):
        """Have the model split the request, and show the steps for the user to check."""
        yield {"type": "notice", "message": "Planning the steps…"}
        titles, goal = stepping.written_steps(request)
        try:
            titles = titles or stepping.ask_planner(self.model, stepping.PLANNER, request,
                                                    stepping.PLAN_TRIES) or [request]
        except ModelError as exc:
            yield {"type": "error", "message": str(exc)}
            yield {"type": "done", "reason": "error"}
            return
        run = stepping.new_run(goal, titles)
        stepping.save(db, session_id, run)
        listed = "\n".join(f"{n}. {title}" for n, title in enumerate(titles, 1))
        row = self._save(db, session_id, "assistant", "Planned steps:\n\n" + listed,
                         {"step_plan": titles})
        yield {"type": "assistant", "message": serialize_message(row)}
        yield {"type": "tasks", "tasks": stepping.task_list(run)}
        yield {"type": "done", "reason": "steps_planned", "plan": titles}

    def _next_step(self, db, session_id: str, run, note: str, after: int):
        """Move on from a step. Returns True when the whole job is finished."""
        last = stepping.finish_step(run, note, after)
        stepping.save(db, session_id, run)
        yield {"type": "tasks", "tasks": stepping.task_list(run)}
        if last:
            text = testing.write_report(run) if run.get("qa") else stepping.report(run)
            row = self._save(db, session_id, "assistant", text, None)
            yield {"type": "assistant", "message": serialize_message(row)}
            yield {"type": "done", "reason": "complete"}
        return last

    def _watch_step(self, db, session_id: str, run, model, seen):
        """A step that takes too long is split, and a split one that still does is given up."""
        run["calls"] += 1
        if run["calls"] <= stepping.CALLS_BEFORE_SPLIT:
            return False
        step = run["steps"][run["current"]]
        rows = session_rows(db, session_id)
        seen.clear()
        if step["split"]:
            run["calls"] = 1  # already split: keep working on it
            return False
        done_so_far = "\n".join(r.content[:200] for r in rows
                                if r.id > run["after"] and r.role == "assistant" and r.content)
        try:
            parts = stepping.ask_planner(
                model, stepping.SPLITTER,
                f"Task: {run['goal']}\nStep: {step['title']}\nDone so far:\n{done_so_far[-1500:]}")
        except ModelError:
            parts = []
        if stepping.split_step(run, parts, rows[-1].id):
            run["calls"] = 1
            yield {"type": "notice", "message": "That step was too big, so it was split."}
            yield {"type": "tasks", "tasks": stepping.task_list(run)}
        else:
            run["calls"] = 0
        return False

    def _setup(self, db, session_id: str, workspace: Optional[Path], model):
        """The permissions, tools, tool definitions and system prompt for a model call."""
        permissions = Permissions(db, session_id, workspace)
        cloud = _is_cloud_model(model)
        toolbox = ToolBox(db, session_id, workspace, self.mcp,
                          request=latest_request(session_rows(db, session_id)),
                          max_result_tokens=_result_limit(model), commands=self.commands,
                          permissions=permissions, may_start=self.start_command is not None,
                          web=self.web, worker=self.worker, browser=self.browser,
                          cloud=cloud)
        specs = toolbox.specs()
        run = stepping.copy_running(db, session_id)
        if run and run.get("qa"):  # testing: only the browser, only the site named, no asking
            toolbox.qa_hosts = run["hosts"]
            specs = [s for s in specs if s["function"]["name"] in BROWSER_TOOLS]
            return permissions, toolbox, specs, testing.SYSTEM
        system = build_system_prompt(workspace, commands=self.commands,
                                     applies_changes=permissions.applies_changes(),
                                     planning=permissions.planning(),
                                     keep_for=session_id,
                                     web=toolbox.web_tools(), worker=toolbox.worker is not None,
                                     browser=toolbox.has_browser(), cloud=cloud)
        return permissions, toolbox, specs, system

    def warm(self, session_id: str, workspace: Optional[Path]) -> bool:
        """
        Have a local model read this chat so far, as the next request will begin, while the
        user is still typing. The model is loaded if it was not, and Ollama keeps what it
        read, so the reply starts sooner. Returns whether anything was sent.
        """
        prepare = getattr(self.model, "prepare", None)
        if prepare is None:
            return False
        db = self.session_factory()
        try:
            _, _, specs, system = self._setup(db, session_id, workspace, self.model)
            rows = session_rows(db, session_id)
            correction = _last_correction(rows, _identity(self.model)[1])
            fixed = estimate_tokens(system) + estimate_tokens(specs)
            fraction = 0.90 if _is_cloud_model(self.model) else 0.75
            budget = int(self.model.num_ctx * fraction / correction) - fixed
            messages, _ = fit_to_budget(to_messages(rows), max(500, budget))
            messages = with_image_data(db, session_id, messages)
        finally:
            db.close()
        prepare([{"role": "system", "content": system}, *messages], specs)
        return True

    def _take_queued(self, db, session_id: str, workspace: Optional[Path]):
        """Add queued messages to the conversation. Returns whether there were any."""
        taken = False
        waiting = [(q.id, q.content, q.images) for q in queued_messages(db, session_id)]
        for item_id, content, images in waiting:
            if not db.query(QueuedMessage).filter(QueuedMessage.id == item_id).delete():
                continue  # the user removed it just now
            rows = session_rows(db, session_id)
            last = rows[-1] if rows else None
            meta: Dict[str, Any] = {"queued": True}
            if last and (last.role == "tool" or (last.metadata_json or {}).get("mid_task")):
                meta["mid_task"] = True
            else:
                drop_finished_tasks(db, session_id)  # this message starts the next request
            files = attached_files(content, workspace, int(self.model.num_ctx * 0.3))
            if files:
                meta["attachments"] = files
            if images:
                meta["images"] = images
            row = self._save(db, session_id, "user", content, meta)  # commits the removal too
            taken = True
            yield {"type": "user", "queued": True, "message": serialize_message(row)}
        return taken

    def _run_allowed(self, db, row: ChatMessage, call_id: int, workspace: Path):
        """
        Run a command the user always allows, showing it while it runs. Returns True if
        the user stopped it. Closing this run leaves the command going, and its result can
        then continue the chat, as for a command approved by hand.
        """
        run = self.start_command(db, call_id, workspace)
        db.refresh(row)
        yield {"type": "tool", "message": serialize_message(row)}
        if run is not None:
            while not run.finished.wait(1):
                yield {"type": "running", "seconds": int(run.seconds())}
            db.refresh(row)
            yield {"type": "tool_update", "message": serialize_message(row)}
            if run.result.stopped:
                return True
        # The agent reads the result now, so it must not also be what resumes the chat.
        row.metadata_json = {**row.metadata_json, "decision": "auto"}
        db.commit()
        return False

    @staticmethod
    def _save(db, session_id: str, role: str, content: str,
              meta: Optional[Dict[str, Any]] = None) -> ChatMessage:
        row = ChatMessage(session_id=session_id, role=role, content=content, metadata_json=meta)
        db.add(row)
        db.commit()
        db.refresh(row)
        return row

    def _save_result(self, db, session_id: str, call: Dict[str, Any], status: str,
                     content: str, extra: Dict[str, Any]) -> ChatMessage:
        meta = {"tool_name": call["name"], "arguments": call["arguments"], "status": status, **extra}
        return self._save(db, session_id, "tool", content, meta)


def _tool_row(db, session_id: str, kind: str, item_id: int) -> Optional[ChatMessage]:
    """The tool result that holds a given proposal or MCP call."""
    rows = db.query(ChatMessage).filter(
        ChatMessage.session_id == session_id, ChatMessage.role == "tool").all()
    return next((row for row in rows
                 if ((row.metadata_json or {}).get(kind) or {}).get("id") == item_id), None)


def save_review(db, session_id: str, proposal_id: int, review: Dict[str, Any]) -> None:
    """Keep a reviewer's opinion with the change it is about."""
    row = _tool_row(db, session_id, "proposal", proposal_id)
    if row:
        row.metadata_json = {**row.metadata_json, "review": review}
        db.commit()


def update_proposal_card(db, session_id: str, summary: Dict[str, Any]) -> Optional[ChatMessage]:
    """Show a waiting proposal's new content after a later edit was added to it."""
    row = _tool_row(db, session_id, "proposal", summary["id"])
    if row:
        row.metadata_json = {**row.metadata_json, "proposal": summary}
        db.commit()
    return row


def record_decision(db, session_id: str, kind: str, item_id: int, decision: str,
                    status: str, content: str, summary: Dict[str, Any], **notes: Any) -> bool:
    """
    Replace a waiting tool result with the outcome of the user's decision. `notes` are
    kept with it: `reason` (why the user rejected it) or `stopped`.
    """
    row = _tool_row(db, session_id, kind, item_id)
    if not row:
        return False
    row.content = content
    row.metadata_json = {**row.metadata_json, "status": status, "decision": decision, kind: summary,
                         **{name: value for name, value in notes.items() if value}}
    if kind == "proposal":
        # Later edits that were combined into this change share its outcome. Without
        # saying so, the model tends to make them again.
        note = ("This edit was applied as part of the change the user approved. Do not make it "
                "again." if status == "ok"
                else "This edit was part of that change, which was not applied.")
        for part in db.query(ChatMessage).filter(
                ChatMessage.session_id == session_id, ChatMessage.role == "tool").all():
            if (part.metadata_json or {}).get("part_of") == item_id:
                part.content = note
    db.commit()
    return True
