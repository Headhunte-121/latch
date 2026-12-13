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
from .prompt import build_system_prompt, task_note, with_task_note
from .summary import SUMMARY_TOKENS, summarize, with_notes
from .tasks import drop_finished_tasks, session_tasks
from .tools import BUILTIN_TOOLS, UPDATE_TASKS, ToolBox, names_in_message, result_limit_for

MAX_STEPS = 25             # replies in one go, unless LATCH_MAX_STEPS says otherwise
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


def _result_limit(model) -> int:
    return result_limit_for(model.num_ctx)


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
                 fallback=None, helper=None, sleep=time.sleep, start_command=None, web=None,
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

    def _conversation(self, db, session_id: str, budget: int):
        """The messages that fit in `budget` tokens, and what had to be cut."""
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
            images: Optional[List[Dict[str, Any]]] = None) -> Iterator[Dict[str, Any]]:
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
                    files = attached_files(prompt, workspace, int(self.model.num_ctx * 0.3))
                    if files:
                        meta["attachments"] = files
                    row = self._save(db, session_id, "user", prompt, meta or None)
                yield {"type": "user", "message": serialize_message(row)}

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
            while steps < limit:
                steps += 1
                if (yield from self._take_queued(db, session_id, workspace)):
                    toolbox.request_names = names_in_message(
                        latest_request(session_rows(db, session_id)))
                reply = None
                waited = retried = False
                while True:
                    # Keep a quarter of the window free for the reply.
                    budget = int(model.num_ctx * 0.75 / correction) - fixed
                    messages, trimmed = yield from self._conversation(db, session_id,
                                                                      max(500, budget))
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
                    note = task_note(session_tasks(db, session_id), planning)
                    if note:
                        messages = with_task_note(messages, note)
                    estimated = fixed + sum(message_tokens(m) for m in messages)
                    partial = {"content": [], "thinking": []}
                    try:
                        stream = model.stream_chat(
                            [{"role": "system", "content": system}, *messages], specs)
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

                if not calls:
                    if steps < limit and _has_queued(db, session_id):
                        continue  # the user said more while this was being written
                    yield {"type": "done", "reason": "complete"}
                    return

                toolbox.new_turn()
                waiting = repeating = halted = False
                while unanswered and not halted:
                    call = unanswered[0]
                    start = None
                    name, arguments = call["name"], call["arguments"]
                    yield {"type": "tool_start", "name": name, "arguments": arguments}
                    signature = json.dumps([name, arguments], sort_keys=True, default=str)
                    seen[signature] = seen.get(signature, 0) + 1
                    if seen[signature] >= MAX_IDENTICAL_CALLS:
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

    def _setup(self, db, session_id: str, workspace: Optional[Path], model):
        """The permissions, tools, tool definitions and system prompt for a model call."""
        permissions = Permissions(db, session_id, workspace)
        toolbox = ToolBox(db, session_id, workspace, self.mcp,
                          request=latest_request(session_rows(db, session_id)),
                          max_result_tokens=_result_limit(model), commands=self.commands,
                          permissions=permissions, may_start=self.start_command is not None,
                          web=self.web, worker=self.worker)
        specs = toolbox.specs()
        system = build_system_prompt(workspace, commands=self.commands,
                                     applies_changes=permissions.applies_changes(),
                                     planning=permissions.planning(),
                                     keep_for=session_id,
                                     web=toolbox.web_tools(), worker=toolbox.worker is not None)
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
            budget = int(self.model.num_ctx * 0.75 / correction) - fixed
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
