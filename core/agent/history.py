"""
Turn stored chat rows into model messages that fit the context window.

When a conversation grows too large, space is recovered in this order:
  0. images attached before the current request are left out,
  1. old tool results and old file contents are replaced by a short note,
  2. the oldest turns are left out (a turn starts at a user message),
  3. as a last resort, long results in the current turn are shortened.
Nothing is deleted from the database.
"""
import json
import re
from typing import Any, Dict, List, Tuple

from .images import without_images

CHARS_PER_TOKEN = 3.6
KEEP_RECENT_RESULTS = 3
DROP_STEPS_TOGETHER = 10    # old steps of a long task are left out ten at a time
MAX_RESULT_TOKENS = 12000  # one tool result, however large the window
IMAGE_TOKENS = 1500        # a rough cost for one image, which the page shrinks first
OLD_IMAGE = "[An image was attached here; it is left out to save space.]"
# Bookkeeping that is not part of the conversation's size.
_NOT_COUNTED = ("provider", "model", "provider_data", "tool_call_id", "follow_up", "images")
_THINK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL)
_ONE_TOKEN_EACH = re.compile(r"[0-9]|[^\x00-\x7f]")


def without_thinking(text: str) -> str:
    """A reply without the model's own reasoning."""
    return _THINK.sub("", text or "").strip()


def count_tokens(text: str) -> int:
    """
    Rough token count. Qwen-style tokenizers give every digit its own token, so
    number-heavy files cost far more than their length suggests.
    """
    singles = len(_ONE_TOKEN_EACH.findall(text))
    return singles + int((len(text) - singles) / CHARS_PER_TOKEN)


def estimate_tokens(value: Any) -> int:
    """Estimate for a message or tool list, including a little framing overhead."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return count_tokens(text) + 4


def message_tokens(message: Dict[str, Any]) -> int:
    counted = {key: value for key, value in message.items() if key not in _NOT_COUNTED}
    if counted.get("tool_calls"):
        counted["tool_calls"] = [{"function": call["function"]} for call in counted["tool_calls"]]
    return estimate_tokens(counted) + IMAGE_TOKENS * len(message.get("images") or [])


def estimate_correction(actual: Any, estimated: Any) -> float:
    """How far an estimate fell short of the model's own count, to allow for next time."""
    if not actual or not estimated:
        return 1.0
    return min(3.0, max(1.0, actual / estimated))


def _request_name(meta: Dict[str, Any]) -> str:
    """What the user decided on, in words."""
    proposal = meta.get("proposal")
    if proposal:
        path = proposal.get("file_path", "a file")
        if proposal.get("action") == "delete":
            return f"deleting {path}"
        if proposal.get("action") == "rename":
            return f"renaming {path} to {proposal.get('new_path')}"
        return f"your change to {path}"
    call = meta.get("mcp_call") or {}
    if call.get("tool") == "run_command":
        return f"the command `{(call.get('arguments') or {}).get('command', '')}`"
    return f"the {call.get('tool') or 'tool'} call"


def to_messages(rows: List[Any]) -> List[Dict[str, Any]]:
    """
    Convert ChatMessage rows. Tool results without their request are skipped.

    Every tool call gets an id that its result repeats, and assistant messages say which
    provider and model wrote them. Cloud providers need both.

    A reason the user gave for rejecting something follows the step's results as a message
    from the user, marked `follow_up` because it does not start a new turn.
    """
    messages: List[Dict[str, Any]] = []
    waiting: List[str] = []  # ids of the calls whose results come next
    used: set = set()
    reasons: List[str] = []

    def add_reasons() -> None:
        if reasons:
            messages.append({"role": "user", "follow_up": True, "content": "\n".join(reasons)})
            reasons.clear()

    for position, row in enumerate(rows):
        meta = row.metadata_json or {}
        if row.role == "tool":
            if waiting:
                messages.append({"role": "tool", "tool_name": meta.get("tool_name", ""),
                                 "tool_call_id": waiting.pop(0), "content": row.content})
                if meta.get("reason"):
                    reasons.append(f"I rejected {_request_name(meta)}. {meta['reason']}")
            continue
        add_reasons()
        waiting = []
        if row.role == "user":
            content = row.content
            for attached in meta.get("attachments") or []:
                content += f"\n\n[Attached file {attached['path']}]\n{attached['content']}"
            message = {"role": "user", "content": content}
            if meta.get("mid_task"):  # sent while the agent was working: not a new turn
                message["follow_up"] = True
            if meta.get("images"):  # their data is added just before sending
                message["images"] = [dict(image) for image in meta["images"]]
            messages.append(message)
            continue
        calls = meta.get("tool_calls") or []
        content = without_thinking(row.content)
        if not content and not calls:
            continue
        message: Dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = []
            for number, call in enumerate(calls):
                call_id = call.get("id")
                if not call_id or call_id in used:  # some servers reuse ids
                    call_id = f"call_{getattr(row, 'id', None) or position}_{number}"
                used.add(call_id)
                waiting.append(call_id)
                message["tool_calls"].append(
                    {"id": call_id,
                     "function": {"name": call["name"], "arguments": call["arguments"]}})
        for key in ("provider", "model", "provider_data"):
            if meta.get(key):
                message[key] = meta[key]
        messages.append(message)
    add_reasons()
    return messages


def _total(messages: List[Dict[str, Any]]) -> int:
    return sum(message_tokens(m) for m in messages)


def _shrink_arguments(message: Dict[str, Any]) -> Dict[str, Any]:
    calls = []
    for call in message["tool_calls"]:
        arguments = call["function"]["arguments"]
        if isinstance(arguments, dict):
            arguments = {key: ("[omitted]" if isinstance(value, str) and len(value) > 200 else value)
                         for key, value in arguments.items()}
        calls.append({**call, "function": {"name": call["function"]["name"], "arguments": arguments}})
    return {**message, "tool_calls": calls}


def _without_old_steps(messages: List[Dict[str, Any]], budget: int) -> Tuple[List[Dict[str, Any]], int]:
    """Leave out the oldest steps of a long task, keeping the request and the latest steps.

    A step is a reply from the model with everything that answers it, so each tool call
    keeps its results.
    """
    current = max((i for i, m in enumerate(messages)
                   if m["role"] == "user" and not m.get("follow_up")), default=0)
    steps = [i for i in range(current + 1, len(messages)) if messages[i]["role"] == "assistant"]
    if len(steps) <= KEEP_RECENT_RESULTS:
        return messages, 0
    over = _total(messages) - budget + 40          # 40: room for the note
    cut, removed = 0, 0
    while removed < over and cut < len(steps) - KEEP_RECENT_RESULTS:
        removed += _total(messages[steps[cut]:steps[cut + 1]])
        cut += 1
    # Whole blocks, so the start of the prompt stays the same for several steps and is reused.
    cut = min(-(-cut // DROP_STEPS_TOGETHER) * DROP_STEPS_TOGETHER, len(steps) - KEEP_RECENT_RESULTS)
    request = messages[current]
    note = (f"\n\n[{cut} earlier steps of this task were left out to save space. "
            "Check the task list and the files for what is already done.]")
    return (messages[:current] + [{**request, "content": request.get("content", "") + note}]
            + messages[steps[cut]:]), cut


def fit_to_budget(messages: List[Dict[str, Any]], budget: int) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Return messages whose estimated size is within `budget` tokens, plus what was cut."""
    info = {"shortened_results": 0, "dropped_turns": 0, "dropped_steps": 0}
    messages = list(messages)

    if _total(messages) > budget:
        current = max((i for i, m in enumerate(messages)
                       if m["role"] == "user" and not m.get("follow_up")), default=0)
        messages = without_images(messages[:current], OLD_IMAGE) + messages[current:]

    if _total(messages) > budget:
        results = [i for i, m in enumerate(messages) if m["role"] == "tool"]
        # The latest step is left whole: the model has not answered its results yet.
        latest = max((i for i, m in enumerate(messages) if m.get("tool_calls")), default=0)
        old = {i for i in results[:-KEEP_RECENT_RESULTS] if i < latest}
        for index, message in enumerate(messages):
            if index in old and len(message["content"]) > 200:
                note = (f"[Earlier result of {message['tool_name']} left out to save space. "
                        "Call the tool again if you need it.]")
                messages[index] = {**message, "content": note}
                info["shortened_results"] += 1
            elif (message.get("tool_calls") and results and index < latest
                    and index < min(results[-KEEP_RECENT_RESULTS:])):
                messages[index] = _shrink_arguments(message)

    while _total(messages) > budget:
        starts = [i for i, m in enumerate(messages)
                  if m["role"] == "user" and not m.get("follow_up")]
        if len(starts) < 2:
            break
        messages = messages[starts[1]:]
        info["dropped_turns"] += 1

    if _total(messages) > budget:
        messages, info["dropped_steps"] = _without_old_steps(messages, budget)

    while _total(messages) > budget:
        index, size = max(
            ((i, len(m.get("content", ""))) for i, m in enumerate(messages)),
            key=lambda item: item[1], default=(0, 0))
        if size <= 600:
            break
        content = messages[index]["content"]
        keep = max(500, size // 2)
        messages[index] = {**messages[index],
                           "content": content[:keep] + "\n[... shortened to fit the context window ...]"}
        info["shortened_results"] += 1

    return messages, info
