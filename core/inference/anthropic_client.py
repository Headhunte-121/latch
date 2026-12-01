"""
Client for the Anthropic Messages API (Claude).

Claude's reply is a list of blocks. When it reasons before using a tool, the reasoning
blocks and their signatures go back unchanged with the tool result, so they are kept in
"provider_data" and replayed only to the same model.
"""
import json
import re
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from .base import (STREAM_ERRORS, ModelError, ToolNames, key_problem, model_names, parse_arguments,
                   redact, request_stream, sse_data, stream_error)

BASE_URL = "https://api.anthropic.com"
API_VERSION = "2023-06-01"
MAX_REPLY_TOKENS = 16000
_BAD_ID_CHARACTER = re.compile(r"[^A-Za-z0-9_-]")


class AnthropicClient:
    provider = "anthropic"
    label = "Anthropic"

    def __init__(self, model: str, api_key: str = "", key_env: str = "ANTHROPIC_API_KEY",
                 base_url: str = BASE_URL, num_ctx: int = 32768, timeout: int = 300):
        self.model = model
        self.api_key = api_key
        self.key_env = key_env
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.timeout = timeout

    @property
    def ready(self) -> bool:
        return key_problem(self.api_key, self.key_env) is None

    def _headers(self) -> Dict[str, str]:
        problem = key_problem(self.api_key, self.key_env)
        if problem:
            raise ModelError(problem)
        return {"x-api-key": self.api_key, "anthropic-version": API_VERSION}

    def list_models(self, timeout: float = 10) -> List[str]:
        with request_stream(f"{self.base_url}/v1/models?limit=100", self._headers(), None, timeout,
                            self.label, self.api_key) as response:
            try:
                return model_names(json.load(response))
            except STREAM_ERRORS as exc:
                raise ModelError("Anthropic sent an unreadable model list.") from exc

    # -- request ------------------------------------------------------------

    def stream_chat(self, messages: List[Dict[str, Any]],
                    tools: Optional[List[Dict[str, Any]]] = None) -> Iterator[Dict[str, Any]]:
        headers = self._headers()
        names = ToolNames(tools)
        payload: Dict[str, Any] = {"model": self.model, "max_tokens": MAX_REPLY_TOKENS,
                                   "stream": True, "messages": self._messages(messages, names)}
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        if system:
            # The tools and instructions repeat on every step, so let them be cached.
            payload["system"] = [{"type": "text", "text": system,
                                  "cache_control": {"type": "ephemeral"}}]
        if tools:
            payload["tools"] = [{
                "name": names.wire(tool["function"]["name"]),
                "description": tool["function"].get("description", ""),
                "input_schema": tool["function"].get("parameters") or {"type": "object"},
            } for tool in tools]
        response = request_stream(f"{self.base_url}/v1/messages", headers, payload, self.timeout,
                                  self.label, self.api_key)
        yield from self._reply(response, names)

    def _messages(self, messages: List[Dict[str, Any]], names: ToolNames) -> List[Dict[str, Any]]:
        turns: List[Dict[str, Any]] = []
        calls: Dict[str, str] = {}   # our id -> id sent, for the latest assistant turn
        waiting: List[str] = []      # sent ids that still need a result
        used: Set[str] = set()

        def add(role: str, blocks: List[Dict[str, Any]]) -> None:
            if not blocks:
                return
            if turns and turns[-1]["role"] == role:
                turns[-1]["content"].extend(blocks)
            else:
                turns.append({"role": role, "content": list(blocks)})

        def close() -> None:
            add("user", [{"type": "tool_result", "tool_use_id": call_id, "is_error": True,
                          "content": "No result was recorded."} for call_id in waiting])
            waiting.clear()

        for position, message in enumerate(messages):
            role = message["role"]
            if role == "system":
                continue
            if role == "tool":
                own = message.get("tool_call_id")
                sent = calls.get(own) if own else (waiting[0] if waiting else None)
                if sent in waiting:
                    waiting.remove(sent)
                    add("user", [{"type": "tool_result", "tool_use_id": sent,
                                  "content": message["content"] or "(empty)"}])
                continue
            close()
            if role == "user":
                images = [{"type": "image", "source": {
                    "type": "base64", "media_type": image["media_type"], "data": image["data"]}}
                    for image in message.get("images") or [] if image.get("data")]
                add("user", [*images, {"type": "text", "text": message["content"] or "(empty)"}])
                continue
            blocks, calls = self._assistant(message, names, position, used)
            waiting.extend(calls.values())
            add("assistant", blocks)
        close()
        return turns

    def _assistant(self, message: Dict[str, Any], names: ToolNames, position: int,
                   used: Set[str]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
        ids: Dict[str, str] = {}
        requests = []
        for number, call in enumerate(message.get("tool_calls") or []):
            own = call.get("id") or f"call_{position}_{number}"
            sent = _BAD_ID_CHARACTER.sub("_", own)
            while sent in used:
                sent += "_x"
            used.add(sent)
            ids[own] = sent
            arguments = call["function"]["arguments"]
            requests.append({"type": "tool_use", "id": sent,
                             "name": names.wire(call["function"]["name"]),
                             "input": arguments if isinstance(arguments, dict) else {}})

        if (message.get("provider"), message.get("model")) == (self.provider, self.model):
            stored = (message.get("provider_data") or {}).get("content")
            # Replay as received, unless the history was shortened to save space.
            if stored and [b for b in stored if b.get("type") == "tool_use"] == requests:
                return stored, ids
        text = (message.get("content") or "").strip()
        return ([{"type": "text", "text": text}] if text else []) + requests, ids

    # -- reply --------------------------------------------------------------

    def _reply(self, response, names: ToolNames) -> Iterator[Dict[str, Any]]:
        blocks: Dict[int, Dict[str, Any]] = {}
        inputs: Dict[int, List[str]] = {}
        usage: Dict[str, Any] = {}
        stop = None
        finished = False
        try:
            with response:
                for data in sse_data(response):
                    event = json.loads(data)
                    kind = event.get("type")
                    if kind == "error":
                        raise stream_error(self.label, event.get("error"), self.api_key)
                    if kind == "message_start":
                        usage.update(event["message"].get("usage") or {})
                    elif kind == "content_block_start":
                        block = dict(event["content_block"])
                        blocks[event["index"]] = block
                        for key, shown in (("text", "content"), ("thinking", "thinking")):
                            if block.get("type") == key and block.get(key):
                                yield {"type": shown, "text": block[key]}
                    elif kind == "content_block_delta":
                        index, delta = event["index"], event["delta"]
                        block = blocks[index]
                        if delta["type"] == "text_delta":
                            block["text"] = block.get("text", "") + delta["text"]
                            yield {"type": "content", "text": delta["text"]}
                        elif delta["type"] == "thinking_delta":
                            block["thinking"] = block.get("thinking", "") + delta["thinking"]
                            yield {"type": "thinking", "text": delta["thinking"]}
                        elif delta["type"] == "signature_delta":
                            block["signature"] = block.get("signature", "") + delta["signature"]
                        elif delta["type"] == "input_json_delta":
                            inputs.setdefault(index, []).append(delta["partial_json"])
                    elif kind == "message_delta":
                        stop = (event.get("delta") or {}).get("stop_reason") or stop
                        usage.update(event.get("usage") or {})
                    elif kind == "message_stop":
                        finished = True
                        break
        except (*STREAM_ERRORS, AttributeError, TypeError, KeyError) as exc:
            raise ModelError(f"The reply from Anthropic broke off: "
                             f"{redact(str(exc), self.api_key)}", transient=True) from None
        if not finished:
            raise ModelError("Anthropic stopped before finishing its reply.", transient=True)

        ordered, tool_calls = [], []
        for index in sorted(blocks):
            block = blocks[index]
            if block.get("type") == "tool_use":
                arguments = (parse_arguments("".join(inputs[index])) if index in inputs
                             else block.get("input") or {})
                block["input"] = arguments if isinstance(arguments, dict) else {}
                tool_calls.append({"id": block["id"], "name": names.original(block["name"]),
                                   "arguments": arguments})
            if block.get("type") != "text" or block.get("text"):
                ordered.append(block)
        content = "".join(b.get("text", "") for b in ordered if b.get("type") == "text")
        if stop == "refusal" and not content and not tool_calls:
            content = "The model declined to answer this request."
            yield {"type": "content", "text": content}
        counted = [usage.get(key) for key in
                   ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]
        done: Dict[str, Any] = {
            "type": "done",
            "content": content,
            "thinking": "".join(b.get("thinking", "") for b in ordered if b.get("type") == "thinking"),
            "tool_calls": tool_calls,
            "stats": {"prompt_tokens": sum(n or 0 for n in counted) or None,
                      "reply_tokens": usage.get("output_tokens"),
                      "done_reason": stop, "num_ctx": self.num_ctx},
        }
        if any(b.get("type") in ("thinking", "redacted_thinking") for b in ordered):
            done["provider_data"] = {"content": ordered}
        yield done
