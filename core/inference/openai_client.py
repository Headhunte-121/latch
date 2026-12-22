"""
Client for services that speak the OpenAI chat completions format: Gemini, OpenAI,
OpenRouter, Groq, Mistral, DeepSeek and your own server (LM Studio, llama.cpp, vLLM).

Some providers need their own data sent back with later requests. It is kept in
"provider_data" and replayed only to the same provider and model:
  Gemini      thought signatures on tool calls (requests fail without them)
  DeepSeek    the reasoning that came before a tool call
  OpenRouter  reasoning details
"""
import hashlib
import json
import re
from typing import Any, Dict, Iterator, List, Optional

from .base import (STREAM_ERRORS, ModelError, ToolNames, key_problem, model_names, parse_arguments,
                   redact, request_stream, sse_data, stream_error)
from .ratelimit import limiter_for

# Google's documented value that skips the signature check for a call another model made.
SKIP_SIGNATURE = "skip_thought_signature_validator"
# Providers that report token counts in a stream only when asked to.
ASK_FOR_USAGE = {"openai", "gemini", "openrouter", "groq", "deepseek"}
# JSON Schema keywords Gemini's function declarations may refuse.
GEMINI_UNSUPPORTED = {"$schema", "$id", "additionalProperties"}


class OpenAICompatibleClient:
    def __init__(self, provider: str, base_url: str, model: str, api_key: str = "",
                 key_env: str = "", label: str = "", num_ctx: int = 32768,
                 temperature: Optional[float] = None, timeout: int = 300, needs_key: bool = True,
                 problem: str = "", rpm: int = 0):
        self.problem = problem  # a configuration mistake that stops every request
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.key_env = key_env
        self.label = label or provider
        self.num_ctx = num_ctx
        self.temperature = temperature  # None leaves the provider's default
        self.timeout = timeout
        self.no_thinking = False
        self.thinking_budget: Optional[int] = None  # tokens; None leaves it to the model
        self.max_tokens: Optional[int] = None  # of a reply; None leaves it to the service
        self.needs_key = needs_key
        self.rpm = max(0, int(rpm))
        self._limiter = limiter_for(f"{provider}:{self.base_url}", self.rpm) if self.rpm > 0 else None

    @property
    def ready(self) -> bool:
        if self.problem:
            return False
        return not self.needs_key or key_problem(self.api_key, self.key_env) is None

    def _headers(self) -> Dict[str, str]:
        if self.problem:
            raise ModelError(self.problem)
        if not self.needs_key and not self.api_key:
            return {}
        problem = key_problem(self.api_key, self.key_env)
        if problem:
            raise ModelError(problem)
        return {"Authorization": f"Bearer {self.api_key}"}

    def list_models(self, timeout: float = 10) -> List[str]:
        with request_stream(f"{self.base_url}/models", self._headers(), None, timeout,
                            self.label, self.api_key) as response:
            try:
                return model_names(json.load(response))
            except STREAM_ERRORS as exc:
                raise ModelError(f"{self.label} sent an unreadable model list.") from exc

    # -- request ------------------------------------------------------------

    def stream_chat(self, messages: List[Dict[str, Any]],
                    tools: Optional[List[Dict[str, Any]]] = None) -> Iterator[Dict[str, Any]]:
        headers = self._headers()
        names = ToolNames(tools)
        payload: Dict[str, Any] = {"model": self.model, "stream": True,
                                   "messages": self._messages(messages, names)}
        if tools:
            payload["tools"] = [self._tool(tool, names) for tool in tools]
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.no_thinking and self.provider == "nvidia":
            # Checked on the live service: reasoning_effort is ignored there, this is not.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif self.thinking_budget and self.provider == "nvidia":
            payload["reasoning_budget"] = self.thinking_budget
        if self.max_tokens and self.provider == "nvidia":
            payload["max_tokens"] = self.max_tokens
        if self.provider in ASK_FOR_USAGE:
            payload["stream_options"] = {"include_usage": True}
        yield from self._reply(self._open(headers, payload), names)

    def _open(self, headers: Dict[str, str], payload: Dict[str, Any]):
        while True:
            if self._limiter is not None:
                self._limiter.acquire()
            try:
                return request_stream(f"{self.base_url}/chat/completions", headers, payload,
                                      self.timeout, self.label, self.api_key)
            except ModelError as exc:
                # Some models refuse an optional setting: drop it and ask again.
                refused = [key for key in ("temperature", "stream_options", "chat_template_kwargs", "reasoning_budget")
                           if exc.status == 400 and key in payload and key in str(exc)]
                if not refused:
                    raise
                for key in refused:
                    del payload[key]

    def _tool(self, tool: Dict[str, Any], names: ToolNames) -> Dict[str, Any]:
        function = dict(tool["function"])
        function["name"] = names.wire(function["name"])
        if self.provider == "gemini" and "parameters" in function:
            function["parameters"] = _without(function["parameters"], GEMINI_UNSUPPORTED)
        return {"type": "function", "function": function}

    def _messages(self, messages: List[Dict[str, Any]], names: ToolNames) -> List[Dict[str, Any]]:
        wire: List[Dict[str, Any]] = []
        waiting: List[str] = []  # tool calls that still need a result

        def close() -> None:
            wire.extend({"role": "tool", "tool_call_id": call_id,
                         "content": "No result was recorded."} for call_id in waiting)
            waiting.clear()

        for position, message in enumerate(messages):
            if message["role"] == "tool":
                own = message.get("tool_call_id")
                call_id = self._call_id(own) if own else (waiting[0] if waiting else None)
                if call_id in waiting:
                    waiting.remove(call_id)
                    wire.append({"role": "tool", "tool_call_id": call_id,
                                 "content": message["content"]})
                continue
            close()
            if message["role"] == "assistant":
                item = self._assistant(message, names, position)
                waiting.extend(call["id"] for call in item.get("tool_calls", []))
                wire.append(item)
            else:
                wire.append({"role": message["role"], "content": _content(message)})
        close()
        return wire

    def _call_id(self, call_id: str) -> str:
        """Ids another provider made, reshaped where this one is strict about them."""
        digest = hashlib.sha256(call_id.encode("utf-8")).hexdigest()
        if self.provider == "mistral" and not re.fullmatch(r"[A-Za-z0-9]{9}", call_id):
            return digest[:9]  # Mistral takes exactly nine letters and digits
        if self.provider == "openai" and len(call_id) > 40:
            return f"call_{digest[:32]}"
        return call_id

    def _assistant(self, message: Dict[str, Any], names: ToolNames, position: int) -> Dict[str, Any]:
        same = (message.get("provider"), message.get("model")) == (self.provider, self.model)
        data = (message.get("provider_data") or {}) if same else {}
        item: Dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
        extras = data.get("calls") or []
        calls = []
        for number, call in enumerate(message.get("tool_calls") or []):
            function = call["function"]
            entry: Dict[str, Any] = {
                "id": self._call_id(call.get("id") or f"call_{position}_{number}"),
                "type": "function",
                "function": {"name": names.wire(function["name"]),
                             "arguments": _argument_text(function["arguments"])},
            }
            extra = dict(extras[number] or {}) if number < len(extras) else {}
            if self.provider == "gemini" and number == 0:
                google = extra.get("google") or {}
                if not google.get("thought_signature"):
                    extra["google"] = {**google, "thought_signature": SKIP_SIGNATURE}
            if extra:
                entry["extra_content"] = extra
            calls.append(entry)
        if calls:
            item["tool_calls"] = calls
        if self.provider == "deepseek":
            item["reasoning_content"] = data.get("reasoning_content", "")
        for key in ("reasoning_details", "extra_content"):
            if data.get(key):
                item[key] = data[key]
        return item

    # -- reply --------------------------------------------------------------

    def _reply(self, response, names: ToolNames) -> Iterator[Dict[str, Any]]:
        text: Dict[str, List[str]] = {"content": [], "thinking": []}
        calls: List[Dict[str, Any]] = []
        details: List[Dict[str, Any]] = []
        extra: Dict[str, Any] = {}
        usage: Dict[str, Any] = {}
        finish = None
        ended = False
        try:
            with response:
                for data in sse_data(response):
                    if data == "[DONE]":
                        ended = True
                        break
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise stream_error(self.label, chunk["error"], self.api_key)
                    usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage
                    for choice in chunk.get("choices") or []:
                        if choice.get("index"):  # only the first reply is used
                            continue
                        delta = choice.get("delta") or {}
                        for kind, piece in _texts(delta):
                            text[kind].append(piece)
                            yield {"type": kind, "text": piece}
                        for item in delta.get("tool_calls") or []:
                            _add_call(calls, item)
                        _add_details(details, delta.get("reasoning_details"))
                        _merge(extra, delta.get("extra_content"))
                        if choice.get("finish_reason") == "error":
                            raise stream_error(self.label, choice.get("error") or "the reply failed",
                                               self.api_key)
                        finish = choice.get("finish_reason") or finish
        except (*STREAM_ERRORS, AttributeError, TypeError, KeyError) as exc:
            raise ModelError(f"The reply from {self.label} broke off: "
                             f"{redact(str(exc), self.api_key)}", transient=True) from None
        if finish is None and not ended:
            raise ModelError(f"{self.label} stopped before finishing its reply.", transient=True)

        calls = [call for call in calls if call["name"]]
        tool_calls = []
        for call in calls:
            arguments = call["arguments"]
            entry = {"name": names.original(call["name"]),
                     "arguments": parse_arguments(arguments) if isinstance(arguments, str)
                     else arguments}
            if call["id"]:
                entry["id"] = call["id"]
            tool_calls.append(entry)
        done: Dict[str, Any] = {
            "type": "done",
            "content": "".join(text["content"]),
            "thinking": "".join(text["thinking"]),
            "tool_calls": tool_calls,
            "stats": {"prompt_tokens": usage.get("prompt_tokens"),
                      "reply_tokens": usage.get("completion_tokens"),
                      "done_reason": finish, "num_ctx": self.num_ctx},
        }
        keep = self._provider_data(done["thinking"], details, extra, calls)
        if keep:
            done["provider_data"] = keep
        yield done

    def _provider_data(self, thinking: str, details: list, extra: dict,
                       calls: list) -> Dict[str, Any]:
        """What must be sent back with later requests."""
        keep: Dict[str, Any] = {}
        if self.provider == "gemini":
            if any(call["extra"] for call in calls):
                keep["calls"] = [call["extra"] for call in calls]
            if extra:
                keep["extra_content"] = extra
        elif self.provider == "deepseek" and thinking:
            keep["reasoning_content"] = thinking
        elif self.provider == "openrouter" and details:
            keep["reasoning_details"] = details
        return keep


def _without(schema: Any, keys: set) -> Any:
    """A copy of a JSON Schema without some keywords. Property names are left alone."""
    if isinstance(schema, list):
        return [_without(item, keys) for item in schema]
    if not isinstance(schema, dict):
        return schema
    result = {}
    for key, value in schema.items():
        if key in keys:
            continue
        if key == "properties" and isinstance(value, dict):
            result[key] = {name: _without(part, keys) for name, part in value.items()}
        else:
            result[key] = _without(value, keys)
    return result


def _content(message: Dict[str, Any]) -> Any:
    """A message's text, or its text and images as the parts providers take."""
    images = [image for image in message.get("images") or [] if image.get("data")]
    if not images:
        return message["content"]
    parts = [{"type": "text", "text": message["content"] or "See the attached image."}]
    return parts + [{"type": "image_url", "image_url": {
        "url": f"data:{image['media_type']};base64,{image['data']}"}} for image in images]


def _argument_text(arguments: Any) -> str:
    """Tool arguments as the JSON object text providers expect."""
    if isinstance(arguments, str):
        if isinstance(parse_arguments(arguments), dict):
            return arguments or "{}"
    elif isinstance(arguments, dict):
        return json.dumps(arguments, ensure_ascii=False)
    return json.dumps({"unreadable_arguments": arguments}, ensure_ascii=False)


def _texts(delta: Dict[str, Any]) -> Iterator[tuple]:
    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        yield "thinking", reasoning
    content = delta.get("content")
    if isinstance(content, str) and content:
        yield "content", content
    elif isinstance(content, list):  # typed parts, as Mistral's reasoning models send
        for part in content:
            if part.get("type") == "text" and part.get("text"):
                yield "content", part["text"]
            elif part.get("type") == "thinking":
                inner = part.get("thinking") or ""
                if not isinstance(inner, str):
                    inner = "".join(piece.get("text", "") for piece in inner)
                if inner:
                    yield "thinking", inner


def _add_call(calls: List[Dict[str, Any]], item: Dict[str, Any]) -> None:
    """Tool calls arrive in pieces, matched by position or id. Not every provider sends both."""
    function = item.get("function") or {}
    index, call_id = item.get("index"), item.get("id")
    target = None
    for call in reversed(calls):
        if index is not None and call["index"] == index:
            if not (call_id and call["id"] and call_id != call["id"]):  # a new id: a new call
                target = call
            break
        if index is None and call_id and call["id"] == call_id:
            target = call
            break
    if target is None and index is None and not call_id and not function.get("name") and calls:
        target = calls[-1]
    if target is None:
        target = {"index": index, "id": "", "name": "", "arguments": "", "extra": {}}
        calls.append(target)
    target["id"] = target["id"] or call_id or ""
    target["name"] = target["name"] or function.get("name") or ""
    arguments = function.get("arguments")
    if isinstance(arguments, dict):
        target["arguments"] = arguments
    elif isinstance(arguments, str) and isinstance(target["arguments"], str):
        target["arguments"] += arguments
    _merge(target["extra"], item.get("extra_content"))


def _add_details(details: List[Dict[str, Any]], new: Any) -> None:
    """Join the pieces of OpenRouter's reasoning details."""
    for item in new or []:
        last = details[-1] if details else None
        if (last and item.get("index") is not None
                and (last.get("index"), last.get("type")) == (item.get("index"), item.get("type"))):
            for key, value in item.items():
                if key in ("text", "summary", "data") and isinstance(value, str):
                    last[key] = (last.get(key) or "") + value
                elif value is not None:
                    last[key] = value
        else:
            details.append(dict(item))


def _merge(target: Dict[str, Any], new: Any) -> None:
    if not isinstance(new, dict):
        return
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = value
