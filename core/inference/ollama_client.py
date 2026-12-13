"""
Ollama /api/chat client: streaming, native tool calling, explicit context size.
"""
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional

try:
    from config import SYSTEM_PROMPT
except ImportError:
    from ...config import SYSTEM_PROMPT

from .base import STREAM_ERRORS, ModelError, prefer_ipv4

DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_API_URL = "http://127.0.0.1:11434/api/chat"
# Ollama defaults to 4k on GPUs under 24 GB and silently drops what does not fit.
DEFAULT_NUM_CTX = 8192
# Some model files default to chat settings (Qwen: temperature 1, presence_penalty 1.5)
# that make a model drift when it should copy code and numbers exactly.
DEFAULT_TEMPERATURE = 0.3


class OllamaClient:
    """HTTP client communicating with local Ollama daemon."""

    provider = "ollama"
    label = "Ollama"
    ready = True

    def __init__(self, api_url: str = DEFAULT_API_URL, model: str = DEFAULT_MODEL, timeout: int = 300,
                 num_ctx: int = DEFAULT_NUM_CTX, think: bool = False, keep_alive: str = "5m",
                 temperature: float = DEFAULT_TEMPERATURE):
        self.api_url = prefer_ipv4(api_url)
        self.model = model
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.think = think
        self.keep_alive = keep_alive
        self.temperature = temperature

    @classmethod
    def from_env(cls) -> "OllamaClient":
        """Settings from LATCH_* environment variables."""
        base = os.environ.get("LATCH_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        try:
            num_ctx = max(2048, int(os.environ.get("LATCH_NUM_CTX", DEFAULT_NUM_CTX)))
        except ValueError:
            num_ctx = DEFAULT_NUM_CTX
        try:
            temperature = float(os.environ.get("LATCH_TEMPERATURE", DEFAULT_TEMPERATURE))
        except ValueError:
            temperature = DEFAULT_TEMPERATURE
        # With a cloud LATCH_PROVIDER, LATCH_MODEL names that provider's model.
        local = os.environ.get("LATCH_PROVIDER", "").strip().lower() in ("", "ollama")
        return cls(
            temperature=temperature,
            api_url=f"{base}/api/chat",
            model=(os.environ.get("LATCH_MODEL") if local else None) or DEFAULT_MODEL,
            num_ctx=num_ctx,
            think=os.environ.get("LATCH_THINK", "").strip().lower() in ("1", "true", "on", "yes"),
            keep_alive=os.environ.get("LATCH_KEEP_ALIVE", "5m"),
        )

    def installed_models(self, timeout: float = 2) -> Optional[List[str]]:
        """Names of installed models, or None if Ollama cannot be reached."""
        url = self.api_url.rsplit("/", 1)[0] + "/tags"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return [m.get("name") for m in json.load(resp).get("models", [])]
        except Exception:
            return None

    def can_see(self, timeout: float = 3) -> Optional[bool]:
        """Whether the model takes images, or None if Ollama does not say."""
        request = urllib.request.Request(
            self.api_url.rsplit("/", 1)[0] + "/show",
            data=json.dumps({"model": self.model}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                abilities = json.load(response).get("capabilities")
        except Exception:
            return None
        return "vision" in abilities if isinstance(abilities, list) else None

    def is_available(self) -> bool:
        """Check if local Ollama daemon is reachable."""
        return self.installed_models(timeout=3) is not None

    def stream_chat(self, messages: List[Dict[str, Any]],
                    tools: Optional[List[Dict[str, Any]]] = None) -> Iterator[Dict[str, Any]]:
        """
        Yield {"type": "thinking"|"content", "text": ...} as the reply arrives, then one
        {"type": "done", "content", "thinking", "tool_calls", "stats"}.
        Closing the generator closes the connection, which stops generation.
        """
        req = self._request(self._payload(messages, tools))

        content: List[str] = []
        thinking: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for line in resp:
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise ModelError(f"Ollama: {chunk['error']}", transient=True)
                    message = chunk.get("message") or {}
                    for kind, parts in (("thinking", thinking), ("content", content)):
                        if message.get(kind):
                            parts.append(message[kind])
                            yield {"type": kind, "text": message[kind]}
                    for call in message.get("tool_calls") or []:
                        normalized = _normalize_call(call)
                        if normalized:
                            tool_calls.append(normalized)
                    if chunk.get("done"):
                        yield {
                            "type": "done",
                            "content": "".join(content),
                            "thinking": "".join(thinking),
                            "tool_calls": tool_calls,
                            "stats": {
                                "prompt_tokens": chunk.get("prompt_eval_count"),
                                "reply_tokens": chunk.get("eval_count"),
                                "done_reason": chunk.get("done_reason"),
                                "num_ctx": self.num_ctx,
                                # Reading the prompt is fast when Ollama can reuse the
                                # start of the previous one; these show whether it did.
                                "prompt_seconds": _seconds(chunk.get("prompt_eval_duration")),
                                "reply_seconds": _seconds(chunk.get("eval_duration")),
                                "load_seconds": _seconds(chunk.get("load_duration")),
                            },
                        }
                        return
        except urllib.error.HTTPError as exc:
            # 500s include a crashed model runner, which Ollama restarts on the next request.
            raise ModelError(_http_error_message(exc), transient=exc.code >= 500,
                             status=exc.code) from exc
        except urllib.error.URLError as exc:
            raise ModelError(f"Cannot reach Ollama. Is it running? ({exc.reason})",
                             unavailable=True) from exc
        except STREAM_ERRORS as exc:
            raise ModelError(f"The model connection failed: {exc}", transient=True) from exc
        raise ModelError("The model stopped before finishing its reply.", transient=True)

    def _payload(self, messages: List[Dict[str, Any]],
                 tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
        # A request that differs in num_ctx makes Ollama load the model again, and one that
        # starts differently cannot reuse what Ollama read last time: keep both steady.
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [_for_ollama(message) for message in messages],
            "stream": True,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": {"num_ctx": self.num_ctx, "temperature": self.temperature,
                        "presence_penalty": 0},
        }
        if tools:
            payload["tools"] = tools
        return payload

    def _request(self, payload: Dict[str, Any]) -> urllib.request.Request:
        return urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "Latch/0.2"},
            method="POST",
        )

    def prepare(self, messages: List[Dict[str, Any]],
                tools: Optional[List[Dict[str, Any]]] = None) -> None:
        """
        Load the model and have it read a prompt now, writing a single token. Ollama keeps
        what it read, so a request that starts the same way soon after begins at once.
        Raises ModelError.
        """
        payload = self._payload(messages, tools)
        payload["stream"] = False
        payload["options"]["num_predict"] = 1
        try:
            with urllib.request.urlopen(self._request(payload), timeout=self.timeout) as resp:
                resp.read()
        except urllib.error.HTTPError as exc:
            raise ModelError(_http_error_message(exc), status=exc.code) from exc
        except urllib.error.URLError as exc:
            raise ModelError(f"Cannot reach Ollama. Is it running? ({exc.reason})",
                             unavailable=True) from exc
        except STREAM_ERRORS as exc:
            raise ModelError(f"The model connection failed: {exc}") from exc

    def generate(self, user_prompt: str, system_prompt: Optional[str] = None) -> str:
        """Single prompt, whole reply. Used by the task engine; errors come back as text."""
        messages = [
            {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            for event in self.stream_chat(messages):
                if event["type"] == "done":
                    return event["content"]
        except ModelError as exc:
            return f"[Inference error: {exc}]"
        return ""


def _for_ollama(message: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the ids and notes that only cloud providers use."""
    clean = {key: message[key] for key in ("role", "content", "tool_name") if key in message}
    if message.get("tool_calls"):
        clean["tool_calls"] = [{"function": call["function"]} for call in message["tool_calls"]]
    images = [image["data"] for image in message.get("images") or [] if image.get("data")]
    if images:
        clean["images"] = images
    return clean


def _seconds(nanoseconds: Any) -> Optional[float]:
    return round(nanoseconds / 1e9, 3) if isinstance(nanoseconds, (int, float)) else None


def _normalize_call(call: Any) -> Optional[Dict[str, Any]]:
    """Reduce a tool call to {"name", "arguments"}."""
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        return None
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass  # left as text; argument validation reports it to the model
    return {"name": function["name"], "arguments": arguments}


def _http_error_message(exc: urllib.error.HTTPError) -> str:
    try:
        detail = json.loads(exc.read().decode("utf-8")).get("error")
    except Exception:
        detail = None
    return f"Ollama error {exc.code}: {detail or exc.reason}"


# Global singleton client
_default_client = OllamaClient.from_env()


def generate_response(user_prompt: str, system_prompt: Optional[str] = None) -> str:
    """Wrapper function preserving legacy model_adapter interface."""
    return _default_client.generate(user_prompt, system_prompt)


def extract_json_payload(text: str) -> Optional[Dict[str, Any]]:
    """Extract first valid JSON object from model output with balanced braces."""
    if not text:
        return None

    # First check code blocks
    code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if code_block_match:
        try:
            return json.loads(code_block_match.group(1))
        except Exception:
            pass

    # Balanced brace scan
    start_idx = text.find("{")
    while start_idx != -1:
        depth = 0
        for i in range(start_idx, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start_idx : i + 1]
                    try:
                        return json.loads(candidate)
                    except Exception:
                        break
        start_idx = text.find("{", start_idx + 1)

    return None
