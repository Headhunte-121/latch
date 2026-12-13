"""
What every model client shares: the error type and the HTTP plumbing.

A client has `provider`, `model`, `num_ctx`, `ready` and `stream_chat(messages, tools)`.
`stream_chat` yields {"type": "thinking"|"content", "text"} as the reply arrives, then one
{"type": "done", "content", "thinking", "tool_calls", "stats"}, plus "provider_data" when
the provider needs something sent back with the next request.
"""
import hashlib
import http.client
import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

USER_AGENT = "Latch/0.3"
# Errors that can end a connection part way through a reply.
STREAM_ERRORS = (OSError, ValueError, http.client.HTTPException)


class ModelError(Exception):
    """
    The model could not produce a reply.

    transient     one immediate retry is worthwhile
    rate_limited  the provider refused because of a request, token or spending limit
    retry_after   seconds the provider asked us to wait, if it said
    unavailable   the service could not be reached at all
    status        the HTTP status, when there was one
    """

    def __init__(self, message: str, transient: bool = False, rate_limited: bool = False,
                 retry_after: Optional[float] = None, unavailable: bool = False,
                 status: Optional[int] = None):
        super().__init__(message)
        self.transient = transient
        self.rate_limited = rate_limited
        self.retry_after = retry_after
        self.unavailable = unavailable
        self.status = status

    @property
    def worth_a_fallback(self) -> bool:
        """True when another model might succeed where this one cannot right now."""
        return self.transient or self.rate_limited or self.unavailable


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    # Following a redirect would send the API key on to wherever it points.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_opener = urllib.request.build_opener(_NoRedirects)


def prefer_ipv4(url: str) -> str:
    """
    The address with "localhost" written as 127.0.0.1. Windows tries IPv6 first for
    localhost, and when the server listens only on IPv4, as Ollama does by default, every
    connection waits about two seconds before it falls back.
    """
    try:
        parts = urlsplit(url)
        if parts.hostname != "localhost":
            return url
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return url
    user = parts.netloc.rpartition("@")[0]
    return urlunsplit(parts._replace(netloc=(f"{user}@" if user else "") + "127.0.0.1" + port))


def key_problem(key: str, key_env: str) -> Optional[str]:
    """Why a key cannot be sent. The message never repeats the key."""
    if not key:
        return f"No API key. Set {key_env} or add it to Latch's key file, then try again."
    if not re.fullmatch(r"[!-~]+", key):
        return f"The value of {key_env} contains spaces or unusual characters. Check it."
    return None


def request_stream(url: str, headers: Dict[str, str], payload: Optional[Dict[str, Any]],
                   timeout: float, label: str, secret: str = ""):
    """Open a request (POST with a payload, else GET). Failures become ModelError."""
    request = urllib.request.Request(
        url,
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json", **headers},
        method="GET" if payload is None else "POST",
    )
    try:
        return _opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except STREAM_ERRORS:
            body = b""
        raise http_error(label, exc.code, body, exc.headers, secret) from None
    except urllib.error.URLError as exc:
        raise ModelError(f"Cannot reach {label}. ({redact(str(exc.reason), secret)})",
                         unavailable=True) from None
    except STREAM_ERRORS as exc:
        raise ModelError(f"The connection to {label} failed: {redact(str(exc), secret)}",
                         transient=True, unavailable=True) from None


def sse_data(response) -> Iterator[str]:
    """The payload of each `data:` line of a server-sent event stream."""
    for raw in response:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if line.startswith("data:"):
            yield line[5:].strip()


def redact(text: str, secret: str) -> str:
    return text.replace(secret, "[key]") if secret else text


def error_fields(data: Any) -> Tuple[str, str]:
    """(message, error codes) from the shapes providers use for errors."""
    if isinstance(data, list):
        data = data[0] if data else {}
    if not isinstance(data, dict):
        return "", ""
    error = data.get("error", data)
    if isinstance(error, str):
        return error, ""
    if not isinstance(error, dict):
        return "", ""
    message = error.get("message") or data.get("message") or data.get("detail") or ""
    codes = " ".join(str(error[key]) for key in ("code", "type", "status") if error.get(key))
    return (message if isinstance(message, str) else json.dumps(message)), codes


def retry_delay(headers: Any, body: str) -> Optional[float]:
    """How long the provider asked us to wait, from a header or the error text."""
    header = headers.get("Retry-After") if headers is not None else None
    if header:
        try:
            return max(0.0, float(header))
        except ValueError:
            pass  # a date: ignore it
    found = re.search(r'"retryDelay"\s*:\s*"([\d.]+)s"', body)
    if found:
        return float(found.group(1))
    found = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?", body)
    if found and any(found.groups()):
        hours, minutes, amount, unit = found.groups()
        seconds = float(amount or 0) / (1000 if unit == "ms" else 1)
        return int(hours or 0) * 3600 + int(minutes or 0) * 60 + seconds
    return None


def http_error(label: str, status: int, body: bytes, headers: Any, secret: str = "") -> ModelError:
    text = body.decode("utf-8", "replace")
    try:
        message, codes = error_fields(json.loads(text))
    except ValueError:
        message, codes = "", ""
    message = redact((message or text or "no details").strip(), secret)[:500]
    said = f"{label} error {status}: {message}"
    if status in (401, 403):
        return ModelError(f"{label} refused the request ({status}). Check the API key and what it "
                          f"is allowed to use. {message}", status=status)
    if status == 429 or status == 402:
        spent = re.search(r"insufficient_quota|spend.?limit|billing|balance|credits",
                          f"{codes} {message}", re.IGNORECASE)
        wait = None if spent or status == 402 else retry_delay(headers, redact(text, secret))
        return ModelError(f"{label} says a limit was reached. {message}", rate_limited=True,
                          retry_after=wait, status=status)
    if status == 413:
        return ModelError(f"{label} says the request is too large for your limits. Choose a smaller "
                          f"context size in Settings. {message}", rate_limited=True, status=status)
    return ModelError(said, transient=status >= 500 or status == 408, status=status)


def stream_error(label: str, error: Any, secret: str = "") -> ModelError:
    """An error reported inside a reply stream."""
    message, codes = error_fields({"error": error})
    message = redact(message or "no details", secret)[:500]
    hint = f"{codes} {message}".lower()
    limited = bool(re.search(r"rate.?limit|429|quota|resource_exhausted", hint))
    return ModelError(f"{label}: {message}", rate_limited=limited, transient=not limited)


def parse_arguments(text: str) -> Any:
    """Tool arguments as an object. Bad JSON stays text, for the tool to report."""
    if not text.strip():
        return {}
    try:
        return json.loads(text)
    except ValueError:
        return text


_PLAIN_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class ToolNames:
    """Cloud providers accept only short, plain function names: map to those and back."""

    def __init__(self, tools: Optional[List[Dict[str, Any]]]):
        names = (tool.get("function", {}).get("name") for tool in tools or [])
        self._originals = {self.wire(name): name for name in names if name}

    @staticmethod
    def wire(name: str) -> str:
        if _PLAIN_NAME.fullmatch(name):
            return name
        digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
        return f"{re.sub(r'[^A-Za-z0-9_-]', '_', name)[:55]}_{digest}"

    def original(self, wire: str) -> str:
        return self._originals.get(wire, wire)


NON_CHAT_MODEL = re.compile(
    r"embed|tts|whisper|audio|image|moderation|rerank|dall|sora|veo|imagen|transcri|realtime|"
    r"speech|guard|ocr|lyria|robotics", re.IGNORECASE)


def model_names(data: Any) -> List[str]:
    """Chat model names from a provider's model list."""
    items = data.get("data") or data.get("models") or [] if isinstance(data, dict) else []
    names = set()
    for item in items:
        name = (item.get("id") or item.get("name")) if isinstance(item, dict) else None
        if isinstance(name, str) and not NON_CHAT_MODEL.search(name):
            names.add(name[len("models/"):] if name.startswith("models/") else name)
    return sorted(names)
