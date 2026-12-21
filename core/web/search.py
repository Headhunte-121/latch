"""
Web search through a service whose key you provide. The search text is sent to that
service. Keys come from the environment or Latch's key file, as for cloud models.
"""
import html
import json
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional
from urllib.parse import urlencode

from core.inference.base import STREAM_ERRORS, ModelError, key_problem, request_stream

from .transport import WebError

MAX_RESULTS = 8
MAX_QUERY_CHARS = 400
MAX_QUERY_WORDS = 75   # Brave's limit, applied to all
MAX_SNIPPET = 400
MAX_REPLY_BYTES = 2_000_000
TIMEOUT = 20


@dataclass(frozen=True)
class Service:
    id: str
    label: str
    key_env: str


# In the order they are tried when more than one key is set.
SERVICES = (
    Service("ollama", "Ollama web search", "OLLAMA_API_KEY"),
    Service("tavily", "Tavily", "TAVILY_API_KEY"),
    Service("brave", "Brave Search", "BRAVE_SEARCH_API_KEY"),
)


def chosen_service(keys: Callable[[str], Optional[str]]) -> Optional[Service]:
    """The service to use: LATCH_SEARCH if it names one, else the first with a key."""
    wanted = (keys("LATCH_SEARCH") or "").strip().lower()
    for service in SERVICES:
        if (not wanted or service.id == wanted) and (keys(service.key_env) or "").strip():
            return service
    return None


def _request(service: Service, key: str, query: str, deep: bool = False):
    if service.id == "brave":
        wanted = urlencode({"q": query, "count": MAX_RESULTS, "text_decorations": "false"})
        return (f"https://api.search.brave.com/res/v1/web/search?{wanted}",
                {"X-Subscription-Token": key, "Accept": "application/json"}, None)
    url = ("https://ollama.com/api/web_search" if service.id == "ollama"
           else "https://api.tavily.com/search")
    wanted = {"query": query, "max_results": MAX_RESULTS}
    if service.id == "tavily" and deep:  # more sources and better passages, at 2 credits instead of 1
        wanted["search_depth"] = "advanced"
    return (url, {"Authorization": f"Bearer {key}"}, wanted)


def _plain(value, length: int) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", value if isinstance(value, str) else ""))
    text = " ".join(text.split())
    return text if len(text) <= length else text[:length] + "…"


def search(service: Service, key: str, query: str, deep: bool = False) -> List[Dict[str, str]]:
    """Results as {title, url, text}. Raises WebError."""
    problem = key_problem(key, service.key_env)
    if problem:
        raise WebError(problem)
    url, headers, payload = _request(service, key, query, deep)
    try:
        with request_stream(url, headers, payload, TIMEOUT, service.label, key) as response:
            data = json.loads(response.read(MAX_REPLY_BYTES))
    except ModelError as exc:  # the shared request code: its messages never hold the key
        raise WebError(str(exc)) from None
    except STREAM_ERRORS:
        raise WebError(f"{service.label} sent a reply Latch could not read.") from None
    if service.id == "brave":
        items, field = ((data.get("web") or {}) if isinstance(data, dict) else {}), "description"
    else:
        items, field = (data if isinstance(data, dict) else {}), "content"
    found = []
    for item in (items.get("results") or [])[:MAX_RESULTS]:
        if isinstance(item, dict) and str(item.get("url", "")).startswith(("http://", "https://")):
            found.append({"title": _plain(item.get("title"), 200),
                          "url": "".join(str(item["url"]).split())[:500],
                          "text": _plain(item.get(field), MAX_SNIPPET)})
    return found
