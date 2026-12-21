"""
What the agent can do on the web: read a public page, and search if a search service is
set up. Whether a request may be made is decided by the agent's permissions, not here.
"""
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlsplit
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from .transport import Moved, WebError, fetch, parse_address
from .page import page_text, text_lines
from .search import MAX_QUERY_CHARS, MAX_QUERY_WORDS, chosen_service
from .search import search as ask_service

WEB_SEARCH = "web_search"
WEB_FETCH = "web_fetch"
WEB_TOOLS = (WEB_SEARCH, WEB_FETCH)
# A page already read stays at hand, so its next part needs no new request.
KEEP_SECONDS = 900
KEEP_PAGES = 20


@dataclass(frozen=True)
class Page:
    url: str        # where it was read from
    title: str
    lines: List[str]


def site_of(url: str) -> str:
    """The site an address belongs to, which is what "always allow" covers."""
    return parse_address(url).host.removeprefix("www.")


_SEARCH_SITES = re.compile(
    r"(^|\.)(google\.[a-z.]+|bing\.com|duckduckgo\.com|search\.yahoo\.com|yandex\.[a-z]+|"
    r"baidu\.com|search\.brave\.com|startpage\.com|ecosia\.org)$")


def _search_page(url: str) -> bool:
    """Whether an address is a search engine's results, which come back as a block page."""
    parts = urlsplit(url)
    if not _SEARCH_SITES.search((parts.hostname or "").lower()):
        return False
    asked = {key.lower() for key, _ in parse_qsl(parts.query)}
    return "search" in parts.path.lower() or parts.path in ("/s", "/html", "/html/") \
        or bool(asked & {"q", "wd", "text", "p", "query"})

class Web:
    def __init__(self, keys: Callable[[str], Optional[str]] = os.environ.get,
                 fetcher=fetch, searcher=ask_service):
        self.keys = keys
        self.fetcher = fetcher
        self.searcher = searcher
        self._pages: "OrderedDict[Tuple[str, str], Tuple[float, Page]]" = OrderedDict()
        self._lock = threading.Lock()

    def search_service(self):
        return chosen_service(self.keys)

    def tools(self) -> List[str]:
        """The tools that can work now."""
        return [WEB_SEARCH, WEB_FETCH] if self.search_service() else [WEB_FETCH]

    def prepare(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """
        The request exactly as it would be made, for the user to approve. Nothing is sent
        or looked up. Raises WebError.
        """
        if name == WEB_FETCH:
            ready: Dict[str, Any] = {"url": parse_address(arguments["url"]).url}
            if _search_page(ready["url"]):
                raise WebError(
                    "Search engine result pages cannot be read. Use web_search instead."
                    if self.search_service() else
                    "Search engine result pages cannot be read, and no search service is set "
                    "up. Fetch a page whose address you know, or tell the user you cannot "
                    "search the web.")
            if arguments.get("start_line", 1) > 1:
                ready["start_line"] = arguments["start_line"]
            return ready
        query = " ".join(arguments["query"].split())
        if not query:
            raise WebError("The search is empty.")
        if len(query) > MAX_QUERY_CHARS or len(query.split()) > MAX_QUERY_WORDS:
            raise WebError("The search is too long. Use a few words.")
        return {"query": query}

    def search(self, query: str, deep: bool = False) -> Tuple[str, List[Dict[str, str]]]:
        service = self.search_service()
        if not service:
            raise WebError("No search service is set up.")
        key = (self.keys(service.key_env) or "").strip()
        return service.label, self.searcher(service, key, query, *([True] if deep else []))

    def cached(self, session_id: str, url: str) -> Optional[Page]:
        with self._lock:
            kept = self._pages.get((session_id, url))
        return kept[1] if kept and time.monotonic() - kept[0] < KEEP_SECONDS else None

    def read(self, session_id: str, url: str) -> Union[Page, Moved]:
        """The page at an address, from this chat's recent reading or from the web."""
        page = self.cached(session_id, url)
        if page:
            return page
        found = self.fetcher(url)
        if isinstance(found, Moved):
            return found
        if "html" in found.content_type:
            title, lines = page_text(found.text, found.url)
        else:
            title, lines = "", text_lines(found.text)
        if found.cut:
            lines.append("[The page is longer than Latch reads. The rest is missing.]")
        page = Page(found.url, title, lines)
        with self._lock:
            self._pages[(session_id, url)] = (time.monotonic(), page)
            self._pages.move_to_end((session_id, url))
            while len(self._pages) > KEEP_PAGES:
                self._pages.popitem(last=False)
        return page
