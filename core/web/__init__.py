"""Reading the web: public pages fetched safely, and searches through a service you choose."""
from .access import WEB_FETCH, WEB_SEARCH, WEB_TOOLS, Page, Web, site_of
from .transport import Fetched, Moved, WebError, fetch, is_public, parse_address
from .search import SERVICES

__all__ = [
    "WEB_FETCH", "WEB_SEARCH", "WEB_TOOLS", "Page", "Web", "site_of", "Fetched", "Moved",
    "WebError", "fetch", "is_public", "parse_address", "SERVICES",
]
