"""
Model Context Protocol wire format, shared by the client and the server.

MCP is JSON-RPC 2.0. Over the stdio transport each message is one line of UTF-8 JSON:

    request       {"jsonrpc": "2.0", "id": 1, "method": "...", "params": {...}}
    response      {"jsonrpc": "2.0", "id": 1, "result": {...}}
    error         {"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "..."}}
    notification  {"jsonrpc": "2.0", "method": "...", "params": {...}}    (no id, no reply)

Two protocol "eras" exist and this project speaks both:

    modern  2026-07-28   No handshake. Every request carries the protocol version and
                         client capabilities in params._meta. `server/discover` is optional.
    legacy  <=2025-11-25 `initialize` request, then `notifications/initialized`.

Spec: https://modelcontextprotocol.io/specification
"""
import json
import re
from typing import Any, Dict, Optional

MODERN_VERSION = "2026-07-28"
# Newest first.
LEGACY_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_CAPS = "io.modelcontextprotocol/clientCapabilities"
META_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"

# JSON-RPC error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
# MCP error codes (2026-07-28)
MISSING_CLIENT_CAPABILITY = -32021
UNSUPPORTED_PROTOCOL_VERSION = -32022
# Seeing one of these in reply to server/discover proves the server is modern.
MODERN_ERROR_CODES = {-32020, MISSING_CLIENT_CAPABILITY, UNSUPPORTED_PROTOCOL_VERSION}

TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
MAX_MESSAGE_BYTES = 10 * 1024 * 1024


class McpError(Exception):
    """A JSON-RPC error: sent by a server, or raised while handling a request."""

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(f"MCP error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


def encode(message: Dict[str, Any]) -> bytes:
    """One message, one line. json.dumps escapes newlines inside strings."""
    return (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def decode(line: bytes) -> Any:
    try:
        return json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise McpError(PARSE_ERROR, f"Parse error: {exc}") from exc


def request(request_id: Any, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    message: Dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def notification(method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    message: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        message["params"] = params
    return message


def result_response(request_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def error_response(request_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}
