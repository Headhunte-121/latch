"""
A minimal MCP server (tools only, stdio transport), built from the spec.

    server = McpServer("demo", "1.0.0")

    @server.tool("add", "Add two numbers.", {
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    })
    def add(a, b):
        return str(a + b)

    server.serve_stdio()
"""
import sys
import traceback
from typing import Any, Callable, Dict, Optional

from . import protocol as p

_JSON_TYPES = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}


def check_arguments(schema: Dict[str, Any], arguments: Dict[str, Any]) -> Optional[str]:
    """
    Validate the subset of JSON Schema used here: required, top-level types,
    additionalProperties=false. Returns an error message, or None if valid.
    """
    properties = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in arguments:
            return f"Missing required argument: {key}"
    for key, value in arguments.items():
        if key not in properties:
            if schema.get("additionalProperties") is False:
                return f"Unexpected argument: {key}"
            continue
        expected = properties[key].get("type")
        allowed = _JSON_TYPES.get(expected)
        if not allowed:
            continue
        # bool is a subclass of int in Python, but not an integer in JSON
        if not isinstance(value, allowed) or (isinstance(value, bool) and expected != "boolean"):
            return f"Argument '{key}' must be of type {expected}"
    return None


class McpServer:
    def __init__(self, name: str, version: str, instructions: str = ""):
        self.info = {"name": name, "version": version}
        self.instructions = instructions
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._handlers: Dict[str, Callable[..., str]] = {}
        self._legacy_session = False  # set once a client sends `initialize`

    def tool(self, name: str, description: str, input_schema: Dict[str, Any],
             annotations: Optional[Dict[str, Any]] = None):
        """Decorator registering a function as a tool. It must return a string."""
        if not p.TOOL_NAME_RE.match(name):
            raise ValueError(f"Invalid tool name: {name!r}")

        def register(func: Callable[..., str]) -> Callable[..., str]:
            definition = {"name": name, "description": description, "inputSchema": input_schema}
            if annotations:
                definition["annotations"] = annotations
            self._tools[name] = definition
            self._handlers[name] = func
            return func

        return register

    # ------------------------------------------------------------------ dispatch
    def handle(self, message: Any) -> Optional[Dict[str, Any]]:
        """Process one decoded message. Returns the reply, or None if none is due."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return p.error_response(None, p.INVALID_REQUEST, "Invalid request")

        method = message.get("method")
        if "id" not in message:
            return None  # notification (initialized, cancelled, ...): never answered
        request_id = message["id"]
        if method is None:
            return None  # a response; this server never sends requests
        if not isinstance(method, str) or isinstance(request_id, bool) \
                or not isinstance(request_id, (str, int)):
            return p.error_response(None, p.INVALID_REQUEST, "Invalid request")

        params = message.get("params", {})
        try:
            if not isinstance(params, dict):
                raise p.McpError(p.INVALID_PARAMS, "params must be an object")
            return p.result_response(request_id, self._dispatch(method, params))
        except p.McpError as exc:
            return p.error_response(request_id, exc.code, exc.message, exc.data)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            return p.error_response(request_id, p.INTERNAL_ERROR, "Internal error")

    def _dispatch(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if method == "initialize":
            return self._initialize(params)

        meta = params.get("_meta")
        modern = isinstance(meta, dict) and p.META_VERSION in meta

        if modern:
            self._check_modern_meta(meta)
        elif not self._legacy_session:
            raise p.McpError(p.INVALID_PARAMS, f"Missing _meta.{p.META_VERSION}")

        if method == "server/discover" and modern:
            result = {
                "supportedVersions": [p.MODERN_VERSION],
                "capabilities": {"tools": {}},
                "_meta": {p.META_SERVER_INFO: self.info},
            }
            if self.instructions:
                result["instructions"] = self.instructions
            return self._cacheable(result, modern)
        if method == "ping" and not modern:
            return {}
        if method == "tools/list":
            tools = [self._tools[name] for name in sorted(self._tools)]
            return self._cacheable({"tools": tools}, modern)
        if method == "tools/call":
            result = self._call_tool(params)
            if modern:
                result["resultType"] = "complete"
            return result
        raise p.McpError(p.METHOD_NOT_FOUND, f"Method not found: {method}")

    def _initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self._legacy_session = True
        requested = params.get("protocolVersion")
        # Spec: echo the version if supported, otherwise offer one we do support.
        version = requested if requested in p.LEGACY_VERSIONS else p.LEGACY_VERSIONS[0]
        result = {"protocolVersion": version, "capabilities": {"tools": {}}, "serverInfo": self.info}
        if self.instructions:
            result["instructions"] = self.instructions
        return result

    @staticmethod
    def _check_modern_meta(meta: Dict[str, Any]) -> None:
        if not isinstance(meta.get(p.META_CLIENT_CAPS), dict):
            raise p.McpError(p.INVALID_PARAMS, f"Missing _meta.{p.META_CLIENT_CAPS}")
        if meta[p.META_VERSION] != p.MODERN_VERSION:
            raise p.McpError(
                p.UNSUPPORTED_PROTOCOL_VERSION,
                "Unsupported protocol version",
                {"supported": [p.MODERN_VERSION], "requested": meta[p.META_VERSION]},
            )

    @staticmethod
    def _cacheable(result: Dict[str, Any], modern: bool) -> Dict[str, Any]:
        if modern:
            result.update({"resultType": "complete", "ttlMs": 60_000, "cacheScope": "private"})
        return result

    def _call_tool(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or name not in self._tools:
            # Protocol error: the request itself is wrong.
            raise p.McpError(p.INVALID_PARAMS, f"Unknown tool: {name}")
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            raise p.McpError(p.INVALID_PARAMS, "arguments must be an object")

        # Execution errors are returned as results so the model can read them and retry.
        problem = check_arguments(self._tools[name]["inputSchema"], arguments)
        if problem:
            return self._text(problem, is_error=True)
        try:
            return self._text(str(self._handlers[name](**arguments)))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            return self._text(f"{type(exc).__name__}: {exc}", is_error=True)

    @staticmethod
    def _text(text: str, is_error: bool = False) -> Dict[str, Any]:
        return {"content": [{"type": "text", "text": text}], "isError": is_error}

    # ------------------------------------------------------------------ transport
    def serve_stdio(self, stdin=None, stdout=None) -> None:
        """Read one message per line until stdin closes (the shutdown signal)."""
        stdin = stdin or sys.stdin.buffer
        stdout = stdout or sys.stdout.buffer
        # stdout carries protocol messages only: send stray print() calls to stderr.
        real_stdout, sys.stdout = sys.stdout, sys.stderr
        try:
            while True:
                line = stdin.readline(p.MAX_MESSAGE_BYTES + 1)
                if not line:
                    break
                if len(line) > p.MAX_MESSAGE_BYTES:
                    break  # cannot resynchronise reliably; stop
                if not line.strip():
                    continue
                try:
                    reply = self.handle(p.decode(line))
                except p.McpError as exc:
                    reply = p.error_response(None, exc.code, exc.message)
                if reply is not None:
                    stdout.write(p.encode(reply))
                    stdout.flush()
        finally:
            sys.stdout = real_stdout
