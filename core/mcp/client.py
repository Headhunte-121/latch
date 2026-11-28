"""
MCP client for the stdio transport, built from the spec.

The client starts the server as a child process, writes requests to its stdin and
reads replies from its stdout. A reader thread matches each reply to the waiting
request by JSON-RPC id.
"""
import itertools
import os
import shutil
import subprocess
import threading
from collections import deque
from typing import Any, Dict, List, Optional

from . import protocol as p

CLIENT_INFO = {"name": "latch", "version": "0.1.0"}

# A server is third-party code: give it only what it needs to run, not every secret
# in our environment. Anything else must be listed under "env" in the config.
_INHERITED_ENV = (
    "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP",
    "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
    "PROGRAMDATA", "PROGRAMFILES", "LANG", "LC_ALL", "TERM", "SHELL", "USER", "USERNAME",
)
_CMD_METACHARACTERS = set('&|<>^%!"\r\n')


class McpConnectionError(Exception):
    """The server could not be started, or the connection was lost."""


class McpTimeoutError(McpConnectionError):
    """No reply arrived in time. Local error: it has no JSON-RPC code."""


class _Pending:
    def __init__(self):
        self.done = threading.Event()
        self.message: Optional[Dict[str, Any]] = None


class StdioMcpClient:
    def __init__(self, command: str, args: Optional[List[str]] = None,
                 env: Optional[Dict[str, str]] = None, cwd: Optional[str] = None,
                 timeout: float = 30.0, probe_timeout: float = 10.0):
        self.command = command
        self.args = list(args or [])
        self.env = dict(env or {})
        self.cwd = cwd
        self.timeout = timeout
        self.probe_timeout = probe_timeout

        self.protocol_version: Optional[str] = None
        self.era: Optional[str] = None  # "modern" | "legacy"
        self.server_info: Dict[str, Any] = {}
        self.instructions: str = ""
        self.tools_changed = False
        self.stderr_tail: deque = deque(maxlen=50)

        self._process: Optional[subprocess.Popen] = None
        self._ids = itertools.count(1)
        self._pending: Dict[int, _Pending] = {}
        self._pending_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._closed = threading.Event()

    # ------------------------------------------------------------------ lifecycle
    @property
    def is_alive(self) -> bool:
        return (self._process is not None and self._process.poll() is None
                and not self._closed.is_set())

    def connect(self) -> None:
        """Start the server process and work out which protocol era it speaks."""
        executable = shutil.which(self.command)
        if not executable:
            raise McpConnectionError(f"Command not found: {self.command}")
        # Windows runs .cmd/.bat (e.g. npx) through cmd.exe, which re-parses arguments.
        if executable.lower().endswith((".cmd", ".bat")):
            if any(_CMD_METACHARACTERS & set(arg) for arg in self.args):
                raise McpConnectionError("Unsafe characters in arguments for a .cmd/.bat server")

        environment = {k: os.environ[k] for k in _INHERITED_ENV if k in os.environ}
        environment.update(self.env)
        try:
            self._process = subprocess.Popen(
                [executable, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=environment,
                cwd=self.cwd,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise McpConnectionError(f"Could not start server: {exc}") from exc

        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        try:
            self._negotiate()
        except Exception:
            self.close()
            raise

    def _negotiate(self) -> None:
        """
        Probe with server/discover. A result, or a modern error code, means a modern
        server. Any other error, or silence, means a legacy one: fall back to initialize.
        """
        try:
            self.era, self.protocol_version = "modern", p.MODERN_VERSION
            result = self.request("server/discover", timeout=self.probe_timeout)
        except p.McpError as exc:
            if exc.code in p.MODERN_ERROR_CODES:
                raise McpConnectionError(f"Server rejected protocol {p.MODERN_VERSION}: {exc.message}")
        except McpTimeoutError:
            pass
        else:
            versions = result.get("supportedVersions") or []
            if p.MODERN_VERSION not in versions:
                raise McpConnectionError(f"No common protocol version. Server supports: {versions}")
            meta = result.get("_meta") or {}
            self.server_info = meta.get(p.META_SERVER_INFO) or {}
            self.instructions = str(result.get("instructions") or "")
            return

        self.era, self.protocol_version = "legacy", None
        try:
            result = self.request("initialize", {
                "protocolVersion": p.LEGACY_VERSIONS[0],
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            })
        except p.McpError as exc:
            raise McpConnectionError(f"initialize failed: {exc.message}") from exc
        version = result.get("protocolVersion")
        if version not in p.LEGACY_VERSIONS:
            raise McpConnectionError(f"Unsupported protocol version from server: {version}")
        self.protocol_version = version
        self.server_info = result.get("serverInfo") or {}
        self.instructions = str(result.get("instructions") or "")
        self._send(p.notification("notifications/initialized"))

    def close(self) -> None:
        """Spec shutdown order: close stdin, wait, then force the process to end."""
        process = self._process
        if process is None:
            return
        self._closed.set()
        try:
            process.stdin.close()
        except OSError:
            pass
        for stop in (None, process.terminate, process.kill):
            if stop:
                stop()
            try:
                process.wait(timeout=2)
                break
            except subprocess.TimeoutExpired:
                continue
        self._fail_pending()

    # ------------------------------------------------------------------ messaging
    def request(self, method: str, params: Optional[Dict[str, Any]] = None,
                timeout: Optional[float] = None) -> Dict[str, Any]:
        """Send a request and block until its reply arrives."""
        params = dict(params or {})
        if self.era == "modern":
            params["_meta"] = {
                p.META_VERSION: self.protocol_version,
                p.META_CLIENT_CAPS: {},
                p.META_CLIENT_INFO: CLIENT_INFO,
            }

        request_id = next(self._ids)
        pending = _Pending()
        with self._pending_lock:
            self._pending[request_id] = pending
        try:
            self._send(p.request(request_id, method, params))
            wait = timeout if timeout is not None else self.timeout
            if not pending.done.wait(wait):
                if method not in ("initialize", "server/discover"):
                    self._send(p.notification(
                        "notifications/cancelled", {"requestId": request_id, "reason": "timeout"}))
                raise McpTimeoutError(f"'{method}' timed out after {wait}s")
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)

        message = pending.message
        if message is None:
            detail = self.stderr_tail[-1] if self.stderr_tail else "no error output"
            raise McpConnectionError(f"Server closed the connection ({detail})")
        if "error" in message:
            error = message["error"] if isinstance(message["error"], dict) else {}
            raise p.McpError(error.get("code", p.INTERNAL_ERROR),
                             str(error.get("message", "Unknown error")), error.get("data"))
        result = message.get("result")
        if not isinstance(result, dict):
            raise p.McpError(p.INTERNAL_ERROR, "Server sent a reply without a result object")
        return result

    def _send(self, message: Dict[str, Any]) -> None:
        if not self.is_alive:
            raise McpConnectionError("Server is not running")
        try:
            with self._write_lock:
                self._process.stdin.write(p.encode(message))
                self._process.stdin.flush()
        except (OSError, ValueError) as exc:
            raise McpConnectionError(f"Could not write to server: {exc}") from exc

    def _read_stdout(self) -> None:
        stream = self._process.stdout
        try:
            while True:
                line = stream.readline(p.MAX_MESSAGE_BYTES + 1)
                if not line or len(line) > p.MAX_MESSAGE_BYTES:
                    break
                try:
                    self._on_message(p.decode(line))
                except p.McpError:
                    self.stderr_tail.append("server wrote a non-JSON line to stdout")
                except McpConnectionError:
                    break
        except (OSError, ValueError):
            pass
        finally:
            self._closed.set()
            self._fail_pending()

    def _on_message(self, message: Any) -> None:
        if not isinstance(message, dict):
            return
        method = message.get("method")
        if method is None:  # a reply to one of our requests
            request_id = message.get("id")
            if not isinstance(request_id, int):
                return
            with self._pending_lock:
                pending = self._pending.get(request_id)
            if pending:  # late replies to cancelled requests are ignored
                pending.message = message
                pending.done.set()
        elif "id" in message:  # legacy servers may send requests to the client
            if method == "ping":
                self._send(p.result_response(message["id"], {}))
            else:
                self._send(p.error_response(message["id"], p.METHOD_NOT_FOUND, "Not supported"))
        elif method == "notifications/tools/list_changed":
            self.tools_changed = True

    def _fail_pending(self) -> None:
        with self._pending_lock:
            waiting = list(self._pending.values())
        for pending in waiting:
            pending.done.set()

    def _read_stderr(self) -> None:
        # Must be drained, or a chatty server blocks once the pipe buffer fills.
        try:
            for line in iter(lambda: self._process.stderr.readline(4096), b""):
                self.stderr_tail.append(line.decode("utf-8", errors="replace").rstrip())
        except (OSError, ValueError):
            pass

    # ------------------------------------------------------------------ tools
    def list_tools(self, max_pages: int = 20) -> List[Dict[str, Any]]:
        """Fetch every page of tools/list, dropping malformed definitions."""
        tools: Dict[str, Dict[str, Any]] = {}
        cursor = None
        for _ in range(max_pages):
            result = self.request("tools/list", {"cursor": cursor} if cursor else None)
            for tool in result.get("tools") or []:
                if (isinstance(tool, dict) and isinstance(tool.get("name"), str)
                        and p.TOOL_NAME_RE.match(tool["name"])
                        and isinstance(tool.get("inputSchema"), dict)):
                    tools[tool["name"]] = tool
            cursor = result.get("nextCursor")
            if cursor is None:
                break
        self.tools_changed = False
        return list(tools.values())

    def call_tool(self, name: str, arguments: Dict[str, Any],
                  timeout: Optional[float] = None) -> Dict[str, Any]:
        result = self.request("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        # Absent resultType means "complete" (older servers).
        result_type = result.get("resultType", "complete")
        if result_type != "complete":
            raise p.McpError(p.INTERNAL_ERROR, f"Unsupported result type: {result_type}")
        return result
