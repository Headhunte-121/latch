"""
The "host" side of MCP: reads mcp_servers.json, runs one client per server, and
presents all their tools under unique names ("<server>__<tool>").

Security rules enforced here:
- Servers come only from the local config file. No HTTP endpoint can add a command.
- A tool runs without asking only if the user listed it under "autoApprove".
  Tool annotations such as readOnlyHint come from the server and are not trusted.
"""
import json
import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import protocol as p
from .client import McpConnectionError, StdioMcpClient

SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9-]{1,32}$")
SEPARATOR = "__"
MAX_LIVE_CLIENTS = 8
MAX_RESULT_CHARS = 20_000
RETRY_AFTER_SECONDS = 30


@dataclass
class ServerConfig:
    name: str
    command: str
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    auto_approve: List[str] = field(default_factory=list)
    timeout: float = 30.0

    @property
    def needs_workspace(self) -> bool:
        return any("${workspace}" in value for value in [*self.args, *self.env.values()])


@dataclass
class ManagedTool:
    qualified_name: str
    server: str
    name: str
    description: str
    input_schema: Dict[str, Any]
    auto_approve: bool
    is_deferred: bool


def _string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def load_config(path: Path) -> Tuple[Dict[str, ServerConfig], List[str]]:
    """Parse the config file. A bad entry is reported and skipped, not fatal."""
    if not path.exists():
        return {}, []
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        entries = raw["mcpServers"]
        if not isinstance(entries, dict):
            raise TypeError("'mcpServers' must be an object")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {}, [f"{path.name}: {exc}"]

    servers: Dict[str, ServerConfig] = {}
    errors: List[str] = []
    for name, entry in entries.items():
        if isinstance(entry, dict) and entry.get("disabled") is True:
            continue
        valid = (
            SERVER_NAME_RE.match(name)
            and isinstance(entry, dict)
            and isinstance(entry.get("command"), str)
            and _string_list(entry.get("args", []))
            and _string_list(entry.get("autoApprove", []))
            and isinstance(entry.get("env", {}), dict)
            and all(isinstance(v, str) for v in entry.get("env", {}).values())
            and isinstance(entry.get("timeout", 30), (int, float))
        )
        if not valid:
            errors.append(f"{path.name}: server '{name}' has an invalid name or fields")
            continue
        servers[name] = ServerConfig(
            name=name,
            command=entry["command"],
            args=entry.get("args", []),
            env=entry.get("env", {}),
            auto_approve=entry.get("autoApprove", []),
            timeout=entry.get("timeout", 30),
        )
    return servers, errors


def result_to_text(result: Dict[str, Any]) -> str:
    """Flatten a tools/call result into text for the model."""
    parts = []
    for block in result.get("content") or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        else:
            parts.append(f"[{block.get('type', 'unknown')} content omitted]")
    if not parts and "structuredContent" in result:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    text = "\n".join(parts)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + "\n[... result truncated ...]"
    return text


class McpManager:
    def __init__(self, config_path: Path, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.servers, self.config_errors = load_config(Path(config_path))
        self._clients: "OrderedDict[Tuple[str, str], StdioMcpClient]" = OrderedDict()
        self._tool_cache: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        self._failures: Dict[Tuple[str, str], Tuple[float, str]] = {}
        self._deferred: set = set()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ connections
    def _key(self, config: ServerConfig, workspace: Optional[str]) -> Tuple[str, str]:
        return config.name, (str(workspace) if config.needs_workspace else "")

    def _expand(self, value: str, workspace: Optional[str]) -> str:
        return (value.replace("${python}", sys.executable)
                .replace("${harness}", str(self.base_dir))
                .replace("${workspace}", str(workspace or "")))

    def _connect(self, config: ServerConfig, workspace: Optional[str]) -> StdioMcpClient:
        """Return a live client for this server, starting one if needed."""
        if config.needs_workspace and not workspace:
            raise McpConnectionError("Set a workspace to use this server")
        key = self._key(config, workspace)
        client = self._clients.get(key)
        if client and client.is_alive:
            self._clients.move_to_end(key)
            return client
        self._drop(key)

        failed = self._failures.get(key)
        if failed and time.monotonic() - failed[0] < RETRY_AFTER_SECONDS:
            raise McpConnectionError(failed[1])

        client = StdioMcpClient(
            command=self._expand(config.command, workspace),
            args=[self._expand(a, workspace) for a in config.args],
            env={k: self._expand(v, workspace) for k, v in config.env.items()},
            cwd=str(self.base_dir),
            timeout=config.timeout,
        )
        try:
            client.connect()
        except (McpConnectionError, p.McpError) as exc:
            self._failures[key] = (time.monotonic(), str(exc))
            raise McpConnectionError(str(exc)) from exc
        self._failures.pop(key, None)
        self._clients[key] = client
        while len(self._clients) > MAX_LIVE_CLIENTS:
            self._drop(next(iter(self._clients)))
        return client

    def _drop(self, key: Tuple[str, str]) -> None:
        self._tool_cache.pop(key, None)
        client = self._clients.pop(key, None)
        if client:
            client.close()

    def _server_tools(self, config: ServerConfig, workspace: Optional[str]) -> List[Dict[str, Any]]:
        client = self._connect(config, workspace)
        key = self._key(config, workspace)
        if key not in self._tool_cache or client.tools_changed:
            self._tool_cache[key] = client.list_tools()
        return self._tool_cache[key]

    def close_all(self) -> None:
        with self._lock:
            for key in list(self._clients):
                self._drop(key)

    # ------------------------------------------------------------------ public API
    def snapshot(self, workspace: Optional[str]) -> List[Dict[str, Any]]:
        """Connect to every configured server and report its state and tools."""
        report = []
        with self._lock:
            for config in self.servers.values():
                entry: Dict[str, Any] = {
                    "name": config.name, "status": "connected", "error": None,
                    "protocol_version": None, "era": None, "instructions": "", "tools": [],
                }
                try:
                    tools = self._server_tools(config, workspace)
                    client = self._clients[self._key(config, workspace)]
                    entry.update(protocol_version=client.protocol_version, era=client.era,
                                 instructions=client.instructions[:500])
                    entry["tools"] = [self._managed(config, tool) for tool in tools]
                except (McpConnectionError, p.McpError) as exc:
                    waiting = config.needs_workspace and not workspace
                    entry.update(status="needs_workspace" if waiting else "error", error=str(exc))
                report.append(entry)
        return report

    def tools(self, workspace: Optional[str]) -> List[ManagedTool]:
        return [tool for server in self.snapshot(workspace) for tool in server["tools"]]

    def _managed(self, config: ServerConfig, tool: Dict[str, Any]) -> ManagedTool:
        qualified = f"{config.name}{SEPARATOR}{tool['name']}"
        return ManagedTool(
            qualified_name=qualified,
            server=config.name,
            name=tool["name"],
            description=str(tool.get("description") or ""),
            input_schema=tool["inputSchema"],
            auto_approve=tool["name"] in config.auto_approve,
            is_deferred=qualified in self._deferred,
        )

    def find_tool(self, qualified_name: str, workspace: Optional[str]) -> Optional[ManagedTool]:
        """Look up an enabled tool, connecting only to the server that owns it."""
        server, _, name = str(qualified_name).partition(SEPARATOR)
        config = self.servers.get(server)
        if not config or not name or qualified_name in self._deferred:
            return None
        with self._lock:
            try:
                for tool in self._server_tools(config, workspace):
                    if tool["name"] == name:
                        return self._managed(config, tool)
            except (McpConnectionError, p.McpError):
                return None
        return None

    def call(self, qualified_name: str, arguments: Dict[str, Any],
             workspace: Optional[str]) -> Tuple[str, bool]:
        """
        Run a tool. Returns (text, is_error). The caller is responsible for consent.
        A failed call is not retried: the server may already have acted on it.
        """
        server, _, name = qualified_name.partition(SEPARATOR)
        config = self.servers.get(server)
        if not config:
            return f"Unknown MCP server: {server}", True
        try:
            with self._lock:
                client = self._connect(config, workspace)
            result = client.call_tool(name, arguments)
        except (McpConnectionError, p.McpError) as exc:
            return str(exc), True
        return result_to_text(result), bool(result.get("isError"))

    def set_deferred(self, qualified_name: str, deferred: bool) -> None:
        with self._lock:
            if deferred:
                self._deferred.add(qualified_name)
            else:
                self._deferred.discard(qualified_name)
