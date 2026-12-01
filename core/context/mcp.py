"""
Tool registry used for context accounting and the UI.

It holds the harness's built-in tools plus whatever the real MCP servers report
(see core.mcp). Active tools are placed in the prompt; deferred ones are not.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
import json

BUILTIN_TOOLS = (
    ("list_files", "List regular files in the workspace.", {}),
    ("read_file", "Read a UTF-8 text file in the workspace.", {"path": {"type": "string"}}),
    ("search_code", "Search for text across workspace files.", {"query": {"type": "string"}}),
    ("propose_edit", "Propose creating or changing a file (needs approval).",
     {"path": {"type": "string"}, "new_content": {"type": "string"}}),
)


@dataclass
class MCPTool:
    name: str
    description: str
    input_schema: Dict[str, Any]
    server_name: str
    is_deferred: bool = True
    estimated_tokens: int = 0

    def __post_init__(self):
        if not self.estimated_tokens:
            schema_str = json.dumps(self.input_schema)
            # Estimate tokens: name + desc + json schema (~3.6 chars/token)
            total_chars = len(self.name) + len(self.description) + len(schema_str)
            self.estimated_tokens = max(10, int(total_chars / 3.6))


@dataclass
class MCPServerConnector:
    name: str
    icon: str
    status: str  # 'connected', 'error', 'needs_workspace'
    instructions: str = ""
    tools: Dict[str, MCPTool] = field(default_factory=dict)
    error: Optional[str] = None
    protocol_version: Optional[str] = None

    def add_tool(self, name: str, description: str, input_schema: Dict[str, Any], is_deferred: bool = True) -> MCPTool:
        tool = MCPTool(
            name=name,
            description=description,
            input_schema=input_schema,
            server_name=self.name,
            is_deferred=is_deferred,
        )
        self.tools[name] = tool
        return tool


class MCPRegistry:
    """
    Central MCP & Tool Registry with Deferred Loading Architecture.
    Separates active tools (in prompt context) from deferred tools (stored in registry).
    """

    def __init__(self, chars_per_token: float = 3.6, builtin=None):
        self.chars_per_token = chars_per_token
        self.connectors: Dict[str, MCPServerConnector] = {}
        self.system_tools: Dict[str, MCPTool] = {}
        # `builtin` is the agent's own tools as (name, description, input schema).
        if builtin is None:
            builtin = [(name, description, {"type": "object", "properties": properties})
                       for name, description, properties in BUILTIN_TOOLS]
        for name, description, schema in builtin:
            self.register_system_tool(name, description, schema)

    @classmethod
    def from_snapshot(cls, servers: List[Dict[str, Any]], builtin=None) -> "MCPRegistry":
        """Build a registry from McpManager.snapshot()."""
        registry = cls(builtin=builtin)
        for server in servers:
            connector = MCPServerConnector(
                name=server["name"],
                icon=server["name"][:1].upper(),
                status=server["status"],
                instructions=server.get("instructions", ""),
                error=server.get("error"),
                protocol_version=server.get("protocol_version"),
            )
            for tool in server["tools"]:
                connector.add_tool(tool.qualified_name, tool.description, tool.input_schema,
                                   is_deferred=tool.is_deferred)
            registry.connectors[connector.name] = connector
        return registry

    def register_system_tool(self, name: str, description: str, input_schema: Dict[str, Any], is_deferred: bool = False):
        self.system_tools[name] = MCPTool(
            name=name,
            description=description,
            input_schema=input_schema,
            server_name="system",
            is_deferred=is_deferred,
        )

    def activate_tool(self, name: str) -> bool:
        """Promote a tool from deferred to active."""
        if name in self.system_tools:
            self.system_tools[name].is_deferred = False
            return True
        for conn in self.connectors.values():
            if name in conn.tools:
                conn.tools[name].is_deferred = False
                return True
        return False

    def defer_tool(self, name: str) -> bool:
        """Demote a tool from active to deferred."""
        if name in self.system_tools:
            self.system_tools[name].is_deferred = True
            return True
        for conn in self.connectors.values():
            if name in conn.tools:
                conn.tools[name].is_deferred = True
                return True
        return False

    def get_active_system_tools(self) -> List[MCPTool]:
        return [t for t in self.system_tools.values() if not t.is_deferred]

    def get_deferred_system_tools(self) -> List[MCPTool]:
        return [t for t in self.system_tools.values() if t.is_deferred]

    def get_active_mcp_tools(self) -> List[MCPTool]:
        active = []
        for conn in self.connectors.values():
            active.extend([t for t in conn.tools.values() if not t.is_deferred])
        return active

    def get_deferred_mcp_tools(self) -> List[MCPTool]:
        deferred = []
        for conn in self.connectors.values():
            deferred.extend([t for t in conn.tools.values() if t.is_deferred])
        return deferred

    def get_total_mcp_tools_count(self) -> int:
        return sum(len(conn.tools) for conn in self.connectors.values())

    def get_mcp_server_instructions(self) -> str:
        """Compile high-level instructions from connected MCP servers."""
        lines = []
        for conn in self.connectors.values():
            if conn.status == "connected" and conn.instructions:
                active_tool_names = [t.name for t in conn.tools.values() if not t.is_deferred]
                lines.append(f"Connector [{conn.name}] ({conn.status}): {conn.instructions}")
                if active_tool_names:
                    lines.append(f"  Active tools: {', '.join(active_tool_names)}")
                else:
                    lines.append(f"  ({len(conn.tools)} tools available in deferred registry)")
        return "\n".join(lines)

    def search_tools(self, query: str) -> List[Dict[str, Any]]:
        """Search across all tools (active and deferred)."""
        q = query.lower()
        results = []
        # Search system tools
        for t in self.system_tools.values():
            if q in t.name.lower() or q in t.description.lower():
                results.append({
                    "name": t.name,
                    "server": "System",
                    "description": t.description,
                    "is_deferred": t.is_deferred,
                    "tokens": t.estimated_tokens,
                })
        # Search MCP tools
        for conn in self.connectors.values():
            for t in conn.tools.values():
                if q in t.name.lower() or q in t.description.lower():
                    results.append({
                        "name": t.name,
                        "server": conn.name,
                        "description": t.description,
                        "is_deferred": t.is_deferred,
                        "tokens": t.estimated_tokens,
                    })
        return results
