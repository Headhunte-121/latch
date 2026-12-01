"""
Tests for the tool registry and the Context Accounting Engine.
Validates deferred tool loading, multi-tier context accounting, and auto-compaction triggers.
"""
from core.context.mcp import MCPRegistry, MCPServerConnector
from core.context.context_accounting import ContextAccountant
from core.context.compiler import ContextCompiler


def sample_registry() -> MCPRegistry:
    """A registry with one made-up server: 3 active tools and 120 deferred ones."""
    registry = MCPRegistry()
    server = MCPServerConnector(name="sample", icon="S", status="connected", instructions="Sample server.")
    for i in range(123):
        server.add_tool(f"sample__tool_{i}", f"Handle issue number {i}.", {"type": "object"},
                        is_deferred=i >= 3)
    registry.connectors["sample"] = server
    return registry


def test_registry_lists_only_real_tools_by_default():
    """Without MCP servers there are only the harness's built-in tools."""
    registry = MCPRegistry()
    assert set(registry.system_tools) == {"list_files", "read_file", "search_code", "propose_edit"}
    assert registry.connectors == {}


def test_mcp_registry_deferred_tools_separation():
    """Verify MCP tools are separated into active vs deferred pools to prevent context bloat."""
    registry = sample_registry()
    assert len(registry.get_active_mcp_tools()) == 3
    assert len(registry.get_deferred_mcp_tools()) == 120
    assert registry.get_total_mcp_tools_count() == 123


def test_mcp_tool_activation_and_deferral():
    """Test dynamically activating a deferred tool and deferring an active tool."""
    registry = sample_registry()
    tool = registry.connectors["sample"].tools["sample__tool_10"]
    assert tool.is_deferred is True
    assert registry.activate_tool("sample__tool_10") is True
    assert tool.is_deferred is False
    assert registry.defer_tool("sample__tool_10") is True
    assert tool.is_deferred is True
    assert registry.activate_tool("missing") is False


def test_mcp_tool_search():
    """Verify searching across active and deferred tools."""
    names = [r["name"] for r in sample_registry().search_tools("issue number 7")]
    assert "sample__tool_7" in names


def test_context_accounting_breakdown_matches_claude():
    """
    Verify ContextAccountant produces the exact accounting categories from Claude Code:
    Messages, System tools, MCP tools, System prompt, Skills, MCP server instructions,
    Since last update, Autocompact buffer, Free space, and deferred pools.
    """
    registry = sample_registry()
    registry.defer_tool("search_code")
    accountant = ContextAccountant(mcp_registry=registry, max_context_budget=8192)

    messages = [
        {"role": "user", "content": "Scan the repository and report issues."},
        {"role": "assistant", "content": "I will examine the codebase using read_file and search_code."},
    ]

    stats = accountant.compute_accounting(
        messages=messages,
        system_prompt="You are a software engineering agent.",
        skills_text="Skill: Automated Code Review and Testing.",
        since_last_update_text="Examined 5 files in workspace.",
    )

    # Validate top-level keys
    assert stats["max_context_budget"] == 8192
    assert "active_tokens_used" in stats
    assert "used_percentage" in stats
    assert "breakdown" in stats
    assert "deferred" in stats
    assert "connectors" in stats

    breakdown = stats["breakdown"]
    expected_categories = [
        "messages",
        "system_tools",
        "mcp_tools",
        "system_prompt",
        "skills",
        "mcp_server_instructions",
        "since_last_update",
        "autocompact_buffer",
        "free_space",
    ]
    for cat in expected_categories:
        assert cat in breakdown, f"Missing category: {cat}"
        assert "tokens" in breakdown[cat]
        assert "percentage" in breakdown[cat]
        assert "color" in breakdown[cat]

    # Validate deferred tools stats
    deferred = stats["deferred"]
    assert deferred["mcp_tools_deferred"]["tokens"] > 0
    assert deferred["mcp_tools_deferred"]["count"] == 120
    assert deferred["system_tools_deferred"]["tokens"] > 0
    assert deferred["total_mcp_tools_count"] == 123

    # Ensure deferred tool tokens are NOT added to active_tokens_used
    assert stats["active_tokens_used"] < deferred["mcp_tools_deferred"]["tokens"]


def test_autocompact_threshold_trigger():
    """Verify auto-compaction trigger logic based on configured threshold."""
    accountant = ContextAccountant(mcp_registry=MCPRegistry(), max_context_budget=5000)

    # With tiny message, should_compact is False
    small_stats = accountant.compute_accounting(
        messages=[{"role": "user", "content": "hi"}],
        system_prompt="Rules",
    )
    assert small_stats["should_compact"] is False

    # With huge message exceeding 75% threshold
    huge_text = "x" * 12600  # ~3500 tokens
    large_stats = accountant.compute_accounting(
        messages=[{"role": "user", "content": huge_text}],
        system_prompt="Rules",
    )
    assert large_stats["should_compact"] is True

    # Test changing autocompact setting to 'off'
    accountant.set_autocompact_setting("off")
    off_stats = accountant.compute_accounting(
        messages=[{"role": "user", "content": huge_text}],
        system_prompt="Rules",
    )
    assert off_stats["should_compact"] is False


def test_context_compiler_with_mcp_registry():
    """Verify ContextCompiler integrates MCP active tools into L1."""
    compiler = ContextCompiler(max_tokens=4096, mcp_registry=sample_registry())

    compiled = compiler.compile(goal="Review repository PRs", current_step=1)

    assert "Available Active Tools:" in compiled.user_prompt
    assert "read_file" in compiled.user_prompt
    assert "sample__tool_0 [sample]" in compiled.user_prompt
    assert "sample__tool_50" not in compiled.user_prompt


def test_api_context_manifest_and_mcp_endpoints(tmp_path):
    """Manifest and MCP endpoints report the real configured server."""
    from app import app

    app.config["TESTING"] = True
    with app.test_client() as client:
        headers = {"X-Session-ID": "mcp-endpoints"}
        client.post("/api/session/workspace", headers=headers, json={"path": str(tmp_path)})

        # 1. Manifest
        res = client.get("/api/context/manifest", headers=headers)
        assert res.status_code == 200
        data = res.get_json()
        assert "breakdown" in data
        assert [c["name"] for c in data["connectors"]] == ["project"]
        assert data["connectors"][0]["status"] == "connected"
        assert data["deferred"]["total_mcp_tools_count"] == 2

        # 2. Autocompact configuration
        res_ac = client.post("/api/context/autocompact", json={"setting": "70"})
        assert res_ac.status_code == 200
        assert res_ac.get_json()["autocompact_setting"] == "70"

        # 3. List MCP tools: the built-in ones are those the model is really offered
        tools = client.get("/api/mcp/tools", headers=headers).get_json()
        builtin = {t["name"] for t in tools["tools"] if t["builtin"]}
        assert {"list_files", "edit_file", "delete_file", "rename_file", "update_tasks"} <= builtin
        assert "propose_edit" not in builtin
        assert tools["total"] == len(builtin) + 2  # and 2 from the project server

        # 4. Toggle an MCP tool off and on; built-ins cannot be toggled
        for action, expected in (("defer", True), ("activate", False)):
            res_toggle = client.post(
                "/api/mcp/tools/toggle", headers=headers,
                json={"tool_name": "project__workspace_stats", "action": action})
            assert res_toggle.status_code == 200
            assert res_toggle.get_json()["is_deferred"] is expected
        assert client.post("/api/mcp/tools/toggle", headers=headers,
                           json={"tool_name": "read_file"}).status_code == 400
