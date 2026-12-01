"""
Tests for the real MCP implementation: server dispatch, client over real pipes
(both protocol eras), the manager, and the approval flow in the app.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

import app as app_module
from core.mcp import McpConnectionError, McpError, McpManager, McpServer, McpTimeoutError, StdioMcpClient
from core.mcp import protocol as p
from fakes import FakeModel

ROOT = Path(__file__).parent.parent
PROJECT_SERVER = str(ROOT / "mcp_servers" / "project_server.py")

MODERN_META = {p.META_VERSION: p.MODERN_VERSION, p.META_CLIENT_CAPS: {}}

# A hand-written server that only knows the old handshake, with paginated tools/list.
LEGACY_SERVER = r'''
import json, sys
def send(m):
    sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
ready = False
print("this line is not JSON", flush=True)
for line in sys.stdin:
    m = json.loads(line)
    method, i = m.get("method"), m.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": i, "result": {"protocolVersion": "2025-06-18",
              "capabilities": {"tools": {}}, "serverInfo": {"name": "old", "version": "1"}}})
    elif method == "notifications/initialized":
        ready = True
    elif i is None:
        continue
    elif not ready:
        send({"jsonrpc": "2.0", "id": i, "error": {"code": -32601, "message": "not initialized"}})
    elif method == "tools/list":
        if (m.get("params") or {}).get("cursor") is None:
            send({"jsonrpc": "2.0", "id": i, "result": {"nextCursor": "2", "tools": [
                  {"name": "first", "inputSchema": {"type": "object"}},
                  {"name": "bad name!", "inputSchema": {"type": "object"}}]}})
        else:
            send({"jsonrpc": "2.0", "id": i, "result": {"tools": [
                  {"name": "slow", "inputSchema": {"type": "object"}}]}})
    elif method == "tools/call":
        if m["params"]["name"] == "slow":
            continue
        send({"jsonrpc": "2.0", "id": i, "result": {"content": [{"type": "text", "text": "old ok"}]}})
'''


@pytest.fixture
def folder():
    path = Path(tempfile.mkdtemp(prefix="agent_mcp_test_")).resolve()
    (path / "a.py").write_text("x = 1\n", encoding="utf-8")
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def manager(folder):
    config = folder / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"project": {
        "command": "${python}",
        "args": [PROJECT_SERVER, "--root", "${workspace}"],
        "autoApprove": ["workspace_stats"],
    }}}), encoding="utf-8")
    instance = McpManager(config, ROOT)
    yield instance
    instance.close_all()


def echo_server() -> McpServer:
    server = McpServer("echo", "1")

    @server.tool("echo", "Echo text.", {"type": "object", "properties": {"text": {"type": "string"}},
                                        "required": ["text"], "additionalProperties": False})
    def echo(text):
        if text == "boom":
            raise RuntimeError("failed on purpose")
        return text

    return server


def call(server, method, params, request_id=1):
    return server.handle(p.request(request_id, method, params))


# ---------------------------------------------------------------- server
def test_server_modern_discover_list_and_call():
    server = echo_server()
    discover = call(server, "server/discover", {"_meta": MODERN_META})["result"]
    assert discover["supportedVersions"] == [p.MODERN_VERSION]

    listing = call(server, "tools/list", {"_meta": MODERN_META})["result"]
    assert [t["name"] for t in listing["tools"]] == ["echo"]
    assert listing["resultType"] == "complete" and "ttlMs" in listing and "cacheScope" in listing

    result = call(server, "tools/call",
                  {"_meta": MODERN_META, "name": "echo", "arguments": {"text": "hi"}})["result"]
    assert result["content"][0]["text"] == "hi" and result["isError"] is False


def test_server_errors_protocol_versus_execution():
    server = echo_server()
    old = dict(MODERN_META, **{p.META_VERSION: "1900-01-01"})
    error = call(server, "tools/list", {"_meta": old})["error"]
    assert error["code"] == p.UNSUPPORTED_PROTOCOL_VERSION and error["data"]["requested"] == "1900-01-01"
    assert call(server, "tools/list", {})["error"]["code"] == p.INVALID_PARAMS  # no _meta, no handshake
    assert call(server, "nope", {"_meta": MODERN_META})["error"]["code"] == p.METHOD_NOT_FOUND
    unknown = call(server, "tools/call", {"_meta": MODERN_META, "name": "missing"})
    assert unknown["error"]["code"] == p.INVALID_PARAMS

    # Bad arguments and crashes are results the model can read, not protocol errors.
    for arguments in ({}, {"text": 5}, {"text": "x", "extra": 1}, {"text": "boom"}):
        reply = call(server, "tools/call", {"_meta": MODERN_META, "name": "echo", "arguments": arguments})
        assert reply["result"]["isError"] is True
    assert server.handle(p.notification("notifications/cancelled", {"requestId": 1})) is None
    assert server.handle([1])["error"]["code"] == p.INVALID_REQUEST


def test_server_legacy_handshake():
    server = echo_server()
    init = call(server, "initialize", {"protocolVersion": "2025-06-18"})["result"]
    assert init["protocolVersion"] == "2025-06-18"
    listing = call(server, "tools/list", {})["result"]
    assert "resultType" not in listing and listing["tools"]


# ---------------------------------------------------------------- client
def test_client_modern_over_real_pipes(folder):
    client = StdioMcpClient(sys.executable, [PROJECT_SERVER, "--root", str(folder)])
    client.connect()
    try:
        assert client.era == "modern" and client.protocol_version == p.MODERN_VERSION
        assert {t["name"] for t in client.list_tools()} == {"workspace_stats", "append_note"}
        stats = client.call_tool("workspace_stats", {})
        assert ".py: 1" in stats["content"][0]["text"]
        with pytest.raises(McpError):
            client.call_tool("missing", {})
    finally:
        client.close()
    assert client._process.poll() is not None  # child really exited


def test_client_falls_back_to_legacy_server(folder):
    script = folder / "legacy.py"
    script.write_text(LEGACY_SERVER, encoding="utf-8")
    client = StdioMcpClient(sys.executable, [str(script)])
    client.connect()
    try:
        assert client.era == "legacy" and client.protocol_version == "2025-06-18"
        assert [t["name"] for t in client.list_tools()] == ["first", "slow"]  # both pages, bad name dropped
        assert client.call_tool("first", {})["content"][0]["text"] == "old ok"
        with pytest.raises(McpTimeoutError):
            client.call_tool("slow", {}, timeout=0.5)
        assert client.call_tool("first", {})  # still usable after a timeout
    finally:
        client.close()


def test_client_reports_startup_failures(folder):
    with pytest.raises(McpConnectionError):
        StdioMcpClient("definitely-not-a-command-xyz").connect()
    crash = folder / "crash.py"
    crash.write_text("raise SystemExit('broken server')", encoding="utf-8")
    with pytest.raises(McpConnectionError):
        StdioMcpClient(sys.executable, [str(crash)]).connect()


def test_client_does_not_leak_environment(folder, monkeypatch):
    monkeypatch.setenv("SUPER_SECRET_TOKEN", "dummy")
    script = folder / "env.py"
    script.write_text(
        "import os\nfrom pathlib import Path\n"
        "Path('seen.txt').write_text(str('SUPER_SECRET_TOKEN' in os.environ))\n", encoding="utf-8")
    with pytest.raises(McpConnectionError):
        StdioMcpClient(sys.executable, [str(script)], cwd=str(folder)).connect()
    assert (folder / "seen.txt").read_text() == "False"


# ---------------------------------------------------------------- manager
def test_manager_namespacing_consent_and_workspace(manager, folder):
    assert manager.snapshot(None)[0]["status"] == "needs_workspace"
    tools = {t.qualified_name: t for t in manager.tools(folder)}
    assert tools["project__workspace_stats"].auto_approve is True
    assert tools["project__append_note"].auto_approve is False  # default is to ask
    text, is_error = manager.call("project__workspace_stats", {}, folder)
    assert not is_error and "files" in text
    manager.set_deferred("project__workspace_stats", True)
    assert manager.find_tool("project__workspace_stats", folder) is None


def test_manager_survives_bad_config(folder):
    config = folder / "mcp.json"
    config.write_text('{"mcpServers": {"bad__name": {"command": "x"}, "gone": {"command": "no-such-cmd"}}}')
    instance = McpManager(config, ROOT)
    assert len(instance.config_errors) == 1
    assert instance.snapshot(folder)[0]["status"] == "error"


# ---------------------------------------------------------------- app
@pytest.fixture
def chat_client(manager, folder, monkeypatch):
    monkeypatch.setattr(app_module, "mcp_manager", manager)
    client = app_module.app.test_client()
    sid = f"mcp-{folder.name}"
    headers = {"X-Session-ID": sid}
    assert client.post("/api/session/workspace", headers=headers,
                       json={"path": str(folder)}).status_code == 200
    return client, headers


def scripted_model(monkeypatch, *script):
    model = FakeModel(*script)
    monkeypatch.setattr(app_module, "model_client", model)
    return model


APPEND = [("project__append_note", {"text": "remember this"})]


def test_chat_runs_auto_approved_tool(chat_client, monkeypatch):
    client, headers = chat_client
    model = scripted_model(monkeypatch, [("project__workspace_stats", {})], "One Python file.")
    data = client.post("/chat", headers=headers, json={"prompt": "stats please"}).get_json()
    assert data["response"] == "One Python file." and data["mcp_calls"] == []
    offered = {t["function"]["name"] for t in model.calls[0][1]}
    assert "project__append_note" in offered             # real tools offered to the model
    assert ".py: 1" in model.calls[1][0][-1]["content"]  # real result fed back


def test_chat_approval_required_then_resumes(chat_client, folder, monkeypatch):
    client, headers = chat_client
    model = scripted_model(monkeypatch, APPEND, "Saved your note.")
    data = client.post("/chat", headers=headers, json={"prompt": "note it"}).get_json()
    [pending] = data["mcp_calls"]
    assert pending["status"] == "PENDING" and data["reason"] == "approval"
    assert not (folder / "NOTES.md").exists()  # nothing ran yet

    url = f"/api/mcp/calls/{pending['id']}/decision"
    intruder = client.post(url, headers={"X-Session-ID": "someone-else"}, json={"decision": "approve"})
    assert intruder.status_code == 403

    decided = client.post(url, headers=headers, json={"decision": "approve"}).get_json()
    assert decided["call"]["status"] == "EXECUTED" and decided["resume"] is True
    assert "remember this" in (folder / "NOTES.md").read_text(encoding="utf-8")

    resumed = client.post("/chat", headers=headers, json={"resume": True}).get_json()
    assert resumed["response"] == "Saved your note."
    assert "Added to NOTES.md" in model.calls[1][0][-1]["content"]

    again = client.post(url, headers=headers, json={"decision": "approve"})
    assert again.status_code == 400
    assert (folder / "NOTES.md").read_text(encoding="utf-8").count("remember this") == 1


def test_chat_rejected_call_never_runs(chat_client, folder, monkeypatch):
    client, headers = chat_client
    scripted_model(monkeypatch, APPEND)
    [pending] = client.post("/chat", headers=headers, json={"prompt": "note it"}).get_json()["mcp_calls"]
    decided = client.post(f"/api/mcp/calls/{pending['id']}/decision", headers=headers,
                          json={"decision": "reject"}).get_json()
    assert decided["call"]["status"] == "REJECTED" and decided["resume"] is False
    assert not (folder / "NOTES.md").exists()


def test_foreign_host_and_origin_are_rejected():
    client = app_module.app.test_client()
    assert client.get("/api/sessions", headers={"Host": "evil.example:8080"}).status_code == 403
    assert client.post("/clear", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/clear", headers={"Origin": "null"}).status_code == 403
    for host in ("127.0.0.1:8080", "localhost:8080", "[::1]:8080"):
        ok = client.post("/clear", headers={"Host": host, "Origin": f"http://{host}"})
        assert ok.status_code == 200
