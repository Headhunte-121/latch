# How MCP works in Latch

## The three roles

| Role | What it does | File |
|---|---|---|
| Host | The app: decides which servers run and what needs approval | `core/mcp/manager.py`, `app.py` |
| Client | Talks to one server | `core/mcp/client.py` |
| Server | A separate program that offers tools | `core/mcp/server.py`, `mcp_servers/project_server.py` |

The model never talks to a server. It writes a JSON tool call, and the host decides whether to run it.

## The wire format

The client starts the server as a child process. Each message is one line of JSON (JSON-RPC 2.0), sent over the process's stdin and stdout. Logs go to stderr.

Ask for the tools (protocol 2026-07-28, wrapped here for reading):

```json
{"jsonrpc": "2.0", "id": 2, "method": "tools/list",
 "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
                      "io.modelcontextprotocol/clientCapabilities": {}}}}
```

Call one (same `_meta` as above):

```json
{"jsonrpc": "2.0", "id": 3, "method": "tools/call",
 "params": {"name": "append_note", "arguments": {"text": "hello"}, "_meta": {}}}
```

```json
{"jsonrpc": "2.0", "id": 3,
 "result": {"resultType": "complete", "isError": false,
            "content": [{"type": "text", "text": "Added to NOTES.md: hello"}]}}
```

Two kinds of failure:

- **Protocol error** (`error` object): the request was wrong, such as an unknown tool.
- **Tool error** (`isError: true`): the tool ran into a problem. The model can read it and retry.

## Old and new servers

Version 2026-07-28 has no handshake. Older servers need `initialize` followed by `notifications/initialized`. The client first sends `server/discover`; if that fails with a non-modern error or gets no reply, it falls back to the old handshake.

## One request, start to finish

1. The host lists the enabled tools in the system prompt as `<server>__<tool>`.
2. The model replies with `{"tool": "project__append_note", "args": {...}}`.
3. If the tool is in `autoApprove`, it runs. Otherwise the UI shows an approval card.
4. The result goes back to the model, which finishes its answer.

Every call is recorded in the `mcp_calls` table.

## Adding your own server

1. Copy `mcp_servers/project_server.py` and change the tools.
2. Add it to `mcp_servers.json`:

```json
"mytools": {
  "command": "${python}",
  "args": ["${harness}/mcp_servers/my_server.py"],
  "autoApprove": []
}
```

3. Restart the app.

`${python}`, `${harness}` and `${workspace}` are filled in by the host. Servers receive only basic environment variables; put anything else under `"env"`.

A server is a program running with your user account. Add only ones you trust.

## Not implemented

- HTTP transport (stdio only)
- Resources, prompts, subscriptions, and servers asking the user for input
- Not yet tried against a third-party server
