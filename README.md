# Latch

**A local coding assistant that asks before it changes anything.**

Latch is a small web app that connects a model running on your own computer (through [Ollama](https://ollama.com)) to one project folder. The model can read and search the code, and it can propose edits. Edits are applied only after you approve them.

> [!NOTE]
> Latch is early and experimental. It works for simple tasks with a small model, and it has [known limitations](#known-limitations). Review every change before you approve it.

## Features

- **Local model.** Prompts and code go to Ollama on your machine, not to a cloud service.
- **One folder at a time.** File tools are confined to the project folder you choose.
- **Approval-gated edits.** Each proposed change is shown as a diff with **Apply** and **Reject**.
- **MCP, written from the spec.** A client, host and server framework for the [Model Context Protocol](https://modelcontextprotocol.io), without an MCP library. Supports protocol `2026-07-28` with fallback to the older handshake.
- **Tool consent.** MCP tools ask before running unless you list them as auto-approved.
- **Chats per folder.** Each chat keeps its own folder, messages and pending approvals.

## Requirements

| | |
|---|---|
| Python | 3.12 or newer |
| Ollama | with the `qwen3.5:4b` model |
| System | Developed and tested on Windows 11 |
| Browser | Any current browser. The page loads its display libraries from a CDN, so formatting needs an internet connection. |

## Quick start

```powershell
git clone https://github.com/Headhunte-121/latch.git
```

```powershell
cd latch
```

```powershell
python -m venv venv
```

```powershell
.\venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

```powershell
ollama pull qwen3.5:4b
```

```powershell
python app.py
```

Open <http://127.0.0.1:8080>, choose a project folder, and send a message. On Windows you can also start the app with `run.bat`.

The app opens without Ollama too. You can browse files and see tools, but messages will return a connection error.

## How it works

```mermaid
flowchart LR
    You -->|message| App[Latch app]
    App -->|prompt| Model[Ollama model]
    Model -->|tool request| App
    App -->|read and search| Folder[Project folder]
    App <-->|JSON-RPC over stdio| MCP[MCP servers]
    App -->|diff or tool call| You
    You -->|approve| App
```

The model never touches files or servers itself. It asks, and the app decides what to run.

| Action | Needs approval |
|---|---|
| List, read and search files | No |
| Create or change a file | Yes |
| MCP tool listed in `autoApprove` | No |
| Any other MCP tool | Yes |

## MCP servers

Servers are defined in [`mcp_servers.json`](mcp_servers.json). One example ships with the project:

| Tool | What it does | Approval |
|---|---|---|
| `project__workspace_stats` | Counts files and sizes by extension | Automatic |
| `project__append_note` | Adds a line to `NOTES.md` | Asks first |

[docs/MCP.md](docs/MCP.md) explains the protocol and how to add your own server.

> [!WARNING]
> An MCP server is a program that runs with your user account. Add only servers you trust.

## Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| `AGENT_HOST` | `127.0.0.1` | Address to listen on |
| `AGENT_PORT` | `8080` | Port to listen on |
| `AGENT_DB_PATH` | `state/agent.db` | Database location |
| `AGENT_MCP_CONFIG` | `mcp_servers.json` | MCP server list |
| `AGENT_ALLOWED_HOSTS` | (none) | Extra host names to accept, comma separated |
| `FLASK_SECRET_KEY` | generated in `state/` | Session cookie key |

To use a different model, change `DEFAULT_MODEL` in [`core/inference/ollama_client.py`](core/inference/ollama_client.py).

## Known limitations

- **No conversation memory.** The model sees only your latest message and the tool results for it.
- **No login.** The app accepts only local host names, but other programs on your computer can call its API. Do not expose it to a network.
- **Old proposals can overwrite newer edits** to the same file.
- **Line endings may change** when an edit is written on Windows.
- **Readable secrets.** Files such as `.env` inside the chosen folder can be read by the model.
- **Tool requests are loosely parsed.** A tool call mentioned in a reply may be treated as a request.
- **Task engine not connected.** The background task code in `core/execution` is not used by the app yet.

See the [roadmap](ROADMAP.md) for what comes next, and [SECURITY.md](SECURITY.md) for the security model.

## Project layout

```text
app.py              Web app and API
templates/          User interface
core/aci/           File access, diffs, safety checks
core/mcp/           MCP protocol, client, server, manager
core/inference/     Ollama client
core/context/       Prompt assembly and token estimates
core/storage/       Database models
core/execution/     Task engine (not yet connected)
mcp_servers/        Example MCP server
tests/              Test suite
```

## Development

```powershell
pip install -r requirements-dev.txt
```

```powershell
python -m pytest
```

Tests use a temporary database. The one test that needs a real model is skipped when Ollama is not running. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
