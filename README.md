# Latch

**A local coding assistant that asks before it changes anything.**

Latch is a small web app that connects a model to one project folder. By default the model runs on your own computer (through [Ollama](https://ollama.com)); you can also choose a [cloud model](#cloud-models). The model can read and search the code, propose edits, and ask to run commands or read the web. By default, edits, commands and web requests happen only after you approve them.

> [!NOTE]
> Latch is early and experimental. It works for simple tasks with a small model, and it has [known limitations](#known-limitations). Review every change before you approve it.

## Features

- **Local by default.** Prompts and code go to Ollama on your machine. A cloud provider receives them only if you choose it and agree, and nothing is asked of the web without your permission.
- **A model for each job.** Main, fallback, reviewer, helper and worker can each be a different local or cloud model.
- **Hands off reading jobs.** The main model can ask a worker model, such as your local one, to search and summarize files. The worker can only read.
- **Keeps going.** Short rate limits are waited out, and a fallback model takes over when the main one is unavailable.
- **Second opinion.** Ask a reviewer model to check a change before you approve it.
- **Agent loop.** The model searches, reads and edits in steps, using the model's native tool calling.
- **Finds things.** Files by name pattern, and text as written or by regular expression.
- **Deletes and renames** files, with your approval and **Undo**. See [files](#finding-and-changing-files).
- **Live replies.** Text and tool activity appear as they happen, and **Stop** ends a run.
- **Quick with a local model.** While you type, Ollama loads the model and reads the chat so far, and later requests start the way earlier ones did so Ollama can reuse what it read.
- **Conversation memory.** Earlier turns are sent with each request and trimmed to fit the context window.
- **Targeted edits.** Changes replace pieces of a file and keep its line endings. Differences in indentation are tolerated.
- **Self-checking changes.** A change that would break Python, JSON or TOML syntax, or swap code for "...", goes back to the model to fix.
- **Asks first.** Every change is shown as a diff, and is refused if the file changed in the meantime.
- **Permissions you choose.** Let a chat apply changes by itself, or always allow one command, tool or web site. See [permissions](#permissions).
- **Reads the web.** The model can ask to read a public page, and to search if you add a search key. See [web access](#web-access).
- **Takes images.** Paste, drop or attach screenshots for a model that can see them.
- **Plan first.** In plan mode the model only reads, then says what it would change. You start the plan when you are happy with it.
- **Task list.** For longer work the model keeps a short to-do list, shown above the message box.
- **Talk while it works.** A message you send during a reply is read before its next step.
- **Knows your project.** The model gets a map of files, functions and classes. Search follows `.gitignore`.
- **Hides credentials.** Files such as `.env` and private keys are not shown to the model.
- **Project notes.** A `LATCH.md` or `AGENTS.md` file in your folder is given to the model.
- **MCP, written from the spec.** A client, host and server framework for the [Model Context Protocol](https://modelcontextprotocol.io), without an MCP library. Supports protocol `2026-07-28` with fallback to the older handshake.
- **One folder per chat.** File tools are confined to the folder you choose.
- **Commands and tests.** The model can ask to run them. You see the exact command, approve it, watch its output and can stop it.
- **Say why not.** Reject a change or command with a reason, and the agent tries what you asked instead.
- **Undo.** Revert an applied change, deletion or rename, as long as the files have not changed since.
- **Attach files** by typing `@` in a message.
- **Settings in the app.** Choose models and context sizes, and rename or delete chats.

## Requirements

| | |
|---|---|
| Python | 3.12 or newer |
| Model | Ollama with `qwen3.5:4b`, or a [cloud provider](#cloud-models) key |
| System | Developed and tested on Windows 11 |
| Browser | Any current browser. Everything the page uses comes with Latch, so it works offline. |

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

Latch opens your browser with a link such as `http://127.0.0.1:8080/?token=...`. Choose a project folder and send a message. On Windows you can also start the app with `run.bat`.

The link carries an access code made fresh at each start, so other programs on your computer cannot use Latch. If you close the tab, open the link printed in Latch's window again. `--no-browser` only prints it.

The app opens without Ollama too. Until you choose a cloud model, you can browse files and see tools, but messages will return a connection error.

## Cloud models

Latch can use Google Gemini, OpenAI, Anthropic, OpenRouter, Groq, Mistral, DeepSeek, or your own OpenAI-compatible server.

1. Get a key from the provider.
2. Set it as an environment variable such as `GEMINI_API_KEY`, or add the line `GEMINI_API_KEY=your-key` to a file `state/.env` that you create.
3. In **Panel > Model**, choose the provider for a job and agree to send your code to it.

> [!IMPORTANT]
> A cloud model receives your messages, the file contents it reads and tool results. Free tiers may use them for training: Google's does. Read the provider's terms.

[docs/MODELS.md](docs/MODELS.md) lists models, free limits, privacy terms and which model suits which job.

## How it works

```mermaid
flowchart LR
    You -->|message| App[Latch app]
    App -->|prompt| Model[Local or cloud model]
    Model -->|tool request| App
    App -->|read and search| Folder[Project folder]
    App <-->|JSON-RPC over stdio| MCP[MCP servers]
    App -->|diff or tool call| You
    You -->|approve| App
```

The model never touches files or servers itself. It asks, and the app decides what to run.

After you approve, or reject with a reason, the agent continues by itself. It pauses after 200 steps (up to 6 replies that only update the task list are not counted), and **Continue** lets it carry on. In a long task, the oldest steps are left out ten at a time once they no longer fit the context window; the request, the latest steps and the task list stay. It stops if it repeats the same call three times with nothing changed. It also waits for you after you stop a command, or reject without saying why.

You can keep typing while it works. Your message is read before the agent's next step; if a request is waiting, it is sent after you decide. **Stop** puts unread messages back in the box.

| Tool | Needs approval |
|---|---|
| `list_files`, `read_file`, `search_code`, `update_tasks`, `ask_worker` | No |
| `edit_file`, `write_file`, `rename_file` | Yes, unless the chat applies changes automatically |
| `delete_file` | Yes, every time |
| `run_command` | Yes, unless you always allow that exact command |
| `web_fetch` | Yes, unless you always allow that site |
| `web_search` | Yes, unless you always allow searches |
| MCP tool listed in `autoApprove` | No |
| Any other MCP tool | Yes, unless you always allow it |

## Finding and changing files

- `list_files` accepts a name pattern such as `*.py`, `src/**/test_*` or `*.{js,ts}`.
- `search_code` finds text, or a regular expression when the model asks for that, and can be limited to some files. A regular expression search is stopped after 15 seconds.
- `delete_file` and `rename_file` handle one file at a time, up to 5 MB. Nothing is ever renamed over an existing file, and other files that mention the old name are not updated. Credential files are left to you.
- **Undo** brings a deleted file back byte for byte. To allow this, Latch keeps a copy in its database until you clear or delete the chat.
- After a rename, the model is shown lines that still use the old name.
- Small models reach for shell commands. A plain `del`, `rm`, `mv` or `ren` of files is turned back to these tools, unless you always allow that exact command. The first `mkdir` for a new folder is answered with how folders are made; asked again, it comes to you.
- A search that finds nothing as written, but looks like a regular expression, is tried as one.

## Permissions

Latch asks about everything until you say otherwise.

| Setting | Where | Effect |
|---|---|---|
| Plan first, change nothing | Under the message box | The model can only look. Edits and commands are refused |
| Ask before changes (default) | Under the message box | Every change waits for you |
| Apply changes automatically | Under the message box | Changes in this chat apply at once, each with **Undo** |
| Always allow | On a command, tool or web request | That exact command, that tool, that site or any search goes ahead in this folder without asking |

- When a reply in plan mode ends with a plan, **Start the plan** leaves plan mode and carries it out, asking before each change. **Start, applying changes** carries it out without asking. To change the plan, just reply.
- Plan mode is enforced by Latch, not left to the model. It holds even for commands you always allow. MCP tools listed in `autoApprove` still run.
- Deleting a file always asks.
- Some files are asked about even when changes apply automatically: hidden files and folders such as `.git` and `.github`, dependency folders, Windows scripts such as `.bat` and `.ps1`, `LATCH.md`, `AGENTS.md` and similar notes, and Latch's own files.
- A whole drive, your home folder (or a folder that contains it) and system folders cannot be chosen as a project folder.
- Once something in a reply is waiting for you, whatever follows it waits too.
- Once a chat has read from the web, its changes, commands and MCP tools ask again, whatever you allowed. Sites and searches you allowed stay allowed. A new or cleared chat starts fresh.
- In a chat that applies changes automatically, Windows does not run a program from the project folder just because you typed its name. Write `.\build.bat` instead of `build`.
- Remove what you allowed in **Panel > Approvals**. Choosing another folder ends automatic changes; plan mode stays on.

> [!WARNING]
> With changes applied automatically and a test command always allowed, the model can write code and run it without asking you. Use that only for projects you trust, preferably under version control.

## Web access

The model can ask to read a page (`web_fetch`) and, with a search key, to search (`web_search`). You see the exact address or search before anything is sent.

To set up search, add **one** of these lines to `state/.env` (or set it as an environment variable). Check each service's current price and free allowance.

| Service | Line | Where to get the key |
|---|---|---|
| Ollama web search | `OLLAMA_API_KEY=...` | A free Ollama account: [ollama.com/settings/keys](https://ollama.com/settings/keys) |
| Tavily | `TAVILY_API_KEY=...` | [tavily.com](https://tavily.com) |
| Brave Search | `BRAVE_SEARCH_API_KEY=...` | [brave.com/search/api](https://brave.com/search/api/) |

- Only public addresses on ports 80 and 443 are read, never this computer or your network. A redirect to another site is reported to the model, which has to ask for it.
- Pages are turned into text. A long page is read in parts.
- A page can contain text meant to steer the model. That is why a chat that has read the web asks before changing or running anything.
- `LATCH_WEB=off` removes both tools.

## Autopilot

Click **Autopilot** in the sidebar, say what you want in a few words, and pick a mode.

| Mode | What happens |
|---|---|
| Auto | Picks one of the modes below from your words |
| Quick | One developer writes the change and its tests; what fails goes back. No questions, no independent check |
| Standard | Questions, then the same as Quick, then someone else tries to prove mistakes with tests, which are fixed. The team plans it only when the job is too big for one reply |
| Deep | The whole team every time, a README, and up to four QA rounds |
| Find bugs | Hunters read every file and prove each bug; nothing is changed |
| Fix bugs | Hunts, fixes, and hunts again until clean |

It needs a cloud model. Changes reach your folder only after the tests pass, and can be undone.
The office on screen shows each agent; click anyone or anything to read it. Each agent's
instructions are short files in `skills/roles/`, which you can edit.

Autopilot runs code the model wrote, on your computer, without asking first: tests, small
scripts to check behaviour, and your app's web server. Use it on projects you can restore.

## QA testing on its own

With **QA test** ticked (it is by default), a message containing a web address is run as a test, with nothing to approve:

```
Test the cart on https://staging.example.com/cart
```

Latch writes the test cases (or uses yours, if you number them), runs each one, checks every failure a second time, and saves a report with a screenshot per case under `state/reports/`. It opens a test browser if none is running on the debugging port. During a test it has only the browser tools and stays on the site you named; on that site it can click, type and submit anything, so use staging sites and test accounts. Press **Stop** to end it.

## Step by step

Tick **Step by step** under the message box for a long job, or when the model or its context is small. Latch first splits your message into steps and shows them, one per line, for you to change. **Run steps** does them one at a time.

Each step starts fresh: the model sees your request, a short note from each finished step, and only the current step's own messages. A step that takes more than 12 replies is split into smaller ones, and one that still does is noted as not finished. At the end you get the result of every step. Only the notes are carried over, so a step cannot see details an earlier one did not write down. A new message ends the run.

## Using a browser

Latch can use a website itself: open pages, click, type, choose, scroll, and look at a screenshot after each action. Start a test browser with a debugging port and its own profile:

```powershell
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --remote-debugging-port=9222 --user-data-dir="$env:TEMP\latch-test-browser"
```

While that browser is running, chats have the browser tools. Then ask, for example: "Test the cart on https://staging.example.com/cart and report bugs."

- The first action on a site asks you. After that, actions on the same site in that chat run by themselves.
- There is no block on ordering, paying or typing into password boxes: after you approve a site, the model can press anything on it. Use a test site and test accounts.
- After a chat has used the browser, file changes and commands ask again, as after reading the web.
- Use a separate test profile: anything signed in to that browser can be used by the model.
- Screenshots go to the model you chose. A cloud model receives them.
- `LATCH_BROWSER=off` turns the tools off; `LATCH_BROWSER_URL` names another port on this computer.

## Images

Paste or drop an image, or use the **Image** button: up to four PNG, JPEG, GIF or WebP files per message. Large pictures are shrunk first. They are stored in Latch's database with the chat and removed with it.

The model must be able to see images. If Ollama says it cannot, or the service refuses them, Latch tells you and sends the message without them. A cloud model receives your images like the rest of the chat.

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
| `LATCH_PROVIDER` | `ollama` | Provider of the main model. Naming a cloud one here counts as agreeing to use it |
| `LATCH_MODEL` | `qwen3.5:4b` | Model of that provider; it must support tool calling |
| `LATCH_NUM_CTX` | `8192` | Local context window in tokens. Larger needs more memory |
| `GEMINI_API_KEY` and others | (none) | [Cloud keys](docs/MODELS.md#add-a-key) |
| `LATCH_KEYS_FILE` | `state/.env` | File of `NAME=value` keys. If you move it, keep it outside your project folders |
| `LATCH_CUSTOM_URL` | `http://localhost:1234/v1` | Address of your own server |
| `LATCH_CUSTOM_KEY` | (none) | Key for your own server, if it needs one |
| `LATCH_TEMPERATURE` | `0.3` | For Ollama, Groq, Mistral and your own server. Lower is steadier |
| `LATCH_THINK` | off | `on` lets the model reason first: slower, sometimes better |
| `LATCH_MAX_STEPS` | `200` | Steps before a reply pauses, from 1 to 200 |
| `LATCH_KEEP_ALIVE` | `5m` | How long the model stays loaded after a reply |
| `LATCH_COMMANDS` | on | `off` stops the model from asking to run commands |
| `LATCH_COMMAND_TIMEOUT` | `120` | Seconds before a command is stopped |
| `LATCH_WEB` | on | `off` stops the model from asking to read or search the web |
| `LATCH_SEARCH` | first key found | `ollama`, `tavily` or `brave` |
| `LATCH_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama address. `localhost` is read as `127.0.0.1`; for an Ollama that listens only on IPv6, write `http://[::1]:11434` |
| `AGENT_HOST` | `127.0.0.1` | Address to listen on |
| `AGENT_PORT` | `8080` | Port to listen on |
| `AGENT_DB_PATH` | `state/agent.db` | Database location |
| `AGENT_MCP_CONFIG` | `mcp_servers.json` | MCP server list |
| `AGENT_ALLOWED_HOSTS` | (none) | Extra host names to accept, comma separated |
| `FLASK_SECRET_KEY` | generated in `state/` | Session cookie key |

On a laptop battery, `LATCH_KEEP_ALIVE=30s` unloads the model soon after each reply.

### Speed with a local model

- Ollama reuses what it read last time when a request starts the same way, so most model calls in a reply only read what is new. Latch keeps the start of its requests steady for this.
- When you start typing, Latch has Ollama load the model and read the chat so far (at most once a minute). After the model had been unloaded, this brought the first reply's start from about 9 seconds to 0.4.
- The start of each request stays the same through a chat: the task list goes at the end, and the project map is kept until files are added, removed or renamed. After approving a change in a 21,000-token chat, the next call read its prompt in 0.12 seconds instead of 8.4.
- A larger context means less is trimmed. `qwen3.5:4b` needs little memory for it: on an 8 GB card, 3.3 GB at 8k, 4.1 GB at 32k and 5.2 GB at 64k, all at full speed. At 128k it no longer fits and writes about ten times slower. Choose the size in **Panel > Model**.
- Reading a long chat from scratch is still slow, about 2,300 tokens a second, so a 50,000-token chat takes about 20 seconds after Ollama has forgotten it.
- Each call reports how long Ollama spent reading the prompt, writing and loading.

## Known limitations

- **Small models make mistakes.** Expect wrong or incomplete edits, and read each diff.
- **Cloud providers are barely tested live.** Their clients are tested against stand-in servers that follow the documented formats. Against a real service, only short tool-use checks with two Gemini models have been run, and no coding task.
- **Search services are untested live.** Images have been tried only with the default local model.
- **Web pages can steer a small model.** In tests, `qwen3.5:4b` often did what text planted on a page told it to. Latch asked first every time, so read what you approve.
- **Simple page reading.** A page that builds itself with JavaScript may show little text. System proxy settings are not used.
- **Only Latch's web tools count as the web.** An MCP tool or a command that downloads something does not make a chat ask again.
- **A review is advice.** The reviewer sees only the request and the diff, and can be wrong.
- **Commands are not sandboxed.** An approved or allowed command can do anything your user account can. Read it first.
- **Exact commands only.** An always-allowed command asks again if even one character differs.
- **Messages wait for the step.** A message sent during a reply is read after the current model call or command, not during it.
- **The plan is the last reply.** Latch cannot tell a plan from a question, so read it before you start it.
- **The task list is the model's own account.** A small model may skip it or forget to mark a task done. **Dismiss** removes it.
- **No background programs.** A command is stopped at the time limit, so Latch cannot keep a development server running.
- **Very large projects.** File lists stop at 20,000 files. Search still covers every file.
- **One file at a time.** Latch cannot delete or rename folders. Undoing a move leaves any folder it created.
- **Read each deletion.** A small model can ask to delete the wrong file. Latch asks every time, and **Undo** brings it back.
- **Renames may leave old names behind.** Ask for the references to be updated too: `qwen3.5:4b` did not always do it unasked.
- **Token counts are estimates** when deciding what to trim.
- **The access code is not a login.** It stops other programs from simply calling Latch, but a program running as you can still read your files, the window Latch prints the link in, or your browser. Do not expose Latch to a network.
- **Secrets are recognized by file name.** A password written inside an ordinary file can still be read by the model.
- **One `.gitignore`.** Only the file in the project's top folder is followed.
- **Task engine not connected.** The background task code in `core/execution` is not used by the app.

See the [roadmap](ROADMAP.md) for what comes next, and [SECURITY.md](SECURITY.md) for the security model.

## Project layout

```text
app.py              Web app and API
templates/          User interface
core/agent/         Agent loop, tools, memory, system prompt
core/aci/           File access, search, diffs, safety checks
core/web/           Safe page reading and search
core/mcp/           MCP protocol, client, server, manager
core/inference/     Model clients and job roles
core/context/       Token estimates and tool registry
core/storage/       Database models
static/vendor/      Display libraries for the page (see its README)
core/execution/     Task engine (not yet connected)
mcp_servers/        Example MCP server
evals/              Coding tasks that measure success with a real model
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

### Benchmark

With Ollama running, measure how often the real model completes a set of coding tasks:

```powershell
python evals/run.py --repeat 2
```

It works in temporary folders, approves changes there automatically and saves details to `evals/results/`. Use it to compare models or settings; add `--provider` and `--model` to try a cloud model, which may cost money. The tasks are small, so a high score does not show how Latch handles a large project.

## License

[MIT](LICENSE)
