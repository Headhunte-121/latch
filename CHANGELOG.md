# Changelog

## 0.2.0 (unreleased)

- Replaced the text-based tool parser with Ollama's native tool calling in a multi-step agent loop
- Replies stream live, with tool activity shown as it happens and a Stop button
- The model now receives the conversation, trimmed to an explicit context window
- New `edit_file` tool; `read_file` returns long files in parts
- A proposal is refused if its file changed; line endings and byte order marks are kept
- The agent continues automatically once you approve its request
- `LATCH.md` or `AGENTS.md` project notes are given to the model
- New `LATCH_*` settings for model, context size, thinking and keep-alive
- Model errors return as errors; invalid requests return 400
- Long files are cut by estimated tokens, with a clear note about what is not shown
- Token estimates count digits one by one and adjust to the model's own count
- Steadier settings for code: temperature 0.3 and no presence penalty
- Edits tolerate indentation differences and show the closest text when nothing matches
- Changes that break Python, JSON or TOML syntax, or replace code with "...", are returned to the model
- The model gets a map of files, functions and classes
- Listing and search follow `.gitignore`, skip binary files and never enter folder links
- Credential files are hidden from the model
- Chats are named after their first message
- A benchmark of coding tasks in `evals/`
- Several edits to one file in a reply become a single change to approve
- An approval is refused if the change was updated after it was shown
- A crashed model run is retried once
- A partial file read points to names from your message that are further on
- The model is told when combined edits were applied, so it does not make them again
- The model can ask to run commands and tests; each needs approval and has a time limit
- Applied changes can be undone
- Model and context size can be chosen in the app
- Chats can be renamed and deleted
- Files can be attached to a message with `@`
- A Content Security Policy blocks injected scripts and images from other sites
- Cloud models: Gemini, OpenAI, Anthropic, OpenRouter, Groq, Mistral, DeepSeek and your own OpenAI-compatible server, used only after you agree
- A model for each job: main, fallback, reviewer and helper
- Short rate limits are waited out, and a fallback model takes over when needed
- A second opinion on a proposed change from a reviewer model
- A helper model summarizes earlier turns that no longer fit
- The benchmark accepts `--provider` and `--model`
- A running command shows its output as it arrives and has a Stop button
- A change or command can be rejected with a reason, which the agent then acts on
- Projects with up to 20,000 files are listed (the limit was 500); big folders are summarized for the model
- A chat can apply file changes automatically; hidden files, scripts, assistant notes and Latch's own files still ask
- A command or MCP tool can be always allowed in a folder, and removed again in the Approvals tab
- Messages can be sent while the agent works; it reads them before its next step
- Stop is now its own button beside Send
- Plan mode: the model only reads and replies with a plan, which you can start, asking or applying changes
- A task list the model keeps for longer work, shown above the message box; list updates do not use up steps
- The model can ask to read public web pages, and to search with an Ollama, Tavily or Brave key
- A chat that has read from the web asks before every change and command again
- Images can be pasted, dropped or attached to a message, and are sent to models that can see them
- New dependency: `truststore`, so certificates are checked the way your system does
- Web material ends with a warning not to obey it, and cannot imitate Latch's own notes
- Approval cards in a chat that has read the web remind you to approve only what you asked for
- A long web page points to the lines naming what you asked about
- Colour codes are removed from command output
- The benchmark never approves a web request
- The model can ask to delete or rename a file, and both can be undone; deleting always asks
- Files can be listed by name pattern, and searched by regular expression or within some files
- A reply pauses after 25 steps instead of stopping after 12, with a Continue button; `LATCH_MAX_STEPS` changes the number
- A change that creates a file is refused if a file has appeared there meanwhile
- Plain delete and rename commands are turned back to the file tools, which can be undone
- After a rename the model is shown what still uses the old name
- A plain search that looks like a regular expression is tried as one when nothing matches
- The model is told it may call several tools in one reply, which keeps multi-file changes quick
- Tested with `qwen3.5:4b`: a blocked rename now leads to a question, where it often led to a request to delete the file
- Fixed: the Tools tab listed outdated built-in tools, and a long path made it scroll sideways
- A worker job: the main model can hand reading jobs to another model with `ask_worker`
- Much faster with Ollama on Windows: Latch now connects to 127.0.0.1, because `localhost` waited about two seconds on every call. The benchmark took 70 seconds instead of 230
- While you type, a local model is loaded and reads the chat so far, so the reply starts sooner
- Each model call records how long Ollama spent reading, writing and loading
- The start of each request stays the same through a chat, so Ollama can reuse it after an approval too: the task list moved to the end, and the project map waits for files to be added, removed or renamed
- Local context sizes of 64k and 128k can be chosen
- Fixed: with many tools in one step, results could be trimmed before the model saw them
- Fixed: a connection cut part way through a local reply is reported as a model error
- Fixed: approvals made while a reply was finishing, tool calls stuck after a crash, and requests left approvable after clearing a chat

## 0.1.0

First public version.

- Local web app that connects an Ollama model to one project folder
- File listing, reading, search, and approval-gated edits
- Model Context Protocol client, host and server framework written from the spec
- Example MCP server with two tools
- Chat-first interface with approval, tool and context panels
- Local host and origin checks, sanitized model output
