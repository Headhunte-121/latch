# Architectural Decision Records (ADRs)

## ADR-001: The Harness Owns State; Model is Stateless Reasoning Engine
- **Status**: Accepted
- **Context**: Relying on conversation history in chat transcripts as the system of record causes drift, token explosion, inability to recover from restarts, and model hallucinations.
- **Decision**: All task lifecycles, session identities, approvals, tool outputs, and checkpoints are stored in SQLite and structured files. Fresh, minimal contexts are assembled per call.

## ADR-002: Modular Monolith on Flask
- **Status**: Accepted
- **Context**: Premature distribution (microservices, Celery/RabbitMQ, vector databases) introduces unnecessary operational complexity for a local-first system.
- **Decision**: Keep the harness as a clean modular monolith using Flask, SQLite via SQLAlchemy, and Python standard libraries. Ensure clean interfaces so components can be evolved or swapped independently.

## ADR-003: Explicit Workspace Boundaries & Path Confinement
- **Status**: Accepted
- **Context**: Autonomous agents must not have unrestricted access to the user's filesystem, credentials, or system directories.
- **Decision**: Every session is bound to an explicit workspace path. All file tools resolve paths strictly within the workspace root, checking for path traversal (`..`), symlink escapes, and file size limits (5 MB).

## ADR-004: Approval-Gated Modifications with Cryptographic Hash Binding
- **Status**: Accepted
- **Context**: AI models should not write directly to codebases without explicit user review.
- **Decision**: File edits are saved as proposals with unified diffs. The approval is bound to `(session_id, workspace, file_path, content_hash)`. Edits are only applied upon explicit user approval. Rejections leave disk contents completely untouched.

## ADR-005: Native Windows Explorer Folder Selection
- **Status**: Accepted
- **Context**: Typing Windows paths manually into web inputs is error-prone and clunky.
- **Decision**: Provide native Windows Explorer folder selection via an isolated subprocess calling the OS GUI dialog (`askdirectory` with `-topmost`), returning the exact absolute path to the UI and setting the workspace automatically. Also provide direct "Open in Explorer" via `os.startfile`.

## ADR-006: A Model per Job, Local by Default
- **Status**: Accepted
- **Context**: A small local model is private and free but weak. Cloud models are stronger, cost money or have low free limits, and receive the user's code. Different jobs need different strength.
- **Decision**: Four jobs (main, fallback, reviewer, helper) each name a provider and model; only main is required and it defaults to Ollama. A cloud provider is used only after the user agrees to it, keys come from the environment or a hand-edited file and never pass through the web page, and provider clients use the standard library only.

## ADR-007: Approval May Be Given Ahead of Time
- **Status**: Accepted (extends ADR-004)
- **Context**: Approving every step is slow for longer tasks, but anything that skips approval can be abused by a mistaken model or by text that steers it.
- **Decision**: Asking is the default. A chat may apply file changes automatically, and a folder may always allow a command (by its exact text) or an MCP tool. There is no mode that allows every command. Files that run by themselves, set up tools, instruct the assistant or belong to Latch are still asked about, and drive, home and system folders cannot apply automatically. Once something in a reply waits, everything after it waits. Applied changes are stored with their diff and can be undone.

## ADR-008: Plan Mode Is Enforced by the App
- **Status**: Accepted (extends ADR-007)
- **Context**: Asking a model to "only plan" is not a safeguard: small models ignore it, and text in a file can steer them.
- **Decision**: Plan mode is a permission mode. The app offers no changing tools, refuses them if called anyway, and runs only MCP tools the user listed in `autoApprove`. The plan is an ordinary reply, so it works with any model. Only a finished reply written in plan mode can be started, and starting it repeats the plan in the new request so that it survives context trimming.

## ADR-009: The Web Is Asked for, and Not Trusted
- **Status**: Accepted (extends ADR-007)
- **Context**: Reading documentation helps a model a great deal, but an address or search can carry data away, a request can be aimed at services on the user's own machine or network, and a page can carry instructions meant for the model.
- **Decision**: Every request is shown first, unless its site or searching is always allowed. Nothing is looked up before approval. Only public addresses are contacted, on the address that was checked, and redirects to other sites are returned to the model. After a chat reads from the web, changes, commands and tool rules stop applying until the chat is new or cleared. Search uses a service whose key the user provides.

## ADR-010: Deleting and Renaming Are File Changes, Not Commands
- **Status**: Accepted (extends ADR-004 and ADR-007)
- **Context**: A model could delete or move files only through commands, which cannot be previewed or undone, and a command allowed ahead of time shows nothing about what it removes.
- **Decision**: Each is a tool for one file that goes through the same stored, approved and undoable change as an edit. The approval is tied to the file's exact contents. Deleting always asks. A rename may apply automatically only where an edit could, for both paths. Nothing is renamed or restored over an existing file, and credential files are excluded so that renaming cannot be used to read them.

