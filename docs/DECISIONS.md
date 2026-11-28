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
