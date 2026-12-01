# Roadmap

Priorities may change. Items are listed roughly in the order they matter. There are no dates.

## 0.1: Foundation

- [x] Chats bound to a project folder
- [x] File listing, reading and search, confined to that folder
- [x] Edits shown as diffs and applied only on approval
- [x] MCP client, host and server framework (stdio, tools)
- [x] Approval and audit log for MCP tool calls
- [x] Local host and origin checks, sanitized model output
- [x] Chat-first interface with light and dark themes

## 0.2: A real agent (current)

- [x] Native tool calling in a multi-step loop
- [x] Streaming replies, tool activity and a Stop button
- [x] Conversation history sent to the model
- [x] Explicit context window, trimmed to fit
- [x] Targeted edits and reading long files in parts
- [x] Refuse to apply a change if the file changed since it was proposed
- [x] Keep each file's line endings
- [x] Continue automatically after approval
- [x] Model errors and bad requests reported as errors
- [x] Measure success on a fixed set of coding tasks with real models
- [x] Forgiving edits, with syntax and placeholder checks
- [x] A map of the project's functions and classes
- [x] Follow `.gitignore` when listing and searching
- [x] Cloud providers, with a model for each job
- [x] Summarize the turns that no longer fit in the context window
- [ ] Test each cloud provider against the real service
- [ ] OpenAI's Responses API, for the models that need it

## 0.3: Safer by default

- [ ] Per-launch access token for the API
- [ ] Block drive roots and system folders as project folders
- [x] Hide credential files such as `.env` from the model
- [x] Content Security Policy that blocks injected scripts
- [ ] Display libraries served locally, so the page works offline
- [x] Choose the model and context size from the interface

## 0.4: More MCP

- [ ] Streamable HTTP transport
- [ ] Resources and prompts
- [ ] Subscriptions and servers that ask the user for input
- [ ] Compatibility testing with third-party servers
- [ ] Stop whole process trees when closing a server on Windows

## 0.5: Longer tasks

- [ ] Fix the task worker and connect it to the app
- [ ] Resume tasks after approval and after restarts
- [x] Run commands and tests, with approval and time limits
- [x] Follow a running command's output, and stop it from the page
- [ ] Keep programs such as a development server running in the background

## 0.6: Everyday comfort

- [x] Reject a change or command with a reason
- [x] List projects with thousands of files
- [x] Permission modes, such as always allowing a command
- [x] Send a message while the agent is working
- [x] Plan mode and a task list
- [x] Web search and page reading
- [x] Attach images
- [x] Test plan mode, tasks, permissions, web pages and images with the local model
- [ ] Test search services against the real services
- [x] Delete and rename files, and search with patterns
- [x] Longer tasks, with a Continue button
- [x] Try deleting, renaming, pattern search and long tasks with the local model

## Ideas for later

- Try a change in a temporary copy and compare test results before applying it
- Warn when a change deletes files, uses the network or weakens tests
- Memory across chats
- Reusable skills
- Search code by meaning with a local embedding model
- Harder benchmark tasks: larger projects and changes across many files
- Reviewing approvals from a phone over a private network
- Linux and macOS support, tested in CI
