# Roadmap

Priorities may change. Items are listed roughly in the order they matter. There are no dates.

## 0.1: Foundation (current)

- [x] Chats bound to a project folder
- [x] File listing, reading and search, confined to that folder
- [x] Edits shown as diffs and applied only on approval
- [x] MCP client, host and server framework (stdio, tools)
- [x] Approval and audit log for MCP tool calls
- [x] Local host and origin checks, sanitized model output
- [x] Chat-first interface with light and dark themes

## 0.2: Reliable conversations

- [ ] Send conversation history to the model
- [ ] Set the context window size explicitly and trim to fit it
- [ ] Parse tool requests strictly, so quoted examples never run
- [ ] Show tool requests as cards instead of raw JSON
- [ ] Refuse to apply a proposal if the file changed since it was made
- [ ] Keep each file's original line endings
- [ ] Report model errors as errors, not as replies
- [ ] Validate request input and return clear 400 responses
- [ ] Replace the keyword guess that attaches file listings to prompts

## 0.3: Safer by default

- [ ] Per-launch access token for the API
- [ ] Block drive roots and system folders as project folders
- [ ] Exclude secret files such as `.env` from the model
- [ ] Content Security Policy, with display libraries served locally
- [ ] Choose the model from the interface

## 0.4: More MCP

- [ ] Streamable HTTP transport
- [ ] Resources and prompts
- [ ] Subscriptions and servers that ask the user for input
- [ ] Compatibility testing with third-party servers
- [ ] Stop whole process trees when closing a server on Windows

## 0.5: Longer tasks

- [ ] Fix the task worker and connect it to the app
- [ ] Resume tasks after approval and after restarts
- [ ] Enforce the token budget when assembling prompts
- [ ] Run tests in the project folder, with approval and time limits

## Ideas for later

- Memory across chats
- Reusable skills
- Automatic summaries of long conversations, keeping the originals
- Reviewing approvals from a phone over a private network
- Linux and macOS support, tested in CI
