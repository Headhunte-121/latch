# Security

## Reporting a problem

Please do not post exploit details in a public issue. Open an issue titled "Security contact request" with no technical detail, and the maintainer will arrange a private channel.

## What Latch protects against

- File tools resolve every path and refuse anything outside the project folder, including through links and Windows junctions.
- File edits are applied only after approval.
- MCP tools ask before running unless you list them in `autoApprove`.
- MCP servers come only from the local config file, and receive a limited set of environment variables.
- The app listens on `127.0.0.1` by default and rejects other host names and cross-site requests.
- Model output is sanitized before it is displayed.

## What it does not protect against

- **Other local programs.** The API has no login.
- **Network exposure.** Binding to a public address gives anyone who can reach it your files. Do not do this.
- **Untrusted MCP servers.** A server runs with your user account and is not sandboxed.
- **Secrets in the project folder.** The model can read them.
- **Prompt injection.** Text in files or tool results can steer the model. Approval is your main defense, so read what you approve.
- **CDN libraries.** The page loads scripts from a public CDN without integrity checks.
