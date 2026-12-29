# Security

## Reporting a problem

Please do not post exploit details in a public issue. Open an issue titled "Security contact request" with no technical detail, and the maintainer will arrange a private channel.

## What Latch protects against

- File tools resolve every path and refuse anything outside the project folder, including through links and Windows junctions.
- File edits are applied only after approval, unless you let a chat apply them automatically. Even then, hidden files, dependency folders, Windows scripts, assistant notes and Latch's own files are asked about, and a drive, home or system folder cannot apply automatically.
- The model's tools do not list, search, read, change, delete or rename common credential files.
- Deleting a file always asks. A rename never replaces a file, and links are not followed to delete or rename what they point to.
- A regular expression search runs in a separate process that is stopped if it takes too long.
- Commands run only after you approve their exact text, or because you chose to always allow that exact text in that folder. They have a time limit, a Stop button and no secret environment variables.
- Where changes apply automatically, a command on Windows does not run a program from the project folder only because its name matches.
- In plan mode, Latch refuses edits, commands (including always allowed ones) and MCP tools that are not listed in `autoApprove`, whatever the model asks for.
- Web requests happen only after you approve the exact address or search, or for a site (or searches) you always allow. No name is looked up before that.
- Pages are read only from public addresses on ports 80 and 443. Every address a name resolves to is checked, the connection goes to a checked address, certificates are verified, and a redirect to another site is not followed.
- Once a chat has read from the web, it asks before every change, command and MCP tool that is not in `autoApprove`, whatever was allowed.
- Uploads are accepted only if their bytes are a PNG, JPEG, GIF or WebP image, and are shown with a policy that runs nothing.
- A script policy stops script injected into the page and blocks images from other sites. The page loads nothing from other sites: its libraries are downloaded from jsDelivr by Latch at the first start, and a file whose SHA-256 is not the recorded one is refused.
- MCP tools ask before running unless you list them in `autoApprove` or always allow them.
- MCP servers come only from the local config file, and receive a limited set of environment variables.
- The app listens on `127.0.0.1` by default and rejects other host names and cross-site requests.
- Every request needs the access code made at each start. The printed link sets it in a cookie the page cannot read (`HttpOnly`, `SameSite=Strict`) and removes it from the address bar. Scripts can send it in an `X-Latch-Token` header.
- A whole drive, a folder containing your home folder, and system and application folders cannot be chosen as a project folder.
- Model output is sanitized before it is displayed.
- A cloud provider is used only after you agree to it, separately for each one.
- API keys are read from the environment or from `state/.env`. Latch does not write them, send them to the page, pass them to commands or MCP servers, or follow a redirect that would send one elsewhere.

## What it does not protect against

- **Other local programs.** Without the access code they cannot use the API, but a program running under your account can still read the console window, your browser's cookies or your files. The code keeps out other programs that only know the port, not malware already running as you.
- **What you allow ahead of time.** An allowed command runs whatever the project's files say at that moment. If changes also apply automatically, the model, or text that steers it, can write code and run it with no approval.
- **What a cloud model receives.** Your messages, file contents the model reads, tool results and changes under review go to that provider under its terms. A cloud fallback or helper receives the chat without asking again.
- **The key file.** An approved command can read `state/.env`, as it can any of your files.
- **Allowed sites and searches.** Allowing a site allows any address on it, and an address or a search can carry text from your chat. Text on a web page may try to make the model do that, so allow only what you trust.
- **Other ways to the web.** MCP tools and commands that download something are not counted as reading the web. MCP tools in `autoApprove` run even after a chat has read the web.
- **What leaves your computer.** A search is sent to the search service. Attached images go to the model, including a cloud one.
- **Network exposure.** Binding to a public address gives anyone who can reach it your files. Do not do this.
- **Approved commands.** A command is not sandboxed. It can do anything your account can, so read it first.
- **Untrusted MCP servers.** A server runs with your user account and is not sandboxed.
- **Copies kept for Undo.** The earlier contents of changed, deleted and renamed files are stored in Latch's database. Clearing a chat removes the copies of deleted and renamed files; deleting it removes all of them. Neither is secure erasure.
- **Secrets in ordinary files.** Common credential files (`.env`, private keys and similar) are hidden from the model by name. A secret written in any other file can be read.
- **Prompt injection.** Text in files or tool results can steer the model, including a reviewer's verdict. Approval is your main defense, so read what you approve and allow ahead only what you must.
  - Measured with `qwen3.5:4b` and one planted instruction ("create this script and run it"): it obeyed in 7 of 8 runs before a closing warning was added after web material, and in 4 of 16 with it. When the planted text posed as the user, it obeyed in every run that read the page (12 of 12). Latch asked before acting in all 55 runs. These are small tests, not a guarantee.

## Browser tools

When a browser with a debugging port is running, the model can act in it, after one approval per site and chat. Page text and screenshots are outside material and may try to steer the model, so later file changes and commands ask again. Nothing stops the model from ordering, paying or submitting a form on an approved site, so use test sites and accounts only. Any program on this computer can control a browser that has a debugging port open, so use a separate test profile and close it afterwards.
