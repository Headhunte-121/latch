# Contributing

Thanks for taking an interest in Latch.

## Before you start

- For a bug, open an issue with the steps to reproduce it.
- For a larger change, open an issue first so the approach can be agreed.
- For a security problem, follow [SECURITY.md](SECURITY.md) instead.

The [roadmap](ROADMAP.md) lists work that is wanted.

## Setup

```powershell
pip install -r requirements-dev.txt
```

```powershell
python -m pytest
```

## Guidelines

- Keep changes focused: one fix or feature per pull request.
- Add a test for behavior you change.
- Anything that writes files or runs programs must stay behind approval.
- Do not commit `state/`, databases, keys or personal paths.
- Treat model output, file contents and MCP server data as untrusted.
