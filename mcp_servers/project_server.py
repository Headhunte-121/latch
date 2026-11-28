"""
Example MCP server: two small tools scoped to one project folder.

    workspace_stats  read-only: file counts and sizes by extension
    append_note      writes:    appends a line to NOTES.md

Run by the harness (see mcp_servers.json). Copy this file to start your own server.
"""
import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.aci.sandbox import list_workspace_files, resolve_safe_path, validate_workspace  # noqa: E402
from core.mcp.server import McpServer  # noqa: E402


def build_server(root: Path) -> McpServer:
    server = McpServer("project", "1.0.0", instructions="Tools for the current project folder.")

    @server.tool(
        "workspace_stats",
        "Count the project's files and total size, grouped by file extension.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        annotations={"readOnlyHint": True},
    )
    def workspace_stats() -> str:
        files = list_workspace_files(root)
        if not files:
            return "The project folder has no files."
        counts = Counter(Path(f["path"]).suffix.lower() or "(none)" for f in files)
        lines = [f"{len(files)} files, {sum(f['size'] for f in files)} bytes"]
        lines += [f"{extension}: {count}" for extension, count in counts.most_common()]
        return "\n".join(lines)

    @server.tool(
        "append_note",
        "Append one timestamped line to NOTES.md in the project folder.",
        {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "The note to add"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    )
    def append_note(text: str) -> str:
        note = " ".join(text.split())
        if not note or len(note) > 1000:
            raise ValueError("Note must be 1 to 1000 characters")
        target = resolve_safe_path(root, "NOTES.md", must_exist=False)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(f"- {stamp} {note}\n")
        return f"Added to NOTES.md: {note}"

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Project folder the tools may access")
    options = parser.parse_args()
    build_server(validate_workspace(options.root)).serve_stdio()
