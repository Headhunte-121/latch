"""
What the agent may do without asking. By default, nothing that changes anything.

A chat in plan mode is narrower still: the agent can only look, then say what it would do.

Once a chat has read from the web, nothing changes or runs without asking, whatever was
allowed before: a web page may try to steer the model.

The user can widen the default in two ways:
- A chat can apply file changes automatically. Each one is still shown and can be undone.
- A project folder can have commands and MCP tools that are always allowed. A command
  is matched by its exact text.

Some files are asked about even when changes apply automatically: ones that run by
themselves, set up tools, or instruct the assistant.
"""
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.aci.sandbox import EXCLUDED_DIRS, resolve_safe_path
from core.browser import BROWSER_TOOLS
from core.storage.models import ChatMessage, PermissionRule, SessionModel
from core.web import WEB_TOOLS

from .prompt import INSTRUCTION_FILES

ASK = "ask"
EDITS = "edits"
PLAN = "plan"
MODES = (ASK, EDITS, PLAN)
COMMAND = "command"
TOOL = "tool"
SITE = "site"      # a web site whose pages may be read
SEARCH = "search"  # web searches
_ASKED_AFTER_WEB = (COMMAND, TOOL)

LATCH_FOLDER = Path(__file__).resolve().parents[2]
_SYSTEM_FOLDERS = ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData", "APPDATA")
_NOTES = {name.lower() for name in (*INSTRUCTION_FILES, "CLAUDE.md", "GEMINI.md")}
# Windows runs these when their name is typed, so one could stand in for a real program.
_SCRIPTS = (".bat", ".cmd", ".com", ".exe", ".jse", ".lnk", ".msc", ".ps1", ".vbe", ".vbs",
            ".wsf", ".wsh")


def broad_folder_problem(workspace: Path) -> Optional[str]:
    """Why this folder is too broad to be a project folder, or None."""
    folder = Path(workspace).resolve()
    if folder == Path(folder.anchor) or Path.home().resolve().is_relative_to(folder):
        return "this folder holds a whole drive or your home folder"
    for name in _SYSTEM_FOLDERS:
        value = os.environ.get(name)
        if value and folder.is_relative_to(Path(value).resolve()):
            return "this is a system or application folder"
    return None


def needs_a_look(workspace: Path, path: str) -> bool:
    """True for a file that must be approved even when changes apply automatically."""
    target = resolve_safe_path(workspace, path, must_exist=False)  # links are followed
    if target.is_relative_to(LATCH_FOLDER):
        return True  # Latch's own code, settings and permissions
    parts = target.relative_to(Path(workspace).resolve()).parts
    for part in parts:
        plain = part.rstrip(". ").lower()
        # Windows ignores trailing dots and spaces, and allows "name:stream".
        if plain != part.lower() or ":" in part or plain.startswith(".") or plain in EXCLUDED_DIRS:
            return True
    name = parts[-1].lower() if parts else ""
    return name in _NOTES or name.endswith(_SCRIPTS)


class Permissions:
    """One chat's permissions in its project folder, read afresh each time."""

    def __init__(self, db, session_id: str, workspace: Optional[Path]):
        self.db = db
        self.session_id = session_id
        self.workspace = Path(workspace) if workspace else None

    def mode(self) -> str:
        stored = (self.db.query(SessionModel.permission_mode)
                  .filter(SessionModel.session_id == self.session_id).scalar())
        if stored == PLAN:
            return PLAN  # only narrows, so it holds with or without a folder
        return stored if stored in MODES and self.workspace else ASK

    def planning(self) -> bool:
        return self.mode() == PLAN

    def read_web(self) -> bool:
        """Whether anything from the web is in this chat."""
        rows = (self.db.query(ChatMessage.metadata_json)
                .filter(ChatMessage.session_id == self.session_id, ChatMessage.role == "tool")
                .all())
        return any((meta or {}).get("tool_name") in (*WEB_TOOLS, *BROWSER_TOOLS) and meta.get("status") == "ok"
                   for (meta,) in rows)

    def applies_changes(self) -> bool:
        return (self.mode() == EDITS and broad_folder_problem(self.workspace) is None
                and not self.read_web())

    def may_apply(self, path: str) -> bool:
        return self.applies_changes() and not needs_a_look(self.workspace, path)

    def _rule(self, kind: str, value: str):
        return self.db.query(PermissionRule).filter(
            PermissionRule.workspace == str(self.workspace),
            PermissionRule.kind == kind, PermissionRule.value == value)

    def _has_rule(self, kind: str, value: str) -> bool:
        return bool(self.workspace) and self._rule(kind, value).first() is not None

    def allows(self, kind: str, value: str) -> bool:
        if kind in _ASKED_AFTER_WEB and self.read_web():
            return False
        return self._has_rule(kind, value)

    def allow(self, kind: str, value: str) -> None:
        if self.workspace and not self._has_rule(kind, value):
            self.db.add(PermissionRule(workspace=str(self.workspace), kind=kind, value=value))
            self.db.commit()

    def rules(self) -> List[Dict[str, Any]]:
        if not self.workspace:
            return []
        rows = (self.db.query(PermissionRule)
                .filter(PermissionRule.workspace == str(self.workspace))
                .order_by(PermissionRule.id).all())
        return [{"id": row.id, "kind": row.kind, "value": row.value} for row in rows]

    def forget(self, rule_id: int) -> bool:
        """Remove one of this folder's rules."""
        if not self.workspace:
            return False
        removed = self.db.query(PermissionRule).filter(
            PermissionRule.id == rule_id,
            PermissionRule.workspace == str(self.workspace)).delete()
        self.db.commit()
        return bool(removed)
