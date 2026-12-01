"""
File changes: writing, deleting and renaming one file, each of which can be undone.

A change is stored as a FileProposal. It is made only if the files are still as they were
when it was proposed, and undone only if they are still as it left them. Nothing is ever
written over a file the change did not know about.
"""
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Tuple

from core.aci.diff import compute_content_hash, generate_diff
from core.aci.sandbox import (MAX_FILE_SIZE, apply_approved_file_write, find_workspace_files,
                              is_secret_file, read_workspace_file, resolve_safe_path,
                              validate_workspace)
from core.aci.text_search import matching_lines

WRITE = "write"
DELETE = "delete"
RENAME = "rename"
MAX_PREVIEW_LINES = 300        # of a deleted file, on its approval card
MAX_PREVIEW_CHARACTERS = 30_000

# Names Windows would change or treat as something else than a file.
_BAD_CHARACTERS = re.compile(r'[<>:"|?*\x00-\x1f]')
_DEVICES = {"con", "prn", "aux", "nul",
            *(f"{port}{number}" for port in ("com", "lpt") for number in range(1, 10))}

MAX_MENTIONS = 5  # lines using a renamed file's old name that the model is shown
# Files that others name without their ending, as in "import utils".
_CODE_ENDINGS = {".py", ".js", ".mjs", ".cjs", ".ts", ".jsx", ".tsx", ".rb", ".php", ".go",
                 ".java", ".kt", ".rs", ".c", ".h", ".cpp", ".hpp", ".cs", ".swift"}

# Plain commands that only delete or rename files.
_DELETING = {"del", "erase", "rm"}
_RENAMING = {"mv", "move", "ren", "rename"}
_PLAIN_FLAGS = {"-f", "-v", "/f", "/q", "/y"}
_MAKE_ONE_FOLDER = re.compile(r"\s*(?:mkdir|md)\s+(?:-p\s+)?(\"[^\"]+\"|[^\s&|<>;\"-][^\s&|<>;\"]*)\s*",
                              re.IGNORECASE)
_SHELL_SYNTAX = re.compile(r"[&|<>;^%$`*?\r\n]")
_COMMAND_WORD = re.compile(r"\"([^\"]*)\"|'([^']*)'|(\S+)")

# What the model and the user are told. {path} is the file, {new} where a rename takes it.
_TEXTS: Dict[str, Dict[str, str]] = {
    WRITE: {
        "waiting": "a change to {path}",
        "applied": "Applied to {path}. Do not make this edit again.",
        "approved": "The user approved the change. {path} was updated; do not make this edit again.",
        "rejected": "The user rejected this change. The file was not modified.",
        "undone": "The user undid this change. {path} is back to how it was before it.",
        "done": "Successfully applied changes to {path}",
        "declined": "Proposal to modify {path} was rejected. File remains untouched.",
        "stale": "{path} changed after this proposal was made, so it was not applied. Ask for the "
                 "change again.",
    },
    DELETE: {
        "waiting": "deleting {path}",
        "applied": "Deleted {path}. Do not delete it again.",
        "approved": "The user approved it. {path} was deleted; do not delete it again.",
        "rejected": "The user rejected deleting {path}. The file is still there.",
        "undone": "The user undid this. {path} is back as it was.",
        "done": "Deleted {path}",
        "declined": "{path} was not deleted.",
        "stale": "{path} changed after this was proposed, so it was not deleted. Ask again.",
    },
    RENAME: {
        "waiting": "renaming {path} to {new}",
        "applied": "Renamed {path} to {new}. No other file was changed.",
        "approved": "The user approved it. {path} is now {new}. No other file was changed.",
        "rejected": "The user rejected renaming {path}. It was not moved.",
        "undone": "The user undid this. The file is at {path} again, not at {new}.",
        "done": "Renamed {path} to {new}",
        "declined": "{path} was not renamed.",
        "stale": "{path} or {new} changed after this was proposed, so nothing was renamed. Ask "
                 "again.",
    },
}


class ChangedSince(ValueError):
    """A file is not as expected, so nothing was done."""


class Taken(ValueError):
    """Something is already where a file would go. `path` is its name in the project."""

    def __init__(self, path: str):
        super().__init__(f"{path} already exists")
        self.path = path


def action_of(proposal) -> str:
    return proposal.action or WRITE  # changes stored before there were other kinds


def text_for(proposal, key: str) -> str:
    return _TEXTS[action_of(proposal)][key].format(path=proposal.file_path, new=proposal.new_path)


def result_for_model(workspace: Path, proposal, key: str) -> str:
    """What the model is told once a change is made."""
    text = text_for(proposal, key)
    if action_of(proposal) == RENAME:
        text += _still_using_the_old_name(workspace, proposal)
    return text


def _still_using_the_old_name(workspace: Path, proposal) -> str:
    """Point to lines that name a renamed file as it was: small models forget to look."""
    old = PurePosixPath(proposal.file_path)
    patterns = [rf"(?<![\w-]){re.escape(old.name)}(?![\w-])"]
    if old.suffix.lower() in _CODE_ENDINGS and len(old.stem) >= 3:
        patterns.append(r"\b(?:import|from|require|include)\b.*"
                        rf"(?<![\w-]){re.escape(old.stem)}(?![\w-])")
    wanted = re.compile("|".join(patterns))

    def position(line: str) -> Optional[int]:
        found = wanted.search(line)
        return found.start() if found else None

    try:
        others = find_workspace_files(workspace, lambda name: name != proposal.new_path)
        found = matching_lines(others, position, MAX_MENTIONS, MAX_FILE_SIZE)
    except (OSError, ValueError):
        return ""  # the rename is done either way
    if not found:
        return ""
    lines = "\n".join(f"{m['file']}:{m['line']}: {m['text']}" for m in found)
    return f"\n[These lines still use the old name. Update the ones that need it:\n{lines}]"


def paths_of(proposal) -> List[str]:
    return [path for path in (proposal.file_path, proposal.new_path) if path]


def digest(proposal) -> str:
    """Ties an approval to exactly what was proposed."""
    action = action_of(proposal)
    if action == WRITE:
        return compute_content_hash(proposal.new_content)
    kept = hashlib.sha256(proposal.old_bytes or b"").hexdigest()
    return compute_content_hash(json.dumps([action, proposal.file_path, proposal.new_path, kept]))


def describe_change(action: str, path: str, new_path: str, data: bytes) -> str:
    """What the approval card and the reviewer are shown for a delete or a rename."""
    if action == RENAME:
        return f"Rename {path} to {new_path}. The contents do not change."
    if not data:
        return "This file is empty."
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = None
    if text is None or "\0" in text:
        return f"A binary file of {len(data):,} bytes. Its contents cannot be shown."
    diff = generate_diff(path, text, "")
    shown = "".join(diff.splitlines(keepends=True)[:MAX_PREVIEW_LINES])[:MAX_PREVIEW_CHARACTERS]
    if shown != diff:
        total = len(text.splitlines())
        shown += (f"\n[The rest is not shown here. The whole file, {total:,} lines and "
                  f"{len(data):,} bytes, would be deleted.]")
    return shown


def current_content(workspace: Path, rel_path: str) -> str:
    """File text, or an empty string if the file does not exist yet."""
    try:
        return read_workspace_file(workspace, rel_path)
    except FileNotFoundError:
        return ""


# ---------------------------------------------------------------------------
# Where a file is, and where it may go
# ---------------------------------------------------------------------------
def relative_name(workspace: Path, target: Path) -> str:
    return target.relative_to(validate_workspace(workspace)).as_posix()


def existing_file(workspace: Path, path: str) -> Path:
    """The file to delete or rename."""
    ws = validate_workspace(workspace)
    target = resolve_safe_path(ws, path, must_exist=False)
    if (ws / path).is_symlink():
        # Deleting through a link would remove the file it points to.
        raise ValueError(f"'{path}' is a link. Ask the user to handle it.")
    if target.is_dir():
        raise ValueError(f"'{path}' is a folder. Only single files can be deleted or renamed.")
    return resolve_safe_path(ws, path, must_exist=True)


def new_location(workspace: Path, new_path: str, source: Path) -> Tuple[str, Path]:
    """
    Where renaming `source` to `new_path` puts it, as (name in the project, full path).
    A folder, or a path ending in a slash, keeps the file's name. Nothing may be there
    already, except the file itself when only the capitals change.
    """
    ws = validate_workspace(workspace)
    given = str(new_path).strip().replace("\\", "/")
    target = resolve_safe_path(ws, given, must_exist=False)  # stays inside the project
    if given.endswith("/") or target.is_dir():
        given = f"{given.rstrip('/')}/{source.name}"
        target = resolve_safe_path(ws, given, must_exist=False)
    typed = Path(given)
    if typed.is_absolute():
        typed = typed.relative_to(ws) if typed.is_relative_to(ws) else Path(target.relative_to(ws))
    for part in typed.parts:
        if part == "..":
            raise ValueError("Give the new path from the project folder, without '..'.")
        if (part != part.rstrip(". ") or _BAD_CHARACTERS.search(part)
                or part.split(".")[0].strip().lower() in _DEVICES):
            raise ValueError(f"'{part}' cannot be used as a file or folder name.")
    # Resolve only the folder, so the name keeps the capitals asked for.
    parent = resolve_safe_path(ws, typed.parent.as_posix(), must_exist=False)
    destination = parent / typed.name
    shown = destination.relative_to(ws).as_posix()
    for folder in destination.parents:
        if folder == ws:
            break
        if folder.is_file():
            raise ValueError(f"{folder.relative_to(ws).as_posix()} is a file, so it cannot hold "
                             "other files.")
    if destination.parent == source.parent and destination.name == source.name:
        raise ValueError(f"{shown} is the file's name already.")
    if os.path.lexists(destination) and not _only_capitals(source, destination):
        raise Taken(shown)
    return shown, destination


def _only_capitals(source: Path, destination: Path) -> bool:
    return (source.parent == destination.parent
            and source.name.lower() == destination.name.lower()
            and os.path.samefile(source, destination))


def tool_instead_of(workspace: Path, command: str) -> Optional[str]:
    """
    How to do with a file tool what a plain delete or rename command would do, or None if
    the command is anything else. A tool shows what will happen and can undo it.
    """
    if _SHELL_SYNTAX.search(command):
        return None
    words = [quoted or single or bare
             for quoted, single, bare in _COMMAND_WORD.findall(command)]
    if len(words) < 2:
        return None
    program = words[0].lower()
    given = [word for word in words[1:] if word.lower() not in _PLAIN_FLAGS]
    if program in _DELETING:
        sources = given
    elif program in _RENAMING and len(given) == 2:
        sources = given[:1]
    else:
        return None
    if not sources or not all(_the_tools_can_take(workspace, source) for source in sources):
        return None
    if program in _DELETING:
        if len(sources) == 1:
            return f"call delete_file with path {sources[0]}"
        return f"call delete_file once for each of: {', '.join(sources)}"
    source, new_path = given
    if program in ("ren", "rename"):  # the second word is a new name in the same folder
        new_path = (Path(source.replace("\\", "/")).parent / new_path).as_posix()
    return f"call rename_file with path {source} and new_path {new_path}"


def folder_to_make(workspace: Path, command: str) -> Optional[str]:
    """The folder a command only creates, if it is a new one inside the project."""
    found = _MAKE_ONE_FOLDER.fullmatch(command)
    if not found or _SHELL_SYNTAX.search(command):
        return None
    folder = found.group(1).strip('"')
    try:
        return None if resolve_safe_path(workspace, folder, must_exist=False).exists() else folder
    except (OSError, ValueError):
        return None


def _the_tools_can_take(workspace: Path, path: str) -> bool:
    try:
        return not is_secret_file(existing_file(workspace, path))
    except (OSError, ValueError):  # a folder, a link, outside the project, too large, ...
        return False


# ---------------------------------------------------------------------------
# Making and undoing a change
# ---------------------------------------------------------------------------
def _unchanged_file(workspace: Path, path: str, data: bytes) -> Path:
    try:
        target = existing_file(workspace, path)
        if target.read_bytes() == data:
            return target
    except (OSError, ValueError):
        pass
    raise ChangedSince(f"{path} has changed")


def _move(workspace: Path, source: Path, new_path: str) -> None:
    try:
        _, destination = new_location(workspace, new_path, source)
    except (OSError, ValueError) as exc:
        raise ChangedSince(str(exc).rstrip(".")) from exc
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.rename(source, destination)


def apply_change(workspace: Path, proposal) -> None:
    """
    Make an approved change. MUST only be called after the user's approval, given now or
    ahead of time. Raises ChangedSince, OSError or ValueError, having changed nothing.
    """
    action = action_of(proposal)
    if action == WRITE:
        # The diff the user approved is only valid against the file it was made from.
        try:
            target = resolve_safe_path(workspace, proposal.file_path, must_exist=False)
            unchanged = (current_content(workspace, proposal.file_path) == proposal.old_content
                         and (proposal.existed is None or target.is_file() == proposal.existed))
        except (OSError, ValueError):
            unchanged = False
        if not unchanged:
            raise ChangedSince(f"{proposal.file_path} has changed")
        apply_approved_file_write(workspace, proposal.file_path, proposal.new_content)
        return
    source = _unchanged_file(workspace, proposal.file_path, proposal.old_bytes)
    if action == DELETE:
        source.unlink()
    else:
        _move(workspace, source, proposal.new_path)


def undo_change(workspace: Path, proposal) -> None:
    """Put things back as they were before an applied change, if nothing has changed since."""
    action = action_of(proposal)
    if action != WRITE and proposal.old_bytes is None:
        raise ChangedSince("The copy of the file was removed when the chat was cleared")
    if action == WRITE:
        target = resolve_safe_path(workspace, proposal.file_path, must_exist=False)
        applied = proposal.new_content.replace("\r\n", "\n").lstrip(chr(0xFEFF))
        if not (target.is_file() and current_content(workspace, proposal.file_path) == applied):
            raise ChangedSince(f"{proposal.file_path} has changed since this was applied")
        if proposal.existed is False:
            target.unlink()  # the change created this file
        else:
            apply_approved_file_write(workspace, proposal.file_path, proposal.old_content)
    elif action == DELETE:
        target = resolve_safe_path(workspace, proposal.file_path, must_exist=False)
        if os.path.lexists(target):
            raise ChangedSince(f"There is something at {proposal.file_path} again")
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "xb") as restored:  # never writes over a file
            restored.write(proposal.old_bytes)
    else:
        moved = _unchanged_file(workspace, proposal.new_path, proposal.old_bytes)
        _move(workspace, moved, proposal.file_path)
