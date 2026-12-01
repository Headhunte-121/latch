"""Files the user attached to a message by writing @path."""
import re
from pathlib import Path
from typing import Dict, List, Optional

from core.aci.sandbox import is_secret_file, read_workspace_file, resolve_safe_path

from .history import count_tokens

_MENTION = re.compile(r"(?<![\w@])@([\w./\\-]+)")  # not the "@" of an email address
MAX_FILES = 5


def attached_files(message: str, workspace: Optional[Path], max_tokens: int) -> List[Dict[str, str]]:
    """
    The contents of the project files a message mentions, within a shared size limit.
    Missing files, files outside the project and credential files are left out.
    """
    if not workspace:
        return []
    files: List[Dict[str, str]] = []
    seen = set()
    room = max_tokens
    for mention in _MENTION.findall(message):
        name = mention.rstrip(".")  # a full stop ending the sentence
        try:
            target = resolve_safe_path(workspace, name)
            if target in seen or is_secret_file(target):
                continue
            text = read_workspace_file(workspace, name)
        except (OSError, ValueError):
            continue
        seen.add(target)
        tokens = count_tokens(text)
        if tokens > room:
            text = (text[:int(len(text) * room / tokens)]
                    + "\n[... only the start is attached; use read_file for the rest ...]")
        room -= min(tokens, room)
        files.append({"path": name.replace("\\", "/"), "content": text})
        if len(files) == MAX_FILES or room <= 50:
            break
    return files
