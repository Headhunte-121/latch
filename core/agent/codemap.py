"""
A compact map of the project: its files, and the functions and classes in each.
It lets a small model go straight to the right file.
"""
import ast
import re
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

from core.aci.sandbox import MAX_LIST_FILES, list_workspace_files, read_workspace_file

MAX_FILES = 60
MAX_NAME_CHARS = 2000        # for all the names together
MAX_NAMES_PER_FILE = 160
MAX_PARSED_SIZE = 200 * 1024

_SCRIPT_SUFFIXES = {".js", ".jsx", ".mjs", ".ts", ".tsx"}
_SCRIPT_NAMES = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\s*\*?|class)\s+([A-Za-z_$][\w$]*)"
    r"|^\s*export\s+(?:const|let)\s+([A-Za-z_$][\w$]*)", re.MULTILINE)


def definitions(path: str, text: str) -> List[str]:
    """Top-level functions and classes (with their methods) defined in a file."""
    suffix = PurePosixPath(path).suffix.lower()
    if suffix in _SCRIPT_SUFFIXES:
        return [a or b for a, b in _SCRIPT_NAMES.findall(text)]
    if suffix != ".py":
        return []
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return []
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    names = []
    for node in tree.body:
        if isinstance(node, functions):
            names.append(node.name)
        elif isinstance(node, ast.ClassDef):
            methods = [n.name for n in node.body
                       if isinstance(n, functions) and not n.name.startswith("__")]
            names.append(f"{node.name}({', '.join(methods)})" if methods else node.name)
    return names


def project_map(workspace: Path, files: Optional[List[Dict[str, Any]]] = None) -> str:
    """One line per file, shallow files first in the cut. Empty for an empty project."""
    if files is None:
        files = list_workspace_files(workspace)
    if not files:
        return ""
    # Shallow paths say the most about a project's shape.
    shown = sorted(files, key=lambda f: (f["path"].count("/"), f["path"]))[:MAX_FILES]
    budget = MAX_NAME_CHARS
    lines = {}
    for entry in shown:
        path, line = entry["path"], entry["path"]
        if budget > 0 and entry["size"] <= MAX_PARSED_SIZE:
            try:
                names = definitions(path, read_workspace_file(workspace, path))
            except (OSError, ValueError):
                names = []
            if names:
                joined = ", ".join(names)
                limit = min(MAX_NAMES_PER_FILE, budget)
                if len(joined) > limit:
                    joined = joined[:limit].rsplit(",", 1)[0] + ", ..."
                line = f"{path}: {joined}"
                budget -= len(joined)
        lines[path] = line
    beyond = "+" if len(files) >= MAX_LIST_FILES else ""  # the listing itself was cut off
    more = (f"\n(and {len(files) - len(shown)}{beyond} more files)"
            if len(files) > len(shown) else "")
    return "\n".join(lines[path] for path in sorted(lines)) + more
