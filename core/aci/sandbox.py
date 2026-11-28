"""
Sandboxed workspace filesystem interactions.
Enforces strict boundaries, traversal defense, and size limits.
"""
from pathlib import Path
from typing import List, Dict, Optional, Any

# Operational limits
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB max per file
MAX_SEARCH_RESULTS = 100
MAX_LIST_FILES = 500
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", "venv", ".venv", "node_modules", ".idea", ".vscode"}


def validate_workspace(workspace_path: Optional[str | Path]) -> Path:
    """Validate that the workspace path exists and is an absolute directory."""
    if not workspace_path or not str(workspace_path).strip():
        raise ValueError("No workspace directory specified")

    ws = Path(workspace_path).resolve()
    if not ws.exists():
        raise FileNotFoundError(f"Workspace directory does not exist: {ws}")
    if not ws.is_dir():
        raise NotADirectoryError(f"Workspace path is not a directory: {ws}")
    return ws


def resolve_safe_path(workspace: str | Path, rel_path: str, must_exist: bool = True) -> Path:
    """
    Resolve rel_path against workspace and ensure it does not escape workspace boundaries.
    Blocks path traversal (../), absolute injections, and symlink escapes.
    """
    ws = validate_workspace(workspace)
    if not rel_path or not str(rel_path).strip():
        raise ValueError("File path cannot be empty")

    raw_path = Path(rel_path)
    if raw_path.is_absolute():
        target = raw_path.resolve()
    else:
        target = (ws / rel_path).resolve()

    # Enforce strict boundary check
    try:
        target.relative_to(ws)
    except ValueError:
        raise PermissionError(f"Access denied: '{rel_path}' escapes workspace boundaries")

    if must_exist:
        if not target.exists():
            raise FileNotFoundError(f"File not found: '{rel_path}'")
        if not target.is_file():
            raise ValueError(f"Path is not a regular file: '{rel_path}'")
        if target.stat().st_size > MAX_FILE_SIZE:
            raise ValueError(f"File '{rel_path}' exceeds maximum size limit of {MAX_FILE_SIZE} bytes")

    return target


def _is_inside(ws: Path, item: Path) -> bool:
    """True if item, after following symlinks and Windows junctions, stays in ws."""
    try:
        item.resolve().relative_to(ws)
        return True
    except (ValueError, OSError):
        return False


def list_workspace_files(workspace: str | Path) -> List[Dict[str, Any]]:
    """List all regular files within the workspace up to MAX_LIST_FILES."""
    ws = validate_workspace(workspace)
    results = []

    for item in ws.rglob("*"):
        parts = item.relative_to(ws).parts
        if any(part in EXCLUDED_DIRS for part in parts[:-1]):
            continue

        if item.is_file() and _is_inside(ws, item):
            rel_str = item.relative_to(ws).as_posix()
            results.append({
                "path": rel_str,
                "size": item.stat().st_size,
            })
            if len(results) >= MAX_LIST_FILES:
                break

    return sorted(results, key=lambda x: x["path"])


def read_workspace_file(workspace: str | Path, rel_path: str) -> str:
    """Read regular file text content within the workspace."""
    target = resolve_safe_path(workspace, rel_path, must_exist=True)
    try:
        return target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"File '{rel_path}' contains non-UTF-8 or binary content and cannot be read as text")


def search_workspace_files(workspace: str | Path, query: str) -> List[Dict[str, Any]]:
    """Search for a case-insensitive query string in all workspace text files."""
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty")

    ws = validate_workspace(workspace)
    q_lower = query.lower()
    matches = []

    for item in ws.rglob("*"):
        parts = item.relative_to(ws).parts
        if any(part in EXCLUDED_DIRS for part in parts[:-1]):
            continue

        if item.is_file() and _is_inside(ws, item):
            if item.stat().st_size > MAX_FILE_SIZE:
                continue
            try:
                content = item.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue

            for idx, line in enumerate(content.splitlines(), start=1):
                if q_lower in line.lower():
                    matches.append({
                        "file": item.relative_to(ws).as_posix(),
                        "line": idx,
                        "text": line.strip()[:200],
                    })
                    if len(matches) >= MAX_SEARCH_RESULTS:
                        return matches

    return matches


def apply_approved_file_write(workspace: str | Path, rel_path: str, new_content: str) -> bool:
    """
    Safely write new_content to rel_path in workspace.
    MUST only be called after explicit user approval!
    """
    target = resolve_safe_path(workspace, rel_path, must_exist=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(new_content, encoding="utf-8")
    return True
