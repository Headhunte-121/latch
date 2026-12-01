"""
Sandboxed workspace filesystem interactions.
Enforces strict boundaries, traversal defense, and size limits.
"""
import codecs
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from . import text_search

# Operational limits
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB max per file
MAX_SEARCH_RESULTS = 100
MAX_PATTERN_LENGTH = 300
MAX_WILDCARDS = 4          # in a file pattern: more can take very long to match
MAX_BRACE_CHOICES = 20     # file patterns that "{a,b}" may stand for
REGEX_SECONDS = 15         # how long a regular expression search may take
MAX_LIST_FILES = 20_000  # beyond this, files are found by searching or by their path
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", "venv", ".venv", "node_modules", ".idea",
                 ".vscode", ".mypy_cache", ".ruff_cache", ".tox"}

# Files that usually hold credentials. The model is never shown them.
_SECRET_NAMES = re.compile(
    r"\.env(\..+)?|.+\.(pem|key|pfx|p12|jks|keystore)|id_(rsa|dsa|ecdsa|ed25519)"
    r"|\.(netrc|npmrc|pypirc)|(credentials|secrets)\.(json|ya?ml|toml)", re.IGNORECASE)
_SECRET_EXAMPLES = re.compile(r".+\.(example|sample|template)", re.IGNORECASE)


def is_secret_file(path: str | Path) -> bool:
    # Windows ignores trailing dots and spaces, and allows "name:stream".
    name = Path(path).name.split(":")[0].rstrip(". ")
    return bool(_SECRET_NAMES.fullmatch(name)) and not _SECRET_EXAMPLES.fullmatch(name)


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


# ---------------------------------------------------------------------------
# .gitignore (the file in the project's top folder)
# ---------------------------------------------------------------------------
def _glob_to_regex(pattern: str) -> str:
    out: List[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        elif pattern[i] == "[" and "]" in pattern[i + 2:]:
            end = pattern.index("]", i + 2)
            body = pattern[i + 1:end].replace("\\", "\\\\")
            out.append("[" + ("^" + body[1:] if body.startswith("!") else body) + "]")
            i = end + 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return "".join(out)


def load_ignore_rules(ws: Path) -> List[Tuple[re.Pattern, bool, bool]]:
    """Rules as (pattern, negated, folders_only), in file order."""
    try:
        text = (ws / ".gitignore").read_text(encoding="utf-8-sig", errors="ignore")
    except OSError:
        return []
    rules = []
    flags = re.IGNORECASE if os.name == "nt" else 0
    for line in text.splitlines():
        line = line.rstrip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:]
        folders_only = line.endswith("/")
        line = line.rstrip("/")
        anchored = "/" in line  # a slash ties the pattern to the top folder
        line = line.lstrip("/")
        if not line:
            continue
        try:
            pattern = re.compile(("" if anchored else "(?:.*/)?") + _glob_to_regex(line), flags)
        except re.error:
            continue
        rules.append((pattern, negated, folders_only))
    return rules


def _is_ignored(rules, relative: str, is_folder: bool) -> bool:
    ignored = False
    for pattern, negated, folders_only in rules:
        if (is_folder or not folders_only) and pattern.fullmatch(relative):
            ignored = not negated  # the last matching rule wins
    return ignored


# ---------------------------------------------------------------------------
# Walking, listing, reading, searching, writing
# ---------------------------------------------------------------------------
def walk_workspace(workspace: str | Path) -> Iterator[Tuple[Path, str]]:
    """
    Yield (path, relative name) for project files in a stable order. Tool and
    dependency folders, ignored paths and links to folders are never entered, and
    links to files outside the project are skipped.
    """
    ws = validate_workspace(workspace)
    rules = load_ignore_rules(ws)
    for folder, folder_names, file_names in os.walk(ws):
        base = Path(folder)
        prefix = "" if base == ws else base.relative_to(ws).as_posix() + "/"
        folder_names[:] = sorted(
            name for name in folder_names
            if name not in EXCLUDED_DIRS
            # A link or junction could lead outside the project.
            and not os.path.islink(base / name) and not os.path.isjunction(base / name)
            and not _is_ignored(rules, prefix + name, True))
        for name in sorted(file_names):
            relative = prefix + name
            item = base / name
            if _is_ignored(rules, relative, False):
                continue
            if item.is_symlink() and not _is_inside(ws, item):
                continue
            yield item, relative


def list_workspace_files(workspace: str | Path, include_secrets: bool = False) -> List[Dict[str, Any]]:
    """List project files within the workspace up to MAX_LIST_FILES."""
    results = []
    for item, relative in walk_workspace(workspace):
        if not include_secrets and is_secret_file(relative):
            continue
        try:
            if not item.is_file():
                continue
            size = item.stat().st_size
        except OSError:
            continue
        results.append({"path": relative, "size": size})
        if len(results) >= MAX_LIST_FILES:
            break

    return sorted(results, key=lambda x: x["path"])


def read_workspace_file(workspace: str | Path, rel_path: str) -> str:
    """Read regular file text content within the workspace."""
    target = resolve_safe_path(workspace, rel_path, must_exist=True)
    try:
        return target.read_text(encoding="utf-8-sig")  # hide a byte order mark
    except UnicodeDecodeError:
        raise ValueError(f"File '{rel_path}' contains non-UTF-8 or binary content and cannot be read as text")


# ---------------------------------------------------------------------------
# Patterns for file names, such as "*.py", "src/" or "tests/**/test_*.{py,js}"
# ---------------------------------------------------------------------------
_BRACES = re.compile(r"\{([^{}]*,[^{}]*)\}")


def _brace_choices(pattern: str) -> List[str]:
    choices = [pattern]
    while any(_BRACES.search(choice) for choice in choices):
        expanded: List[str] = []
        for choice in choices:
            found = _BRACES.search(choice)
            if not found:
                expanded.append(choice)
                continue
            expanded += [choice[:found.start()] + option + choice[found.end():]
                         for option in found.group(1).split(",")]
            if len(expanded) > MAX_BRACE_CHOICES:
                raise ValueError("That file pattern has too many choices in braces.")
        choices = expanded
    return choices


def name_filter(pattern: str) -> Callable[[str], bool]:
    """
    A test for relative file names. Without wildcards, the pattern is a file, a folder or
    a file's name. With them, one containing a slash starts at the project folder and any
    other applies to file names at every depth. Capitals are ignored.
    """
    text = (pattern or "").strip().replace("\\", "/")
    if len(text) > MAX_PATTERN_LENGTH:
        raise ValueError("That file pattern is too long.")
    while text.startswith("./"):
        text = text[2:]
    folder_only = text.endswith("/")
    text = text.strip("/")
    if text in ("", "."):
        return lambda relative: True

    if not any(mark in text for mark in "*?[{"):
        plain = text.lower()

        def named(relative: str) -> bool:
            name = relative.lower()
            return name.startswith(plain + "/") or (not folder_only and (
                name == plain or ("/" not in plain and name.rsplit("/", 1)[-1] == plain)))

        return named

    if len(re.findall(r"\*+", text)) > MAX_WILDCARDS:
        raise ValueError(f"Use at most {MAX_WILDCARDS} wildcards in a file pattern.")
    anchored = "/" in text
    ending = "/.*" if folder_only else ""
    try:
        choices = [re.compile(_glob_to_regex(choice) + ending, re.IGNORECASE)
                   for choice in _brace_choices(text)]
    except re.error as exc:
        raise ValueError(f"That file pattern is not valid: {exc}") from exc

    def globbed(relative: str) -> bool:
        subject = relative if anchored or folder_only else relative.rsplit("/", 1)[-1]
        return any(choice.fullmatch(subject) for choice in choices)

    return globbed


def find_workspace_files(workspace: str | Path,
                         wanted: Callable[[str], bool]) -> Iterator[Tuple[Path, str]]:
    """Project files, other than secret ones, whose relative name `wanted` accepts."""
    for item, relative in walk_workspace(workspace):
        if wanted(relative) and not is_secret_file(relative) and item.is_file():
            yield item, relative


def _regex_matches(files: List[Tuple[str, str]], pattern: str) -> List[Dict[str, Any]]:
    """Run the search in its own process, which is stopped if it takes too long."""
    asked = {"pattern": pattern, "files": files, "limit": MAX_SEARCH_RESULTS,
             "max_size": MAX_FILE_SIZE}
    try:
        done = subprocess.run(
            # -I and -S: nothing from the project or the environment is loaded.
            [sys.executable, "-I", "-S", text_search.__file__],
            input=json.dumps(asked).encode("utf-8"), capture_output=True, timeout=REGEX_SECONDS,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise ValueError("The search took too long. Use a simpler pattern, or narrow it to "
                         "fewer files.") from None
    if done.returncode != 0:
        raise ValueError("The search could not be run with that pattern.")
    return json.loads(done.stdout)


def search_workspace_files(workspace: str | Path, query: str, regex: bool = False,
                           files: str = "") -> List[Dict[str, Any]]:
    """
    Lines of the project's text files that contain `query`, or match it as a regular
    expression, ignoring capitals. `files` narrows which files are searched.
    """
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty")
    if regex:
        if len(query) > MAX_PATTERN_LENGTH:
            raise ValueError("That pattern is too long.")
        try:
            re.compile(query)
        except (re.error, RecursionError, OverflowError) as exc:
            raise ValueError(f"That is not a valid regular expression: {exc}") from exc

    found = find_workspace_files(workspace, name_filter(files))
    if regex:
        listed = [(str(item), relative) for item, relative in found]
        return _regex_matches(listed, query) if listed else []
    wanted = query.lower()

    def position(line: str) -> Optional[int]:
        at = line.lower().find(wanted)
        return None if at < 0 else at

    return text_search.matching_lines(found, position, MAX_SEARCH_RESULTS, MAX_FILE_SIZE)


def apply_approved_file_write(workspace: str | Path, rel_path: str, new_content: str) -> bool:
    """
    Safely write new_content to rel_path in workspace, keeping an existing file's
    line endings and byte order mark. New files use LF.
    MUST only be called after explicit user approval!
    """
    target = resolve_safe_path(workspace, rel_path, must_exist=False)
    newline, bom = "\n", b""
    if target.is_file():
        raw = target.read_bytes()
        if raw.startswith(codecs.BOM_UTF8):
            bom = codecs.BOM_UTF8
        crlf = raw.count(b"\r\n")
        if crlf and crlf * 2 >= raw.count(b"\n"):
            newline = "\r\n"
    text = new_content.removeprefix(codecs.BOM_UTF8.decode("utf-8")).replace("\r\n", "\n")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bom + text.replace("\n", newline).encode("utf-8"))
    return True
