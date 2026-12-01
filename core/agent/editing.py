"""
Make file changes from a small model more likely to be right:
  - find the text to replace even when its indentation or trailing spaces differ,
  - show the closest text when there is no match, so the model can copy it,
  - refuse changes that break a file's syntax or replace code with "...".
"""
import ast
import difflib
import json
import re
import tomllib
from pathlib import Path
from typing import List, Optional

MAX_SHOWN_LINES = 30


class EditError(ValueError):
    """The edit cannot be applied. The message tells the model what to do."""


def _indent(line: str) -> str:
    return line[:len(line) - len(line.lstrip())]


def _reindent(actual: List[str], expected: List[str], replacement: List[str]) -> Optional[List[str]]:
    """
    The replacement moved to fit the file, if `actual` equals `expected` apart from
    one common change of indentation. Otherwise None.
    """
    if any(a.strip() != e.strip() for a, e in zip(actual, expected)):
        return None
    filled = [(a, e) for a, e in zip(actual, expected) if e.strip()]
    wanted, given = _indent(filled[0][0]), _indent(filled[0][1])

    def move(line: str) -> Optional[str]:
        if not line.strip():
            return ""
        return wanted + line[len(given):] if line.startswith(given) else None

    # Every line must have moved the same way, or the structure differs.
    if any(move(e.rstrip()) != a.rstrip() for a, e in filled):
        return None
    moved = [move(line) for line in replacement]
    return None if any(line is None for line in moved) else moved


def replace_block(content: str, old: str, new: str) -> str:
    """Replace exactly one occurrence of `old`, tolerating whitespace differences."""
    count = content.count(old)
    if count == 1:
        if not new and old.endswith("\n"):  # deleting lines: take their indentation too
            start = content.index(old)
            line_start = content.rfind("\n", 0, start) + 1
            if not content[line_start:start].strip():
                return content[:line_start] + content[start + len(old):]
        return content.replace(old, new, 1)
    if count > 1:
        raise EditError(f"old_text appears {count} times. Include more surrounding lines so it "
                        "matches once.")

    if old.endswith("\n"):  # compare whole lines
        old = old[:-1]
        new = new.removesuffix("\n")
    old_lines = old.split("\n")
    if not any(line.strip() for line in old_lines):
        raise EditError("old_text is blank.")
    new_lines = new.split("\n") if new else []
    lines = content.split("\n")
    size = len(old_lines)
    starts = range(len(lines) - size + 1)

    # 1. The same lines apart from trailing spaces.
    matches = [(i, new_lines) for i in starts
               if all(lines[i + k].rstrip() == old_lines[k].rstrip() for k in range(size))]
    # 2. The same lines at a different indentation.
    if not matches:
        for i in starts:
            moved = _reindent(lines[i:i + size], old_lines, new_lines)
            if moved is not None:
                matches.append((i, moved))

    if len(matches) == 1:
        start, replacement = matches[0]
        return "\n".join(lines[:start] + replacement + lines[start + size:])
    if matches:
        raise EditError(f"old_text matches {len(matches)} places. Include more surrounding lines "
                        "so it matches once.")
    raise EditError("old_text was not found. " + _closest(lines, old_lines))


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def _closest(lines: List[str], old_lines: List[str]) -> str:
    """Point the model at the most similar part of the file."""
    offset = next(i for i, line in enumerate(old_lines) if line.strip())
    anchor = old_lines[offset].strip()
    # Compare whole blocks only where one line already looks alike.
    candidates = sorted(
        ((_similarity(line.strip(), anchor), i) for i, line in enumerate(lines) if line.strip()),
        reverse=True)[:5]
    wanted = "\n".join(line.strip() for line in old_lines)
    best = None
    for _, i in candidates:
        start = max(0, i - offset)
        block = lines[start:start + len(old_lines)]
        score = _similarity("\n".join(line.strip() for line in block), wanted)
        if best is None or score > best[0]:
            best = (score, start, block)
    if best is None or best[0] < 0.5:
        return "Read the file again and copy the text exactly."
    _, start, block = best
    shown = "\n".join(block[:MAX_SHOWN_LINES])
    return f"The closest text starts at line {start + 1}. Copy it exactly:\n{shown}"


# ---------------------------------------------------------------------------
# Checks on the finished file
# ---------------------------------------------------------------------------
_PARSERS = {".py": ast.parse, ".json": json.loads, ".toml": tomllib.loads}


def _parse_error(parser, text: str) -> Optional[Exception]:
    try:
        parser(text)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return exc
    return None


def syntax_problem(path: str, old: Optional[str], new: str) -> Optional[str]:
    """
    Why the new content should be refused: it would break a Python, JSON or TOML file
    that parsed before, or create a broken one. `old` is None for a new file.
    """
    parser = _PARSERS.get(Path(path).suffix.lower())
    if not parser:
        return None
    error = _parse_error(parser, new)
    if error is None or (old is not None and _parse_error(parser, old) is not None):
        return None
    if isinstance(error, SyntaxError):
        lines = new.split("\n")
        shown = lines[error.lineno - 1] if error.lineno and error.lineno <= len(lines) else ""
        detail = f"{error.msg} at line {error.lineno}: {shown.strip()}"
    else:
        detail = str(error)
    return f"the result would not be valid {Path(path).suffix[1:]}: {detail}"


_COMMENT = re.compile(r"^\s*(?:#|//|/\*|<!--|\{/\*)\s*(.*)$")
_STANDS_IN = re.compile(
    # "... existing code ...", "... rest unchanged"
    r"^(?:\.\.\.|…).*\b(?:unchanged|rest|same|existing|remaining|previous|other|code)\b"
    # "existing methods ..."
    r"|^(?:the )?(?:unchanged|rest of|existing|remaining)\b.*(?:\.\.\.|…)\s*(?:\*/\}?|-->)?$"
    # "rest of the file remains the same"
    r"|^(?:the )?(?:rest of (?:the )?(?:code|file|function|class|methods?)|(?:existing|remaining) code)"
    r"(?: (?:stays|remains|is))?(?: unchanged| the same| here| as before)?[.\s]*(?:\*/\}?|-->)?$",
    re.IGNORECASE)


def added_placeholder(old: str, new: str) -> Optional[str]:
    """A new comment such as "# ... rest of the code" that would stand in for real code."""
    known = {line.strip() for line in old.split("\n")}
    for line in new.split("\n"):
        comment = _COMMENT.match(line)
        if comment and line.strip() not in known and _STANDS_IN.search(comment.group(1)):
            return line.strip()
    return None
