"""
Find the lines of files that match.

This file also runs on its own, as a separate process, for regular expressions: some take
practically forever on the wrong line, and a process can be stopped when that happens. So
it uses only the standard library.
"""
import json
import re
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional

SHOWN_CHARACTERS = 200
BEFORE_MATCH = 40  # kept before a match that is shown from the middle of a long line


def matching_lines(files: Iterable, position: Callable[[str], Optional[int]], limit: int,
                   max_size: int) -> List[Dict[str, Any]]:
    """
    Lines in which `position` finds a match, from `files` given as (full path, shown name).
    Skips binary files and ones over `max_size` bytes.
    """
    found: List[Dict[str, Any]] = []
    for path, name in files:
        try:
            with open(path, "rb") as handle:
                raw = handle.read(max_size + 1)
        except OSError:
            continue
        if len(raw) > max_size or b"\0" in raw[:8192]:
            continue
        lines = raw.decode("utf-8-sig", errors="ignore").splitlines()
        for number, line in enumerate(lines, start=1):
            at = position(line)
            if at is None:
                continue
            # A match far along a long line is shown with the text around it.
            text = line if at < SHOWN_CHARACTERS - BEFORE_MATCH else line[at - BEFORE_MATCH:]
            found.append({"file": name, "line": number, "text": text.strip()[:SHOWN_CHARACTERS]})
            if len(found) >= limit:
                return found
    return found


def main() -> None:
    asked = json.loads(sys.stdin.buffer.read())
    pattern = re.compile(asked["pattern"], re.IGNORECASE)

    def position(line: str) -> Optional[int]:
        match = pattern.search(line)
        return match.start() if match else None

    found = matching_lines(asked["files"], position, asked["limit"], asked["max_size"])
    sys.stdout.buffer.write(json.dumps(found).encode("ascii"))


if __name__ == "__main__":
    main()
