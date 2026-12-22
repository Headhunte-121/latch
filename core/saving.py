"""Saving a file whole or not at all, also on Windows, where another program may hold it for a moment."""
import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Any

TRIES = 5


def put_in_place(temp: Path, target: Path, sleep=time.sleep) -> None:
    """Move a finished temporary file over its target, trying again while something else has it open."""
    for turn in range(TRIES):
        try:
            os.replace(temp, target)
            return
        except OSError:
            if turn == TRIES - 1:
                Path(temp).unlink(missing_ok=True)
                raise
            sleep(random.uniform(0.05, 0.25))


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Named after the writer, so two of them never share one.
    temp = path.with_name(f"{path.name}.{os.getpid()}_{threading.get_ident()}.tmp")
    temp.write_text(text, encoding="utf-8")
    put_in_place(temp, path)


def write_json(path: Path, data: Any, **how: Any) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, default=str, **how))


def sweep(folder: Path, older_than: float = 60.0) -> int:
    """Remove temporary files that a crash left behind. Returns how many."""
    gone = 0
    for temp in Path(folder).rglob("*.tmp"):
        try:
            if time.time() - temp.stat().st_mtime > older_than:
                temp.unlink()
                gone += 1
        except OSError:
            pass
    return gone
