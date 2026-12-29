"""The page's display libraries: only their links are kept here, and the files are fetched at the first start."""
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

from .saving import put_in_place

FOLDER = Path(__file__).parent.parent / "static" / "vendor"


def fetch(folder: Path = FOLDER, timeout: float = 20) -> List[str]:
    """Download the files that are missing. Returns the ones that could not be had; a wrong checksum is refused."""
    links = json.loads((FOLDER / "links.json").read_text(encoding="utf-8"))
    missing = [name for name in links if not (folder / name).is_file()]

    def get(name: str) -> bool:
        try:
            with urllib.request.urlopen(links[name]["url"], timeout=timeout) as answer:
                data = answer.read()
            if hashlib.sha256(data).hexdigest() != links[name]["sha256"]:
                return False
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + ".tmp")
            temp.write_bytes(data)
            put_in_place(temp, target)
            return True
        except OSError:
            return False

    with ThreadPoolExecutor(8) as pool:
        return [name for name, done in zip(missing, pool.map(get, missing)) if not done]
