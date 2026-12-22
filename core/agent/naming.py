"""A short name for a chat, so that a list of them can be read."""
import re
from typing import Any, List

PROMPT = """Name this request in 2 to 5 plain words, like the label on a folder: what it is about, not what to do first.
Mend spelling. No quotes, no full stop, no "Session" or "Chat". Reply with the name only.
Examples: "Dark mode toggle", "Casio calculator clone", "Login page bugs\""""
LONGEST = 40


def quick_name(text: str) -> str:
    """The first words, for the moment until a real name is there."""
    words = " ".join(str(text or "").split())
    if len(words) <= LONGEST:
        return words[:1].upper() + words[1:]
    cut = words[:LONGEST].rsplit(" ", 1)[0]
    return cut[:1].upper() + cut[1:] + "…"


def clean(reply: str) -> str:
    """The name out of a reply, or "" when there is none in it."""
    lines = [x.strip() for x in re.sub(r"<[^>]{1,40}>", " ", str(reply or "")).split("\n") if x.strip()]
    if not lines:
        return ""
    name = re.sub(r"^(?:name|title|label)\s*:\s*", "", lines[0], flags=re.IGNORECASE).strip(" \"'`*#.–-")
    words = name.split()
    if not words or len(words) > 8 or len(name) > LONGEST + 15:
        return ""  # it answered instead of naming
    return name[:1].upper() + name[1:]


def ask_name(client: Any, text: str) -> str:
    """One small call, without thinking. "" when it fails: a name is never worth an error."""
    for key, value in (("no_thinking", True), ("think", False), ("thinking_budget", None)):
        if hasattr(client, key):
            setattr(client, key, value)
    pieces: List[str] = []
    try:
        for event in client.stream_chat([{"role": "system", "content": PROMPT},
                                         {"role": "user", "content": str(text)[:2000]}], []):
            if event.get("type") == "content":
                pieces.append(str(event.get("text") or ""))
            elif event.get("type") == "done":
                return clean(event.get("content") or "".join(pieces))
            if sum(map(len, pieces)) > 600:
                break
    except Exception:
        return ""
    return clean("".join(pieces))
