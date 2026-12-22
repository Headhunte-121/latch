"""A scripted stand-in for the model, so agent behavior can be tested without one."""
from core.inference.ollama_client import ModelError


class FakeModel:
    """
    Each script entry is one model reply: a string (plain answer), a list of
    (tool_name, arguments) pairs, a ModelError, or a dict overriding the final event.
    """

    def __init__(self, *script, num_ctx=8192):
        self.script = list(script)
        self.num_ctx = num_ctx
        self.model = "fake-model"
        self.calls = []  # (messages, tools) for every request

    def installed_models(self, timeout=2):
        return [self.model]

    def stream_chat(self, messages, tools=None):
        self.calls.append((messages, tools))
        assert self.script, "the model was called more often than expected"
        step = self.script.pop(0)
        if isinstance(step, ModelError):
            raise step
        final = {"type": "done", "content": "", "thinking": "", "tool_calls": [],
                 "stats": {"prompt_tokens": 100, "reply_tokens": 10, "num_ctx": self.num_ctx}}
        if isinstance(step, str):
            final["content"] = step
            middle = max(1, len(step) // 2)
            for part in (step[:middle], step[middle:]):
                if part:
                    yield {"type": "content", "text": part}
        elif isinstance(step, list):
            final["tool_calls"] = [{"name": name, "arguments": args} for name, args in step]
        else:
            final.update(step)
        yield final


def a_testers_reply(user):
    """A tester's reply for tests about something else: the task's files must exist."""
    import re
    path = re.search(r"^(?:Test file:|Your test file) (\S+)", user, re.MULTILINE).group(1)
    files = re.findall(r"^### (\S+)", user, re.MULTILINE)
    return (f"FILE: {path}\n```\nfrom pathlib import Path\n\n\ndef test_stays_the_files_are_there():\n"
            f"    assert all(Path(f).is_file() for f in {files!r})\n```")
