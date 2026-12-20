"""Check and fix: tests and a reviewer decide whether changed work is finished."""
import json
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest

import app as app_module
from fakes import FakeModel

TEST = "from calc import double\n\ndef test_double():\n    assert double(2) == 4\n"


@pytest.fixture
def chat(monkeypatch):
    folder = Path(tempfile.mkdtemp(prefix="agent_check_")).resolve()
    (folder / "test_calc.py").write_text(TEST, encoding="utf-8")
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"check-{uuid.uuid4()}"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(folder)})
    client.post("/api/permissions", headers=headers, json={"mode": "edits"})

    class Chat:
        def model(self, *script):
            self.fake = FakeModel(*script)
            monkeypatch.setattr(app_module, "model_client", self.fake)
            return self.fake

        def stream(self, **body):
            response = client.post("/api/chat/stream", headers=headers, json=body)
            return [json.loads(line) for line in response.get_data(as_text=True).splitlines()]

    yield Chat()
    app_module.mcp_manager.close_all()
    shutil.rmtree(folder, ignore_errors=True)


def write(body):
    return [("write_file", {"path": "calc.py", "content": body})]


GOOD = "def double(n):\n    return n * 2\n"
BAD = "def double(n):\n    return n + 1\n"


def notices(events):
    return " ".join(e["message"] for e in events if e["type"] == "notice")


def test_failing_tests_go_back_to_be_fixed(chat):
    model = chat.model(write(BAD), "Done.", "PASS", write(GOOD), "Fixed.", "PASS")
    events = chat.stream(prompt="add double to calc.py", verify=True)
    assert "Tests failed." in notices(events) and "Check passed." in notices(events)
    told = [e["message"]["content"] for e in events if e["type"] == "user"][-1]
    assert told.startswith("Latch check:") and "test_double" in told
    assert len(model.calls) == 6


def test_the_reviewer_can_send_it_back(chat):
    chat.model(write(GOOD), "Done.", "PROBLEMS:\n1. no docstring was added as asked",
               write('def double(n):\n    """Twice n."""\n    return n * 2\n'), "Added.", "PASS")
    events = chat.stream(prompt="add double with a docstring", verify=True)
    assert "Check passed." in notices(events)


def test_it_stops_when_nothing_is_changed_to_fix_it(chat):
    model = chat.model(write(BAD), "Done.", "PASS", "I cannot fix it.")
    events = chat.stream(prompt="add double", verify=True)
    assert "nothing was changed" in notices(events) and len(model.calls) == 4


def test_it_is_off_unless_asked(chat):
    model = chat.model(write(BAD), "Done.")
    assert "Checking" not in notices(chat.stream(prompt="add double")) and len(model.calls) == 2


def test_runs_tests_even_when_no_files_changed(chat):
    # calc.py is missing so test_calc.py fails; claiming "All tests pass." with no edits
    # must still trigger the tests and send the failure back to the model.
    model = chat.model("All tests pass.", write(GOOD), "Fixed now.", "PASS")
    events = chat.stream(prompt="make sure double works", verify=True)
    text = notices(events)
    assert "Tests failed" in text and "Check passed." in text
    assert len(model.calls) == 4
