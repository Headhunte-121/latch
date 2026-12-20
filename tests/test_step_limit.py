"""A long task pauses after a number of steps, and goes on when the user says so."""
import json
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest

import app as app_module
from core.agent import loop
from core.agent.history import message_tokens
from core.inference.ollama_client import ModelError
from fakes import FakeModel


@pytest.fixture
def folder():
    path = Path(tempfile.mkdtemp(prefix="agent_step_test_")).resolve()
    for number in range(40):
        (path / f"part{number}.txt").write_text(f"part {number} says word{number}\n" * 120,
                                                encoding="utf-8")
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def chat(folder, monkeypatch):
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"steps-{uuid.uuid4()}"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(folder)})

    class Chat:
        def model(self, *script):
            self.fake = FakeModel(*script)
            monkeypatch.setattr(app_module, "model_client", self.fake)
            return self.fake

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

        def stream(self, **body):
            response = self.post("/api/chat/stream", **body)
            assert response.status_code == 200, response.get_data(as_text=True)
            return [json.loads(line) for line in response.get_data(as_text=True).splitlines()]

        def history(self):
            return client.get("/history", headers=headers).get_json()["history"]

    yield Chat()
    app_module.mcp_manager.close_all()


def reads(count, first=0):
    return [[("read_file", {"path": f"part{number}.txt"})]
            for number in range(first, first + count)]


def done(events):
    return [e for e in events if e["type"] == "done"][-1]


def test_the_agent_pauses_and_can_continue(chat, monkeypatch):
    monkeypatch.setattr(loop, "MAX_STEPS", 3)
    chat.model(*reads(3))
    assert done(chat.stream(prompt="read it all")) == {"type": "done", "reason": "step_limit",
                                                       "steps": 3}
    assert chat.history()[-1]["metadata"]["paused"] == 3

    model = chat.model(*reads(1, 3), "All read.")
    events = chat.stream(**{"continue": True})
    assert done(events)["reason"] == "complete"
    assert not [e for e in events if e["type"] == "user"]  # nothing was said for the user
    assert [m["role"] for m in model.calls[0][0]][-1] == "tool"
    assert len([m for m in chat.history() if m["role"] == "user"]) == 1


def test_it_can_pause_again(chat, monkeypatch):
    monkeypatch.setattr(loop, "MAX_STEPS", 2)
    chat.model(*reads(4))
    chat.stream(prompt="go")
    assert done(chat.stream(**{"continue": True}))["reason"] == "step_limit"


def test_a_failed_continue_can_be_tried_again(chat, monkeypatch):
    monkeypatch.setattr(loop, "MAX_STEPS", 2)
    chat.model(*reads(2))
    chat.stream(prompt="go")
    chat.model(ModelError("Cannot reach Ollama."))
    chat.stream(**{"continue": True})
    chat.model("Done.")
    assert done(chat.stream(**{"continue": True}))["reason"] == "complete"


@pytest.mark.parametrize("before", ["nothing", "a finished reply", "a new message"])
def test_there_is_nothing_to_continue_otherwise(chat, monkeypatch, before):
    if before == "a finished reply":
        chat.model("Hello.")
        chat.stream(prompt="hi")
    elif before == "a new message":
        monkeypatch.setattr(loop, "MAX_STEPS", 2)
        chat.model(*reads(2), "Never mind then.")
        chat.stream(prompt="go")
        chat.stream(prompt="never mind")
    response = chat.post("/api/chat/stream", **{"continue": True})
    assert response.status_code == 400 and "nothing to continue" in response.get_json()["error"]


def test_the_limit_can_be_set(chat, monkeypatch):
    monkeypatch.setenv("LATCH_MAX_STEPS", "4")
    chat.model(*reads(4))
    assert done(chat.stream(prompt="go"))["steps"] == 4


@pytest.mark.parametrize("value, expected", [
    ("", loop.MAX_STEPS), ("many", loop.MAX_STEPS), ("0", 1), ("-5", 1), ("5000", 200), ("40", 40),
])
def test_odd_limits(monkeypatch, value, expected):
    monkeypatch.setenv("LATCH_MAX_STEPS", value)
    assert loop.step_limit() == expected


def test_a_full_run_stays_within_a_small_context_window(chat):
    """Every step reads a long file: older results make room, so each request still fits."""
    model = chat.model(*reads(loop.MAX_STEPS))
    assert done(chat.stream(prompt="read every part"))["steps"] == loop.MAX_STEPS == 200
    for messages, tools in model.calls:
        used = sum(message_tokens(m) for m in messages) + len(json.dumps(tools)) / 3.6
        assert used < model.num_ctx * 0.85
    request = model.calls[-1][0][1]["content"]
    assert request.startswith("read every part")  # the request is still there
    assert "earlier steps of this task were left out" in request


def test_old_steps_leave_together_and_keep_each_call_with_its_results():
    from core.agent.history import DROP_STEPS_TOGETHER, KEEP_RECENT_RESULTS, fit_to_budget
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "do it"}]
    for n in range(30):
        messages += [{"role": "assistant", "content": "",
                      "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": f"f{n}"}}}]},
                     {"role": "tool", "tool_name": "read_file", "content": f"text {n} " * 40}]
    fitted, info = fit_to_budget(messages, 2500)
    assert info["dropped_steps"] % DROP_STEPS_TOGETHER == 0 and info["dropped_steps"] > 0
    assert fitted[1]["content"].startswith("do it")
    rest = fitted[2:]
    assert len(rest) == 2 * (30 - info["dropped_steps"]) >= 2 * KEEP_RECENT_RESULTS
    assert all(a["role"] == "assistant" and b["role"] == "tool" for a, b in zip(rest[::2], rest[1::2]))
    assert fitted[-1]["content"] == messages[-1]["content"]
