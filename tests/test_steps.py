"""Step by step: the plan waits for the user, and each step starts with a small context."""
import json
import uuid

import pytest

import app as app_module
from core.agent import steps as stepping
from fakes import FakeModel


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.setattr(stepping, "PLAN_TRIES", 1)
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"stepwise-{uuid.uuid4()}"}

    class Chat:
        def model(self, *script):
            self.fake = FakeModel(*script)
            monkeypatch.setattr(app_module, "model_client", self.fake)
            return self.fake

        def stream(self, **body):
            response = client.post("/api/chat/stream", headers=headers, json=body)
            assert response.status_code == 200, response.get_data(as_text=True)
            return [json.loads(line) for line in response.get_data(as_text=True).splitlines()]

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

        def get(self, url):
            return client.get(url, headers=headers).get_json()

    yield Chat()
    app_module.mcp_manager.close_all()


def done(events):
    return [e for e in events if e["type"] == "done"][-1]


def test_the_plan_is_shown_and_nothing_runs(chat):
    model = chat.model("1. Look at the cart\n2) Check the total\n\nThat is all.")
    events = chat.stream(prompt="test the shop", steps=True)
    assert done(events) == {"type": "done", "reason": "steps_planned",
                            "plan": ["Look at the cart", "Check the total"]}
    assert len(model.calls) == 1 and model.calls[0][1] == []
    assert chat.get("/history")["history"][-1]["metadata"]["step_plan"][0] == "Look at the cart"


def test_each_step_starts_fresh_and_keeps_only_notes(chat):
    model = chat.model("1. one\n2. two", "First result.", "Second result.")
    chat.stream(prompt="do the job", steps=True)
    events = chat.stream(run_plan=["edited one", "two"])
    assert done(events)["reason"] == "complete"
    second = model.calls[2][0]
    assert [m["role"] for m in second] == ["system", "user"]
    assert "do the job" in second[1]["content"] and "edited one: First result." in second[1]["content"]
    assert "Your step now (2 of 2): two" in second[1]["content"]
    assert "Second result." in chat.get("/history")["history"][-1]["content"]
    assert [t["status"] for t in chat.get("/api/tasks")["tasks"]] == ["done", "done"]


def test_a_step_that_takes_too_long_is_split_and_carried_on(chat, monkeypatch):
    monkeypatch.setattr(stepping, "CALLS_BEFORE_SPLIT", 1)
    read = [("list_files", {})]
    model = chat.model("1. big", read, "1. small a\n2. small b", read, read, "a done", "b done")
    chat.stream(prompt="job", steps=True)
    events = chat.stream(run_plan=["big"])
    assert done(events)["reason"] == "complete"
    report = chat.get("/history")["history"][-1]["content"]
    assert "small a**: a done" in report and "small b**: b done" in report
    assert len(model.calls) == 7


def test_an_ordinary_message_ends_the_run(chat):
    model = chat.model("1. one", "hello")
    chat.stream(prompt="job", steps=True)
    chat.stream(prompt="never mind, say hello")
    assert model.calls[-1][0][-1]["content"] == "never mind, say hello"


def test_a_plan_of_one_line_is_asked_for_again():
    model = FakeModel("1. only", "1. first\n2. second")
    assert stepping.ask_planner(model, "plan", "job", tries=3) == ["first", "second"]
    assert len(model.calls) == 2


@pytest.mark.parametrize("bad", [[], "one", [1], ["x"] * 201])
def test_unusable_steps_are_refused(chat, bad):
    chat.model()
    assert chat.post("/api/chat/stream", run_plan=bad).status_code == 400


def test_steps_the_user_numbered_are_used_as_written(chat):
    model = chat.model()
    events = chat.stream(prompt="Test the cart.\n1. open it\n2) check the total", steps=True)
    assert done(events)["plan"] == ["open it", "check the total"] and model.calls == []


def test_the_checker_reads_a_verdict():
    assert stepping.check_step(FakeModel("NOT DONE: click Confirm"), "s", "r", "eA==") == "click Confirm"
    assert stepping.check_step(FakeModel("DONE"), "s", "r", "eA==") is None
