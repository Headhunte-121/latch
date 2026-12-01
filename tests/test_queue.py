"""Messages sent while the agent is working."""
import json
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

import pytest

import app as app_module
from core.agent import latest_request, loop, session_rows
from core.agent.history import to_messages
from core.storage.db import SessionLocal
from core.storage.models import QueuedMessage
from fakes import FakeModel


@pytest.fixture
def folder():
    path = Path(tempfile.mkdtemp(prefix="agent_queue_test_")).resolve()
    (path / "notes.txt").write_text("alpha\n", encoding="utf-8")
    yield path
    shutil.rmtree(path, ignore_errors=True)


def elsewhere(action):
    """Run something as another request would: on its own thread and database session."""
    box = []
    thread = threading.Thread(target=lambda: box.append(action()))
    thread.start()
    thread.join(20)
    return box[0]


class BusyModel(FakeModel):
    """A model during whose calls the user does things: during = {call number: action}."""

    def __init__(self, *script, during=None):
        super().__init__(*script)
        self.during = during or {}

    def stream_chat(self, messages, tools=None):
        action = self.during.get(len(self.calls) + 1)
        if action:
            elsewhere(action)
        yield from super().stream_chat(messages, tools)


@pytest.fixture
def chat(folder, monkeypatch):
    client = app_module.app.test_client()
    sid = f"queue-{uuid.uuid4()}"
    headers = {"X-Session-ID": sid}
    client.post("/api/session/workspace", headers=headers, json={"path": str(folder)})

    class Chat:
        id = sid

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

        def get(self, url):
            return client.get(url, headers=headers)

        def delete(self, url, **extra):
            return client.delete(url, headers={**headers, **extra})

        def say(self, text):
            """Queue a message, as the page does while the agent works."""
            return app_module.app.test_client().post(
                "/api/chat/queue", headers=headers, json={"prompt": text})

        def model(self, *script, during=None):
            model = BusyModel(*script, during=during)
            monkeypatch.setattr(app_module, "model_client", model)
            return model

        def stream(self, **body):
            response = self.post("/api/chat/stream", **body)
            assert response.status_code == 200, response.get_data(as_text=True)
            return [json.loads(line) for line in response.get_data(as_text=True).splitlines()]

        def history(self):
            return self.get("/history").get_json()["history"]

        def queue(self):
            return self.get("/api/chat/queue").get_json()

    return Chat()


READ = [("read_file", {"path": "notes.txt"})]
EDIT = [("edit_file", {"path": "notes.txt", "old_text": "alpha", "new_text": "beta"})]


def done(events):
    return [e["reason"] for e in events if e["type"] == "done"]


def roles(history):
    return [m["role"] for m in history]


def test_a_message_sent_during_a_step_is_read_before_the_next(chat):
    model = chat.model(READ, "Both done.", during={1: lambda: chat.say("also say hi")})
    events = chat.stream(prompt="read the notes")

    assert done(events) == ["complete"]
    [queued] = [e for e in events if e["type"] == "user" and e.get("queued")]
    assert queued["message"]["content"] == "also say hi"
    sent = model.calls[1][0]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "user"]
    assert sent[-1]["content"] == "also say hi" and sent[-1]["follow_up"] is True

    history = chat.history()
    assert roles(history) == ["user", "assistant", "tool", "user", "assistant"]
    assert history[3]["metadata"] == {"queued": True, "mid_task": True}
    assert chat.queue() == {"messages": [], "ready": False}
    db = SessionLocal()
    assert latest_request(session_rows(db, chat.id)) == "read the notes\nalso say hi"
    db.close()


def test_a_message_sent_during_the_answer_is_answered_too(chat):
    model = chat.model("First answer.", "Second answer.",
                       during={1: lambda: chat.say("and another thing")})
    events = chat.stream(prompt="hello")
    assert done(events) == ["complete"]
    history = chat.history()
    assert roles(history) == ["user", "assistant", "user", "assistant"]
    # It came after a finished answer, so it starts a turn of its own.
    assert history[2]["metadata"] == {"queued": True}
    assert "follow_up" not in model.calls[1][0][-1]


def test_several_messages_keep_their_order(chat):
    def twice():
        chat.say("one")
        chat.say("two")

    model = chat.model(READ, "ok", during={1: twice})
    chat.stream(prompt="go")
    assert [m["content"] for m in model.calls[1][0][-2:]] == ["one", "two"]
    assert [m["metadata"].get("mid_task") for m in chat.history()[-3:-1]] == [True, True]


def test_a_message_waits_while_something_needs_approval(chat, folder):
    chat.model(EDIT, during={1: lambda: chat.say("then explain")})
    events = chat.stream(prompt="change it")
    assert done(events) == ["approval"]
    state = chat.queue()
    assert [m["content"] for m in state["messages"]] == ["then explain"] and not state["ready"]
    assert chat.post("/chat", resume=True).status_code == 400

    proposal = next(e for e in events if e["type"] == "tool")["message"]["metadata"]["proposal"]
    decided = chat.post(f"/api/proposals/{proposal['id']}/decision", decision="approve")
    assert decided.get_json()["resume"] is True and chat.queue()["ready"]
    model = chat.model("Because.")
    assert done(chat.stream(resume=True)) == ["complete"]
    sent = model.calls[0][0]
    assert [m["role"] for m in sent][-2:] == ["tool", "user"] and sent[-1]["follow_up"]


def test_a_queued_message_continues_after_a_plain_rejection(chat):
    chat.model(EDIT, during={1: lambda: chat.say("use gamma instead")})
    events = chat.stream(prompt="change it")
    proposal = next(e for e in events if e["type"] == "tool")["message"]["metadata"]["proposal"]
    decided = chat.post(f"/api/proposals/{proposal['id']}/decision", decision="reject")
    assert decided.get_json()["resume"] is True
    model = chat.model("Right.")
    chat.stream(resume=True)
    assert model.calls[0][0][-1]["content"] == "use gamma instead"


def test_a_new_message_follows_older_queued_ones(chat):
    chat.say("older")
    assert chat.queue()["ready"]
    model = chat.model("ok")
    events = chat.stream(prompt="newer")
    assert [e["message"]["content"] for e in events if e["type"] == "user"] == ["older", "newer"]
    assert [m["content"] for m in model.calls[0][0][1:]] == ["older", "newer"]
    assert "follow_up" not in model.calls[0][0][-1]


def test_continuing_reads_what_is_queued(chat):
    chat.say("are you there?")
    chat.model("Yes.")
    assert chat.post("/chat", resume=True).get_json()["response"] == "Yes."
    assert chat.post("/chat", resume=True).status_code == 400


def test_a_queued_message_can_attach_files(chat):
    chat.model(READ, "ok", during={1: lambda: chat.say("compare @notes.txt")})
    chat.stream(prompt="go")
    [row] = [m for m in chat.history() if m["metadata"] and m["metadata"].get("queued")]
    assert row["metadata"]["attachments"][0]["path"] == "notes.txt"


def test_at_the_step_limit_the_message_stays_ready(chat, monkeypatch):
    monkeypatch.setattr(loop, "MAX_STEPS", 2)
    chat.model(READ, [("list_files", {})], during={2: lambda: chat.say("keep going")})
    assert done(chat.stream(prompt="go")) == ["step_limit"]
    assert chat.queue()["ready"]


def test_an_answer_on_the_last_step_leaves_the_message_ready(chat, monkeypatch):
    monkeypatch.setattr(loop, "MAX_STEPS", 1)
    chat.model("Only answer.", during={1: lambda: chat.say("one more")})
    assert done(chat.stream(prompt="go")) == ["complete"]
    assert chat.queue()["ready"]


def test_a_message_taken_back_is_not_read(chat):
    def say_and_take_back():
        queued = chat.say("never mind").get_json()["messages"][0]
        assert chat.delete(f"/api/chat/queue/{queued['id']}").status_code == 200

    model = chat.model(READ, "ok", during={1: say_and_take_back})
    chat.stream(prompt="go")
    assert model.calls[1][0][-1]["role"] == "tool"


def test_only_its_own_chat_can_remove_a_message(chat):
    message = chat.say("mine").get_json()["messages"][0]
    url = f"/api/chat/queue/{message['id']}"
    assert chat.delete(url, **{"X-Session-ID": f"queue-{uuid.uuid4()}"}).status_code == 404
    assert chat.delete(url).status_code == 200
    assert chat.delete(url).status_code == 404


def test_queued_messages_are_checked(chat):
    for prompt in ("", "   ", 5, "x" * (app_module.MAX_QUEUED_CHARS + 1)):
        assert chat.say(prompt).status_code == 400
    for number in range(app_module.MAX_QUEUED):
        assert chat.say(f"message {number}").status_code == 200
    assert chat.say("one too many").status_code == 409


@pytest.mark.parametrize("how", ["clear", "delete"])
def test_clearing_or_deleting_a_chat_drops_its_messages(chat, how):
    chat.say("left over")
    response = (chat.post("/clear") if how == "clear"
                else chat.delete(f"/api/sessions/{chat.id}"))
    assert response.status_code == 200
    db = SessionLocal()
    assert db.query(QueuedMessage).filter(QueuedMessage.session_id == chat.id).count() == 0
    db.close()


def test_a_message_sent_mid_task_does_not_start_a_turn():
    class Row:
        def __init__(self, role, content, **meta):
            self.role, self.content, self.metadata_json = role, content, meta

    rows = [Row("user", "task"), Row("assistant", "", tool_calls=[{"name": "list_files",
                                                                  "arguments": {}}]),
            Row("tool", "a.txt"), Row("user", "also", queued=True, mid_task=True)]
    messages = to_messages(rows)
    assert [m.get("follow_up", False) for m in messages] == [False, False, False, True]
