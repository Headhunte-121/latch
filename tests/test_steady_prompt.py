"""
The start of each request stays the same during a chat, so Ollama can reuse what it read.
"""
import json
import uuid
from pathlib import Path

import pytest

import app as app_module
from core.agent import prompt as prompt_module
from core.agent.prompt import build_system_prompt, task_note, with_task_note
from fakes import FakeModel


@pytest.fixture
def chat(monkeypatch, tmp_path):
    (tmp_path / "shop.py").write_text("def total(items):\n    return sum(items)\n", encoding="utf-8")
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"steady-{uuid.uuid4()}"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(tmp_path)})

    class Chat:
        folder = tmp_path

        def model(self, *script):
            self.fake = FakeModel(*script)
            monkeypatch.setattr(app_module, "model_client", self.fake)
            return self.fake

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

        def get(self, url):
            return client.get(url, headers=headers).get_json()

        def stream(self, **body):
            return self.post("/api/chat/stream", **body).get_data(as_text=True)

    yield Chat()
    app_module.mcp_manager.close_all()


def system(call):
    return call[0][0]["content"]


ADD = [("edit_file", {"path": "shop.py", "old_text": "    return sum(items)\n",
                      "new_text": "    return sum(items)\n\n\ndef count(items):\n    return len(items)\n"})]
TASKS = [("update_tasks", {"tasks": [{"title": "Add count", "status": "in_progress"},
                                     {"title": "Check it", "status": "pending"}]})]


def test_an_approved_change_and_a_task_list_leave_the_start_alone(chat):
    model = chat.model(TASKS + ADD, "Done.")
    chat.stream(prompt="add a count function")
    proposal = chat.get("/api/proposals")["proposals"][0]
    chat.post(f"/api/proposals/{proposal['id']}/decision", decision="approve")
    model.script.append("Done.")
    chat.stream(resume=True)
    first, after = model.calls[0], model.calls[1]
    assert system(first) == system(after)
    assert "count" not in system(after)  # the map waits until the file list changes
    # Everything sent before stays the same; only the end is new.
    assert after[0][:len(first[0])] == first[0]
    assert "[ ] Check it" in after[0][-1]["content"] and "Note from Latch" in after[0][-1]["content"]


def test_a_new_file_updates_the_map(chat):
    model = chat.model("ok", "ok")
    chat.stream(prompt="hi")
    (chat.folder / "extra.py").write_text("def helper():\n    pass\n", encoding="utf-8")
    chat.stream(prompt="again")
    assert "helper" not in system(model.calls[0]) and "helper" in system(model.calls[1])


def test_the_map_is_kept_per_chat_and_folder(tmp_path):
    (tmp_path / "a.py").write_text("def one():\n    pass\n", encoding="utf-8")
    first = build_system_prompt(tmp_path, keep_for="chat-a")
    (tmp_path / "a.py").write_text("def two():\n    pass\n", encoding="utf-8")
    assert build_system_prompt(tmp_path, keep_for="chat-a") == first
    assert "two" in build_system_prompt(tmp_path, keep_for="chat-b")
    assert "two" in build_system_prompt(tmp_path)  # nothing kept without a chat
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.py").write_text("def three():\n    pass\n", encoding="utf-8")
    assert "three" in build_system_prompt(other, keep_for="chat-a")
    prompt_module._OVERVIEWS.clear()


def test_the_task_note():
    tasks = [{"title": "A", "status": "done"}, {"title": "B", "status": "pending"}]
    note = task_note(tasks, planning=False)
    assert "[x] A\n[ ] B" in note
    assert task_note(tasks, planning=True) is None
    assert task_note([{"title": "A", "status": "done"}], planning=False) is None
    joined = with_task_note([{"role": "user", "content": "go", "images": [1]}], note)
    assert joined == [{"role": "user", "content": f"go\n\n{note}", "images": [1]}]
    added = with_task_note([{"role": "tool", "content": "x"}], note)
    assert added[-1] == {"role": "user", "content": note}


def test_larger_context_sizes_can_be_chosen(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "SETTINGS_PATH", tmp_path / "settings.json")
    local = FakeModel()
    local.installed_models = lambda timeout=2: [local.model]
    monkeypatch.setattr(app_module, "model_client", local)
    client = app_module.app.test_client()
    assert {65536, 131072} <= set(client.get("/api/settings").get_json()["context_choices"])
    assert client.post("/api/settings", json={"num_ctx": 65536}).status_code == 200
    assert local.num_ctx == 65536
