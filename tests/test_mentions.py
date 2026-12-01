"""Attaching files with @path."""
import json
import uuid

import app as app_module
from core.agent.mentions import attached_files
from fakes import FakeModel


def test_mentions_attach_only_allowed_project_files(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (tmp_path / ".env").write_text("K=dummy\n", encoding="utf-8")
    message = ("Compare @src/a.py and @src/a.py. Mail me@src/a.py, see @.env @../outside.txt "
               "@missing.py and @src.")
    assert attached_files(message, tmp_path, 1000) == [{"path": "src/a.py", "content": "A = 1\n"}]
    assert attached_files("@src/a.py", None, 1000) == []


def test_large_attachments_share_a_limit(tmp_path):
    for name in ("one.txt", "two.txt"):
        (tmp_path / name).write_text("word " * 2000, encoding="utf-8")
    files = attached_files("@one.txt @two.txt", tmp_path, 500)
    assert len(files) == 1 and "only the start is attached" in files[0]["content"]
    assert len(files[0]["content"]) < 2200


def test_the_model_receives_the_attached_file_but_the_chat_shows_the_message(tmp_path, monkeypatch):
    (tmp_path / "notes.txt").write_text("remember the milk\n", encoding="utf-8")
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"mention-{uuid.uuid4()}"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(tmp_path)})
    model = FakeModel("ok", "still ok")
    monkeypatch.setattr(app_module, "model_client", model)

    client.post("/chat", headers=headers, json={"prompt": "Summarize @notes.txt"})
    client.post("/chat", headers=headers, json={"prompt": "And again?"})
    for messages, _ in model.calls:  # still part of the conversation on the next turn
        first = next(m for m in messages if m["role"] == "user")
        assert "remember the milk" in first["content"]

    history = client.get("/history", headers=headers).get_json()["history"]
    assert history[0]["content"] == "Summarize @notes.txt"
    assert [f["path"] for f in history[0]["metadata"]["attachments"]] == ["notes.txt"]
    assert "remember the milk" in json.dumps(history[0]["metadata"])
