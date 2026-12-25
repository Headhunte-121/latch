"""Renaming and deleting chats."""
import uuid

import app as app_module
from core.storage.db import SessionLocal
from fakes import FakeModel
from core.storage.models import ChatMessage, McpCallModel, SessionModel


def make_chat(monkeypatch, tmp_path, *script):
    client = app_module.app.test_client()
    sid = f"chats-{uuid.uuid4()}"
    headers = {"X-Session-ID": sid}
    client.post("/api/session/workspace", headers=headers, json={"path": str(tmp_path)})
    if script:
        monkeypatch.setattr(app_module, "model_client", FakeModel(*script))
        client.post("/chat", headers=headers, json={"prompt": "hello"})
    return client, sid, headers


def rows(model, sid):
    db = SessionLocal()
    try:
        return db.query(model).filter(model.session_id == sid).count()
    finally:
        db.close()


def test_rename(monkeypatch, tmp_path):
    client, sid, headers = make_chat(monkeypatch, tmp_path)
    url = f"/api/sessions/{sid}/rename"
    assert client.post(url, json={"name": "  My   parser work "}).get_json()["name"] == "My parser work"
    names = {s["session_id"]: s["name"] for s in client.get("/api/sessions", headers=headers).get_json()["sessions"]}
    assert names[sid] == "My parser work"
    assert client.post(url, json={"name": "   "}).status_code == 400
    assert client.post("/api/sessions/missing/rename", json={"name": "x"}).status_code == 404


def test_delete_removes_the_chat_and_its_records_but_no_files(monkeypatch, tmp_path):
    (tmp_path / "keep.txt").write_text("x", encoding="utf-8")
    client, sid, _ = make_chat(monkeypatch, tmp_path, [("project__append_note", {"text": "n"})])
    assert rows(ChatMessage, sid) and rows(McpCallModel, sid)
    other, other_sid, _ = make_chat(monkeypatch, tmp_path, "hi")

    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert not (rows(SessionModel, sid) or rows(ChatMessage, sid) or rows(McpCallModel, sid))
    assert rows(ChatMessage, other_sid)
    assert (tmp_path / "keep.txt").exists()
    assert client.delete(f"/api/sessions/{sid}").status_code == 404


def test_a_chat_that_is_replying_cannot_be_deleted(monkeypatch, tmp_path):
    client, sid, _ = make_chat(monkeypatch, tmp_path)
    app_module._busy_sessions.add(sid)
    try:
        assert client.delete(f"/api/sessions/{sid}").status_code == 409
    finally:
        app_module._busy_sessions.discard(sid)
    foreign = client.delete(f"/api/sessions/{sid}", headers={"Origin": "https://evil.example"})
    assert foreign.status_code == 403 and rows(SessionModel, sid)
