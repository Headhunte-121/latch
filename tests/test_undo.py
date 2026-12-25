"""Undoing an applied change."""
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine

import app as app_module
from core.storage.models import init_db
from fakes import FakeModel


@pytest.fixture
def folder():
    path = Path(tempfile.mkdtemp(prefix="agent_undo_test_")).resolve()
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def chat(folder, monkeypatch):
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"undo-{uuid.uuid4()}"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(folder)})

    class Chat:
        def apply(self, tool, **arguments):
            monkeypatch.setattr(app_module, "model_client", FakeModel([(tool, arguments)]))
            proposal = client.post("/chat", headers=headers, json={"prompt": "go"}).get_json()["proposal"]
            assert self.post(f"/api/proposals/{proposal['id']}/decision", decision="approve").status_code == 200
            return proposal["id"]

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

        def history(self):
            return client.get("/history", headers=headers).get_json()["history"]

    return Chat()


def test_undo_restores_the_file_byte_for_byte(chat, folder):
    original = b"\xef\xbb\xbfx = 1\r\ny = 2\r\n"
    (folder / "a.py").write_bytes(original)
    proposal = chat.apply("edit_file", path="a.py", old_text="x = 1", new_text="x = 100")
    assert (folder / "a.py").read_bytes() != original

    response = chat.post(f"/api/proposals/{proposal}/undo")
    assert response.status_code == 200 and response.get_json()["status"] == "UNDONE"
    assert (folder / "a.py").read_bytes() == original
    [result] = [m for m in chat.history() if m["role"] == "tool"]
    assert "undid this change" in result["content"]
    assert result["metadata"]["proposal"]["status"] == "UNDONE"
    assert chat.post(f"/api/proposals/{proposal}/undo").status_code == 400  # only once


def test_undo_removes_a_file_the_change_created_but_keeps_an_emptied_one(chat, folder):
    created = chat.apply("write_file", path="new.txt", content="hello\n")
    (folder / "empty.txt").write_bytes(b"")
    filled = chat.apply("write_file", path="empty.txt", content="now full\n")
    assert chat.post(f"/api/proposals/{created}/undo").status_code == 200
    assert chat.post(f"/api/proposals/{filled}/undo").status_code == 200
    assert not (folder / "new.txt").exists()
    assert (folder / "empty.txt").read_bytes() == b""


def test_undo_refuses_when_the_file_changed_afterwards(chat, folder):
    (folder / "a.txt").write_text("one\n", encoding="utf-8")
    proposal = chat.apply("write_file", path="a.txt", content="two\n")
    (folder / "a.txt").write_text("my own later work\n", encoding="utf-8")
    response = chat.post(f"/api/proposals/{proposal}/undo")
    assert response.status_code == 409 and "has changed" in response.get_json()["error"]
    assert (folder / "a.txt").read_text(encoding="utf-8") == "my own later work\n"


def test_undo_is_limited_to_the_chat_that_made_the_change(chat, folder):
    proposal = chat.apply("write_file", path="a.txt", content="x\n")
    client = app_module.app.test_client()
    headers = {"X-Session-ID": "undo-intruder"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(folder)})
    assert client.post(f"/api/proposals/{proposal}/undo", headers=headers, json={}).status_code == 403
    assert (folder / "a.txt").exists()


def test_an_older_database_gains_the_new_column(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with engine.connect() as conn:
        conn.exec_driver_sql("CREATE TABLE file_proposals (id INTEGER PRIMARY KEY, session_id TEXT)")
        conn.commit()
    init_db(engine)
    with engine.connect() as conn:
        columns = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(file_proposals)")}
    engine.dispose()
    assert {"existed", "action", "old_bytes"} <= columns
