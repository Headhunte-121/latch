"""The per-launch access code, and folders too broad to be a project."""
import os
import uuid
from pathlib import Path

import pytest

import app as app_module

CODE = "test-code-4f7d2a"
pytestmark = pytest.mark.access_code


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "LAUNCH_TOKEN", CODE)
    return app_module.app.test_client()


@pytest.mark.parametrize("method, path", [
    ("GET", "/api/sessions"), ("GET", "/api/settings"), ("POST", "/api/chat/stream"),
    ("POST", "/api/session/workspace"), ("POST", "/api/permissions"), ("GET", "/api/file"),
    ("POST", "/api/mcp/calls/1/decision"), ("GET", "/history"), ("POST", "/chat"),
    ("GET", "/api/system/status"), ("POST", "/clear"),
])
def test_without_the_code_nothing_answers(client, method, path):
    response = client.open(path, method=method, json={})
    assert response.status_code == 401
    assert response.get_json() == {"error": "Open Latch with the link shown in its window"}


def test_the_page_explains_how_to_get_in(client):
    response = client.get("/")
    assert response.status_code == 401 and b"link shown in the window" in response.data
    assert CODE.encode() not in response.data
    on_another_port = client.get("/", headers={"Host": "127.0.0.1:9123"})
    assert b"http://127.0.0.1:9123/?token=" in on_another_port.data


def test_the_link_lets_the_browser_in_and_leaves_the_address_bar(client):
    response = client.get(f"/?token={CODE}")
    assert response.status_code == 302 and response.headers["Location"] == "/"
    cookie = response.headers["Set-Cookie"]
    assert f"latch_access={CODE}" in cookie and "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert client.get("/").status_code == 200
    assert client.get("/api/sessions").status_code == 200  # the cookie goes along


def test_a_wrong_or_old_code_does_not(client, monkeypatch):
    assert client.get("/?token=guess").status_code == 403
    assert client.get("/api/sessions", headers={"X-Latch-Token": "guess"}).status_code == 401
    client.get(f"/?token={CODE}")
    monkeypatch.setattr(app_module, "LAUNCH_TOKEN", "after-a-restart")
    assert client.get("/api/sessions").status_code == 401


def test_scripts_can_send_the_code_in_a_header(client):
    assert client.get("/api/sessions", headers={"X-Latch-Token": CODE}).status_code == 200


def test_the_code_only_works_on_the_page_address(client):
    assert client.get(f"/api/sessions?token={CODE}").status_code == 401


def test_foreign_hosts_are_refused_before_the_code_is_looked_at(client):
    response = client.get(f"/?token={CODE}", headers={"Host": "evil.example"})
    assert response.status_code == 403 and "Set-Cookie" not in response.headers


def test_each_start_makes_a_new_code():
    import importlib
    import subprocess
    import sys
    codes = {subprocess.run([sys.executable, "-c", "import app; print(app.LAUNCH_TOKEN)"],
                            cwd=Path(app_module.__file__).parent, capture_output=True, text=True,
                            env={**os.environ}).stdout.strip() for _ in range(2)}
    assert len(codes) == 2 and all(len(code) >= 32 for code in codes)


# ---------------------------------------------------------------- broad folders
@pytest.mark.parametrize("folder", [
    lambda: Path(Path.home().anchor),
    lambda: Path.home(),
    lambda: Path.home().parent,
    lambda: Path(os.environ["SystemRoot"]),
    lambda: Path(os.environ["ProgramFiles"]),
])
def test_drives_home_and_system_folders_are_refused(client, folder):
    headers = {"X-Latch-Token": CODE, "X-Session-ID": f"broad-{uuid.uuid4()}"}
    response = client.post("/api/session/workspace", headers=headers, json={"path": str(folder())})
    assert response.status_code == 400 and "does not work in this folder" in response.get_json()["error"]
    assert client.get("/api/session/info", headers=headers).get_json()["workspace"] is None


def test_an_ordinary_folder_inside_home_is_fine(client, tmp_path):
    headers = {"X-Latch-Token": CODE, "X-Session-ID": f"broad-{uuid.uuid4()}"}
    assert client.post("/api/session/workspace", headers=headers,
                       json={"path": str(tmp_path)}).status_code == 200


def test_a_chat_saved_with_such_a_folder_has_none_now(client):
    from core.storage.models import SessionModel
    from db import SessionLocal

    sid = f"broad-{uuid.uuid4()}"
    db = SessionLocal()
    db.add(SessionModel(session_id=sid, name="old", workspace=str(Path.home())))
    db.commit()
    db.close()
    info = client.get("/api/session/info", headers={"X-Latch-Token": CODE, "X-Session-ID": sid})
    assert info.get_json()["workspace"] is None
