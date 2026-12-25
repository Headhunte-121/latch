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
    cookie = next(c for c in response.headers.getlist("Set-Cookie") if c.startswith("latch_access="))
    assert f"latch_access={CODE}" in cookie and "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert client.get("/").status_code == 200
    assert client.get("/api/sessions").status_code == 200  # the cookie goes along


def test_a_wrong_or_old_code_does_not(client, monkeypatch):
    assert client.get("/?token=guess").status_code == 403
    assert client.get("/api/sessions", headers={"X-Latch-Token": "guess"}).status_code == 401
    client.set_cookie(app_module.ACCESS_COOKIE, CODE)
    monkeypatch.setattr(app_module, "LAUNCH_TOKEN", "after-a-restart")
    assert client.get("/api/sessions").status_code == 401


def test_a_browser_that_opened_the_link_once_is_let_in_after_a_restart(client, monkeypatch):
    response = client.get(f"/?token={CODE}")
    cookie = next(c for c in response.headers.getlist("Set-Cookie") if c.startswith("latch_pass_"))
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and CODE not in cookie
    monkeypatch.setattr(app_module, "LAUNCH_TOKEN", "after-a-restart")
    assert client.get("/").status_code == 200 and client.get("/api/sessions").status_code == 200
    assert client.get("/api/sessions", headers={"Host": "evil.example"}).status_code == 403


def test_a_made_up_old_or_foreign_pass_is_worth_nothing(client, monkeypatch):
    good, name = app_module._new_pass(), app_module._pass_cookie()
    old = f"{int(app_module.time.time()) - (app_module.PASS_DAYS + 1) * 86400}.abc"
    for bad in ("", "x", "1.2.3", good[:-1] + ("0" if good[-1] != "0" else "1"), "9" + good, f"{old}.{app_module._sign(old)}"):
        assert not app_module._is_pass(bad)
    assert app_module._is_pass(good)
    monkeypatch.setattr(app_module.app, "secret_key", "of another install")
    client.set_cookie(name, good)
    assert not app_module._is_pass(good) and client.get("/api/sessions").status_code == 401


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


def test_a_link_followed_from_elsewhere_is_opened_once_more_and_no_oftener(client):
    from_elsewhere = {"Sec-Fetch-Mode": "navigate", "Sec-Fetch-Site": "cross-site"}
    first = client.get("/history", headers=from_elsewhere)
    assert first.status_code == 401 and b"url=/history?again" in first.data and b"<h1>" not in first.data
    assert b"link shown in the window" in client.get("/history?again", headers=from_elsewhere).data  # no pass: the lock page, no loop
    assert client.get("/api/sessions", headers={"Sec-Fetch-Site": "cross-site"}).get_json()["error"]
