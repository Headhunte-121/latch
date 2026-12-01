"""
Permission modes: applying changes without asking, and commands and tools that are
always allowed.
"""
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

import app as app_module
from core.agent import can_resume
from core.agent.commands import CommandRun
from core.agent.permissions import LATCH_FOLDER, Permissions, broad_folder_problem, needs_a_look
from core.storage.db import SessionLocal
from fakes import FakeModel

PYTHON = f'"{sys.executable}"'
CHECK = "print('checked', open('notes.txt').read().strip())\n"
# Prints, waits until the file "go" appears, then prints again.
WAITS = """import pathlib, time
print('first part')
for _ in range(600):
    if pathlib.Path('go').exists():
        break
    time.sleep(0.05)
print('second part')
"""


def new_folder() -> Path:
    path = Path(tempfile.mkdtemp(prefix="agent_permission_test_")).resolve()
    (path / "notes.txt").write_text("alpha\n", encoding="utf-8")
    (path / "check.py").write_text(CHECK, encoding="utf-8")
    (path / "waits.py").write_text(WAITS, encoding="utf-8")
    return path


@pytest.fixture
def folder():
    path = new_folder()
    yield path
    shutil.rmtree(path, ignore_errors=True)


class Chat:
    def __init__(self, monkeypatch, folder):
        self.monkeypatch = monkeypatch
        self.folder = folder
        self.client = app_module.app.test_client()
        self.id = f"permit-{uuid.uuid4()}"
        self.headers = {"X-Session-ID": self.id}
        assert self.choose(folder).status_code == 200

    def choose(self, folder):
        return self.post("/api/session/workspace", path=str(folder))

    def post(self, url, **body):
        return self.client.post(url, headers=self.headers, json=body)

    def get(self, url):
        return self.client.get(url, headers=self.headers)

    def delete(self, url):
        return self.client.delete(url, headers=self.headers)

    def model(self, *script):
        model = FakeModel(*script)
        self.monkeypatch.setattr(app_module, "model_client", model)
        return model

    def stream(self, **body):
        response = self.post("/api/chat/stream", **body)
        assert response.status_code == 200, response.get_data(as_text=True)
        return [json.loads(line) for line in response.get_data(as_text=True).splitlines()]

    def results(self):
        history = self.get("/history").get_json()["history"]
        return [m for m in history if m["role"] == "tool"]

    def permissions(self):
        return self.get("/api/permissions").get_json()

    def allow_command(self, command):
        db = SessionLocal()
        Permissions(db, self.id, self.folder).allow("command", command)
        db.close()

    def agent(self, model):
        """The agent as the app builds it, to step through a reply one event at a time."""
        return app_module.agent_core.Agent(
            model, app_module.mcp_manager, SessionLocal,
            start_command=app_module.start_allowed_command)

    def resumable(self):
        db = SessionLocal()
        try:
            return can_resume(db, self.id)
        finally:
            db.close()


@pytest.fixture
def chat(folder, monkeypatch):
    monkeypatch.setattr(app_module, "commands_enabled", True)
    yield Chat(monkeypatch, folder)
    for _, run in list(app_module._commands.values()):
        run.stop()
        run.finished.wait(10)
    app_module.mcp_manager.close_all()  # release folders used by tool servers


def edit(old, new, path="notes.txt"):
    return [("edit_file", {"path": path, "old_text": old, "new_text": new})]


def run(command):
    return [("run_command", {"command": command})]


def done(events):
    return [e["reason"] for e in events if e["type"] == "done"]


# ---------------------------------------------------------------- applying changes
def test_a_chat_asks_unless_told_otherwise(chat, folder):
    assert chat.permissions() == {"mode": "ask", "edits_problem": None, "rules": [],
                                  "plan_ready": False, "web_read": False}
    model = chat.model(edit("alpha", "beta"))
    assert done(chat.stream(prompt="change it")) == ["approval"]
    assert (folder / "notes.txt").read_text() == "alpha\n"
    assert "only after the user approves" in model.calls[0][0][0]["content"]


def test_changes_apply_without_asking_and_can_be_undone(chat, folder):
    assert chat.post("/api/permissions", mode="edits").get_json()["mode"] == "edits"
    model = chat.model(edit("alpha", "beta"), edit("beta", "gamma"), "Done.")
    events = chat.stream(prompt="change it twice")

    assert done(events) == ["complete"] and (folder / "notes.txt").read_text() == "gamma\n"
    assert "applied at once" in model.calls[0][0][0]["content"]
    assert "Applied to notes.txt" in model.calls[1][0][-1]["content"]
    first, second = chat.results()
    assert first["metadata"]["auto"] and first["metadata"]["proposal"]["status"] == "APPROVED"
    assert chat.get("/api/proposals").get_json()["proposals"] == []
    assert chat.post("/chat", resume=True).status_code == 400

    for row in (second, first):  # newest first
        url = f"/api/proposals/{row['metadata']['proposal']['id']}/undo"
        assert chat.post(url).status_code == 200
    assert (folder / "notes.txt").read_text() == "alpha\n"


def test_a_new_file_applies_and_undo_removes_it(chat, folder):
    chat.post("/api/permissions", mode="edits")
    chat.model([("write_file", {"path": "src/new.py", "content": "x = 1\n"})], "Made.")
    chat.stream(prompt="make it")
    assert (folder / "src" / "new.py").read_text() == "x = 1\n"
    proposal = chat.results()[0]["metadata"]["proposal"]["id"]
    assert chat.post(f"/api/proposals/{proposal}/undo").status_code == 200
    assert not (folder / "src" / "new.py").exists()


def test_broken_code_is_still_refused(chat, folder):
    chat.post("/api/permissions", mode="edits")
    chat.model([("write_file", {"path": "bad.py", "content": "def (:\n"})], "Sorry.")
    chat.stream(prompt="go")
    assert not (folder / "bad.py").exists()
    assert chat.results()[0]["metadata"]["status"] == "error"


@pytest.mark.parametrize("path", [
    ".github/workflows/ci.yml", ".git/hooks/pre-commit", ".vscode/tasks.json", ".gitignore",
    "LATCH.md", "docs/Agents.md", "CLAUDE.md", "node_modules/a/index.js", "Venv/lib/a.py",
    "git.bat", "tools/run.PS1", "x.cmd", ".git./config", "sub /a.txt",
])
def test_files_that_still_ask(folder, path):
    assert needs_a_look(folder, path) is True


@pytest.mark.parametrize("path", ["notes.txt", "src/app.py", "README.md", "a/b/c.js"])
def test_ordinary_files_do_not(folder, path):
    assert needs_a_look(folder, path) is False


def test_latch_itself_always_asks():
    assert needs_a_look(LATCH_FOLDER, "app.py")
    assert needs_a_look(LATCH_FOLDER.parent, f"{LATCH_FOLDER.name}/core/agent/permissions.py")


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
def test_a_link_to_a_protected_folder_is_followed(folder):
    import _winapi

    (folder / ".git" / "hooks").mkdir(parents=True)
    _winapi.CreateJunction(str(folder / ".git" / "hooks"), str(folder / "scripts"))
    assert needs_a_look(folder, "scripts/pre-commit")
    os.rmdir(folder / "scripts")


def test_what_follows_a_waiting_change_waits_too(chat, folder):
    chat.post("/api/permissions", mode="edits")
    command = f"{PYTHON} check.py"
    chat.allow_command(command)
    chat.model([("write_file", {"path": ".github/ci.yml", "content": "on: push\n"}),
                *edit("alpha", "beta"), *run(command)])
    assert done(chat.stream(prompt="go")) == ["approval"]
    assert not (folder / ".github").exists()
    assert (folder / "notes.txt").read_text() == "alpha\n"
    assert [r["metadata"]["status"] for r in chat.results()] == ["pending"] * 3
    assert not app_module._commands


def test_folders_that_always_ask():
    assert broad_folder_problem(Path.home())
    assert broad_folder_problem(Path(Path.home().anchor))
    if os.name == "nt":
        assert broad_folder_problem(Path(os.environ["SystemRoot"]) / "System32")
        assert broad_folder_problem(Path(os.environ["APPDATA"]))


def test_the_home_folder_cannot_apply_changes(chat):
    chat.choose(Path.home())
    refused = chat.post("/api/permissions", mode="edits")
    assert refused.status_code == 400 and "home folder" in refused.get_json()["error"]
    assert "home folder" in chat.permissions()["edits_problem"]


def test_the_mode_belongs_to_the_chat_and_its_folder(chat, folder):
    chat.post("/api/permissions", mode="edits")
    other = Chat(chat.monkeypatch, folder)
    assert other.permissions()["mode"] == "ask"
    chat.choose(folder)  # the same folder again keeps it
    assert chat.permissions()["mode"] == "edits"
    elsewhere = new_folder()
    try:
        chat.choose(elsewhere)
        assert chat.permissions()["mode"] == "ask"
        chat.choose(folder)
        assert chat.permissions()["mode"] == "ask"
    finally:
        shutil.rmtree(elsewhere, ignore_errors=True)


def test_modes_are_checked(chat):
    for mode in ("everything", None, 3):
        assert chat.post("/api/permissions", mode=mode).status_code == 400
    empty = {"X-Session-ID": f"permit-{uuid.uuid4()}"}
    refused = chat.client.post("/api/permissions", headers=empty, json={"mode": "edits"})
    assert refused.status_code == 400 and "project folder" in refused.get_json()["error"]


# ---------------------------------------------------------------- allowed commands and tools
def test_a_command_can_be_always_allowed(chat, folder):
    command = f"{PYTHON} check.py"
    chat.model(run(command), "Checked.")
    call_id = chat.post("/chat", prompt="check").get_json()["mcp_calls"][0]["id"]
    approved = chat.post(f"/api/mcp/calls/{call_id}/decision", decision="approve", remember=True)
    assert approved.get_json()["resume"] is True
    assert chat.post("/chat", resume=True).get_json()["response"] == "Checked."
    [rule] = chat.permissions()["rules"]
    assert rule["kind"] == "command" and rule["value"] == command

    model = chat.model(run(command), "Passed.")
    events = chat.stream(prompt="again")
    assert done(events) == ["complete"]
    kinds = [e["type"] for e in events]
    assert kinds.index("tool") < kinds.index("tool_update")
    assert "checked alpha" in model.calls[1][0][-1]["content"]
    row = chat.results()[-1]["metadata"]
    assert row["auto"] and row["status"] == "ok" and row["decision"] == "auto"
    assert row["mcp_call"]["status"] == "EXECUTED"
    assert chat.post("/chat", resume=True).status_code == 400

    # The same folder in another chat, without streaming.
    other = Chat(chat.monkeypatch, folder)
    other.model(run(command), "Same here.")
    data = other.post("/chat", prompt="check").get_json()
    assert data["response"] == "Same here." and data["mcp_calls"] == []

    # A different command asks.
    chat.model(run(f"{command} --more"))
    assert done(chat.stream(prompt="more")) == ["approval"]

    assert chat.delete(f"/api/permissions/rules/{rule['id']}").get_json()["rules"] == []
    chat.model(run(command))
    assert done(chat.stream(prompt="once more")) == ["approval"]


def test_permissions_stay_in_their_folder(chat, folder):
    command = f"{PYTHON} check.py"
    chat.allow_command(command)
    [rule] = chat.permissions()["rules"]
    elsewhere = new_folder()
    try:
        other = Chat(chat.monkeypatch, elsewhere)
        assert other.permissions()["rules"] == []
        assert other.delete(f"/api/permissions/rules/{rule['id']}").status_code == 404
        other.model(run(command))
        assert done(other.stream(prompt="go")) == ["approval"]
    finally:
        shutil.rmtree(elsewhere, ignore_errors=True)
    assert chat.permissions()["rules"] == [rule]


def test_rejecting_never_allows(chat):
    chat.model(run(f"{PYTHON} check.py"))
    call_id = chat.post("/chat", prompt="check").get_json()["mcp_calls"][0]["id"]
    chat.post(f"/api/mcp/calls/{call_id}/decision", decision="reject", remember=True)
    assert chat.permissions()["rules"] == []


def test_stopping_an_allowed_command_ends_the_reply(chat, folder):
    command = f"{PYTHON} waits.py"
    chat.allow_command(command)
    model = FakeModel([*run(command), *edit("alpha", "beta")])
    events = chat.agent(model).run(chat.id, folder, "wait")
    row = next(e for e in events if e["type"] == "tool")["message"]["metadata"]
    assert row["auto"] and row["status"] == "pending" and row["mcp_call"]["status"] == "RUNNING"

    command_run = app_module._commands[row["mcp_call"]["id"]][1]
    while b"first part" not in b"".join(command_run._chunks):
        time.sleep(0.05)
    assert next(events)["type"] == "running"
    command_run.stop()
    rest = [e for e in events if e["type"] != "running"]

    assert [e["type"] for e in rest] == ["tool_update", "tool", "done"]
    assert rest[0]["message"]["metadata"]["mcp_call"]["status"] == "STOPPED"
    assert "Not run" in rest[1]["message"]["content"] and rest[2]["reason"] == "stopped_command"
    assert (folder / "notes.txt").read_text() == "alpha\n" and not chat.resumable()


def test_leaving_during_an_allowed_command_keeps_it_running(chat, folder):
    command = f"{PYTHON} waits.py"
    chat.allow_command(command)
    events = chat.agent(FakeModel(run(command))).run(chat.id, folder, "wait")
    row = next(e for e in events if e["type"] == "tool")["message"]["metadata"]
    command_run = app_module._commands[row["mcp_call"]["id"]][1]
    events.close()  # the page was reloaded
    assert not command_run.finished.is_set() and not chat.resumable()

    (folder / "go").write_text("")
    assert command_run.finished.wait(20) and chat.resumable()
    chat.model("Finished.")
    assert chat.post("/chat", resume=True).get_json()["response"] == "Finished."


def test_an_allowed_command_that_cannot_start_is_reported(chat, monkeypatch):
    command = f"{PYTHON} check.py"
    chat.allow_command(command)

    def broken(self):
        raise OSError("no shell")

    monkeypatch.setattr(CommandRun, "start", broken)
    model = chat.model(run(command), "It failed.")
    assert done(chat.stream(prompt="go")) == ["complete"]
    assert "could not run: no shell" in model.calls[1][0][-1]["content"]
    row = chat.results()[0]["metadata"]
    assert row["mcp_call"]["status"] == "FAILED" and row["decision"] == "auto"


def test_checking_again_after_a_change_is_not_a_loop(chat, folder):
    chat.post("/api/permissions", mode="edits")
    command = f"{PYTHON} check.py"
    chat.allow_command(command)
    model = chat.model(run(command), edit("alpha", "beta"), run(command), edit("beta", "gamma"),
                       run(command), "All good.")
    assert done(chat.stream(prompt="fix until it passes")) == ["complete"]
    assert "checked gamma" in model.calls[5][0][-1]["content"]


def test_repeating_a_command_without_changes_still_stops(chat):
    command = f"{PYTHON} check.py"
    chat.allow_command(command)
    chat.model(run(command), run(command), run(command))
    assert done(chat.stream(prompt="loop")) == ["loop"]


def test_commands_turned_off_ignore_permissions(chat, monkeypatch):
    command = f"{PYTHON} check.py"
    chat.allow_command(command)
    monkeypatch.setattr(app_module, "commands_enabled", False)
    chat.model(run(command), "Cannot.")
    chat.stream(prompt="go")
    assert "turned off" in chat.results()[0]["content"] and not app_module._commands


def test_a_tool_can_be_always_allowed(chat, folder):
    note = [("project__append_note", {"text": "first"})]
    chat.model(note)
    call_id = chat.post("/chat", prompt="note").get_json()["mcp_calls"][0]["id"]
    chat.post(f"/api/mcp/calls/{call_id}/decision", decision="approve", remember=True)
    assert [r["value"] for r in chat.permissions()["rules"]] == ["project__append_note"]

    chat.model([("project__append_note", {"text": "second"})], "Noted.")
    assert done(chat.stream(prompt="again")) == ["complete"]
    assert "second" in (folder / "NOTES.md").read_text(encoding="utf-8")
    row = chat.results()[-1]["metadata"]
    assert row["auto"] and row["mcp_call"]["status"] == "EXECUTED"


# ---------------------------------------------------------------- programs in the folder
@pytest.mark.skipif(os.name != "nt", reason="Windows command lookup")
def test_where_changes_apply_unseen_the_folder_cannot_replace_a_program(chat, folder, monkeypatch):
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
    (folder / "latchprobe.bat").write_text("@echo from the folder\r\n", encoding="utf-8")
    outputs = []
    for mode in ("ask", "edits"):
        chat.post("/api/permissions", mode=mode)
        chat.model(run("latchprobe"), "ok")
        call_id = chat.post("/chat", prompt="probe").get_json()["mcp_calls"][0]["id"]
        url = f"/api/mcp/calls/{call_id}/decision"
        outputs.append(chat.post(url, decision="approve").get_json()["call"]["result"])
    assert "from the folder" in outputs[0] and "from the folder" not in outputs[1]
