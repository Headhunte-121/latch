"""
Following and stopping commands, rejecting with a reason, and large projects.
"""
import json
import shutil
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest

import app as app_module
from core.agent import tools as agent_tools
from core.agent.commands import CommandRun, report
from core.agent.history import fit_to_budget, to_messages
from core.agent.tools import folder_view
from core.inference.anthropic_client import AnthropicClient
from core.inference.base import ToolNames
from core.inference.ollama_client import _for_ollama
from core.inference.openai_client import OpenAICompatibleClient
from core.storage.db import SessionLocal
from core.storage.models import ChatMessage, McpCallModel
from fakes import FakeModel

PYTHON = f'"{sys.executable}"'


@pytest.fixture
def folder():
    path = Path(tempfile.mkdtemp(prefix="agent_daily_test_")).resolve()
    (path / "notes.txt").write_text("alpha\n", encoding="utf-8")
    yield path
    shutil.rmtree(path, ignore_errors=True)


def script(folder: Path, name: str, code: str) -> str:
    (folder / name).write_text(code, encoding="utf-8")
    return f"{PYTHON} {name}"


# Prints, waits until the file "go" appears, then prints again.
WAITS = """import pathlib, time
print('first part')
for _ in range(600):
    if pathlib.Path('go').exists():
        break
    time.sleep(0.05)
print('second part')
"""
# Starts a child that would leave a file behind if it outlived its parent.
SPAWNS = """import subprocess, sys
print('started')
subprocess.run([sys.executable, 'child.py'])
"""
CHILD = "import time, pathlib\ntime.sleep(4)\npathlib.Path('survived.txt').write_text('x')\n"


def until(condition, seconds=20):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.05)


# ---------------------------------------------------------------- the runner
def test_output_arrives_while_the_command_runs(folder):
    run = CommandRun(script(folder, "w.py", WAITS), folder, timeout=60).start()
    seen = ""
    for text in run.follow(wait=0.1):
        seen += text
        if "first part" in seen and not (folder / "go").exists():
            assert not run.finished.is_set() and "second part" not in seen
            (folder / "go").write_text("")
    assert "second part" in seen and run.finished.wait(10)
    assert run.result.exit_code == 0 and not run.result.stopped
    assert "".join(run.follow()).split() == seen.split()  # a late follower sees it all
    assert run.stop() is False


def test_stopping_ends_the_whole_process_tree(folder):
    (folder / "child.py").write_text(CHILD, encoding="utf-8")
    done = []
    run = CommandRun(script(folder, "p.py", SPAWNS), folder, timeout=60, on_done=done.append).start()
    until(lambda: "started" in b"".join(run._chunks).decode(errors="replace"))
    time.sleep(0.5)  # let the child start
    assert run.stop() is True
    assert run.finished.wait(10) and done == [run.result]
    assert run.result.stopped and run.result.exit_code is None
    assert report(run.result).startswith("The user stopped it") and "started" in report(run.result)
    time.sleep(4)
    assert not (folder / "survived.txt").exists()


def test_quiet_followers_get_a_heartbeat(folder):
    run = CommandRun(script(folder, "s.py", "import time\ntime.sleep(1)\n"), folder, timeout=30).start()
    pieces = list(run.follow(wait=0.1))
    assert pieces.count("") >= 3 and run.finished.wait(5)


# ---------------------------------------------------------------- through the app
@pytest.fixture
def chat(folder, monkeypatch):
    client = app_module.app.test_client()
    session_id = f"daily-{uuid.uuid4()}"
    headers = {"X-Session-ID": session_id}
    client.post("/api/session/workspace", headers=headers, json={"path": str(folder)})
    monkeypatch.setattr(app_module, "commands_enabled", True)

    class Chat:
        id = session_id

        def ask(self, *steps, prompt="go"):
            self.model = FakeModel(*steps)
            monkeypatch.setattr(app_module, "model_client", self.model)
            return client.post("/chat", headers=headers, json={"prompt": prompt}).get_json()

        def command(self, command, *after):
            data = self.ask([("run_command", {"command": command})], *after)
            return data["mcp_calls"][0]["id"]

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

        def get(self, url):
            return client.get(url, headers=headers)

        def follow(self, call_id):
            response = self.get(f"/api/mcp/calls/{call_id}/output")
            assert response.status_code == 200, response.get_data(as_text=True)
            return [json.loads(line) for line in response.get_data(as_text=True).splitlines()]

        def delete(self):
            return client.delete(f"/api/sessions/{session_id}", headers=headers)

    yield Chat()
    for _, run in list(app_module._commands.values()):
        run.stop()
        run.finished.wait(10)


def start(chat, call_id):
    url = f"/api/mcp/calls/{call_id}/decision"
    return chat.post(url, decision="approve", background=True).get_json()


def test_a_background_command_is_followed_and_then_continues(chat, folder):
    call_id = chat.command(script(folder, "w.py", WAITS), "All done.")
    started = start(chat, call_id)
    assert started["call"]["status"] == "RUNNING" and started["resume"] is False

    # While it runs: the chat says so, nothing can continue, and nothing can be removed.
    [row] = [m for m in chat.get("/history").get_json()["history"] if m["role"] == "tool"]
    assert row["metadata"]["status"] == "pending"
    assert row["metadata"]["mcp_call"]["status"] == "RUNNING" and "still running" in row["content"]
    assert chat.post("/chat", resume=True).status_code == 400
    assert chat.post("/clear").status_code == 409 and chat.delete().status_code == 409
    assert start(chat, call_id)["error"].endswith("already been decided")

    # Released after more than a quiet second, so a "running" heartbeat is sent too.
    threading.Timer(2.5, lambda: (folder / "go").write_text("")).start()
    events = chat.follow(call_id)
    output = "".join(e["text"] for e in events if e["type"] == "output")
    assert "first part" in output and "second part" in output
    assert any(e["type"] == "running" for e in events)
    done = events[-1]
    assert done["type"] == "done" and done["resume"] is True
    assert done["call"]["status"] == "EXECUTED" and "second part" in done["call"]["result"]
    assert chat.post("/chat", resume=True).get_json()["response"] == "All done."
    assert "second part" in chat.model.calls[1][0][-1]["content"]

    # Following again afterwards gives the result at once.
    [again] = chat.follow(call_id)
    assert again["call"]["status"] == "EXECUTED" and again["resume"] is False


def test_a_stopped_command_waits_for_the_user(chat, folder):
    call_id = chat.command(script(folder, "w.py", WAITS), "I see you stopped it.")
    start(chat, call_id)
    follower = app_module._commands[call_id][1]
    until(lambda: b"first part" in b"".join(follower._chunks))
    other = {"X-Session-ID": "someone-else"}
    assert app_module.app.test_client().post(
        f"/api/mcp/calls/{call_id}/stop", headers=other, json={}).status_code == 409
    assert chat.post(f"/api/mcp/calls/{call_id}/stop").status_code == 200

    done = chat.follow(call_id)[-1]
    assert done["call"]["status"] == "STOPPED" and done["resume"] is False
    assert "The user stopped it" in done["call"]["result"] and "first part" in done["call"]["result"]
    assert chat.post(f"/api/mcp/calls/{call_id}/stop").status_code == 409
    assert chat.post("/chat", resume=True).status_code == 400

    chat.model.script = ["Understood."]
    assert chat.post("/chat", prompt="why?").get_json()["response"] == "Understood."
    sent = chat.model.calls[-1][0]
    assert any("The user stopped it" in m["content"] for m in sent if m["role"] == "tool")


def test_output_is_only_for_commands_of_this_chat(chat, folder):
    call_id = chat.command(script(folder, "s.py", "print(1)\n"))
    other = app_module.app.test_client().get(
        f"/api/mcp/calls/{call_id}/output", headers={"X-Session-ID": "someone-else"})
    assert other.status_code == 404
    assert chat.get("/api/mcp/calls/999999/output").status_code == 404
    data = chat.ask([("project__append_note", {"text": "n"})])
    assert chat.get(f"/api/mcp/calls/{data['mcp_calls'][0]['id']}/output").status_code == 404


def test_a_command_left_over_from_an_earlier_start_is_closed(chat, folder):
    call_id = chat.command(script(folder, "s.py", "print(1)\n"))
    db = SessionLocal()
    db.query(McpCallModel).filter(McpCallModel.id == call_id).update({"status": "RUNNING"})
    db.commit()
    db.close()
    [done] = chat.follow(call_id)
    assert done["call"]["status"] == "STOPPED" and "result is unknown" in done["call"]["result"]
    assert done["resume"] is False


def test_a_command_that_cannot_start_is_reported(chat, folder, monkeypatch):
    call_id = chat.command("echo hi")

    def broken(self):
        raise OSError("no shell")

    monkeypatch.setattr(app_module.agent_core.CommandRun, "start", broken)
    reply = start(chat, call_id)
    assert reply["call"]["status"] == "FAILED" and "no shell" in reply["call"]["result"]
    assert reply["resume"] is True and call_id not in app_module._commands


# ---------------------------------------------------------------- rejecting with a reason
def test_a_reason_reaches_the_model_as_the_users_words(chat, folder):
    data = chat.ask([("write_file", {"path": "new.txt", "content": "x\n"})], "Trying again.")
    decided = chat.post(f"/api/proposals/{data['proposal']['id']}/decision", decision="reject",
                        reason="  Name it notes2.txt instead.  ").get_json()
    assert decided["resume"] is True and not (folder / "new.txt").exists()

    assert chat.post("/chat", resume=True).get_json()["response"] == "Trying again."
    *_, result, said = chat.model.calls[1][0]
    assert result["role"] == "tool" and "rejected" in result["content"]
    assert said["role"] == "user" and said["follow_up"] is True
    assert said["content"] == "I rejected your change to new.txt. Name it notes2.txt instead."
    [row] = [m for m in chat.get("/history").get_json()["history"] if m["role"] == "tool"]
    assert row["metadata"]["reason"] == "Name it notes2.txt instead."
    assert "do what they say" in chat.model.calls[1][0][0]["content"]


def test_commands_and_tools_can_be_rejected_with_a_reason(chat, folder):
    data = chat.ask([("run_command", {"command": "echo hi"}),
                     ("project__append_note", {"text": "n"})], "Fine.")
    command, note = (c["id"] for c in data["mcp_calls"])
    first = chat.post(f"/api/mcp/calls/{command}/decision", decision="reject", reason="Too slow.")
    assert first.get_json()["resume"] is False  # the other one is still waiting
    second = chat.post(f"/api/mcp/calls/{note}/decision", decision="reject")
    assert second.get_json()["resume"] is True
    chat.post("/chat", resume=True)
    said = chat.model.calls[1][0][-1]
    assert said == {"role": "user", "follow_up": True,
                    "content": "I rejected the command `echo hi`. Too slow."}


def test_without_a_reason_the_agent_stops_as_before(chat, folder):
    data = chat.ask([("write_file", {"path": "new.txt", "content": "x\n"})])
    url = f"/api/proposals/{data['proposal']['id']}/decision"
    assert chat.post(url, decision="reject", reason=5).status_code == 400
    assert chat.post(url, decision="reject", reason="   ").get_json()["resume"] is False


def test_a_reason_is_ignored_when_approving_and_limited_in_length(chat, folder):
    data = chat.ask([("write_file", {"path": "new.txt", "content": "x\n"})], "ok")
    chat.post(f"/api/proposals/{data['proposal']['id']}/decision", decision="approve", reason="no")
    chat.post("/chat", resume=True)
    assert [m["role"] for m in chat.model.calls[1][0]][-1] == "tool"

    data = chat.ask([("write_file", {"path": "other.txt", "content": "x\n"})])
    chat.post(f"/api/proposals/{data['proposal']['id']}/decision", decision="reject",
              reason="y" * 5000)
    db = SessionLocal()
    rows = db.query(ChatMessage).filter(ChatMessage.session_id == chat.id).all()
    reasons = [row.metadata_json.get("reason") for row in rows if row.metadata_json]
    db.close()
    assert [len(r) for r in reasons if r] == [app_module.MAX_REASON_CHARS]


def row(role, content, **metadata):
    return ChatMessage(role=role, content=content, metadata_json=metadata or None)


def test_a_reason_does_not_start_a_new_turn():
    rows = [
        row("user", "old question"), row("assistant", "old answer " * 300),
        row("user", "add a file"),
        row("assistant", "", tool_calls=[{"name": "write_file", "arguments": {"path": "a"}}]),
        row("tool", "Rejected.", tool_name="write_file", reason="Call it b.",
            proposal={"id": 1, "file_path": "a"}),
    ]
    messages = to_messages(rows)
    assert messages[-1]["follow_up"] and messages[-1]["role"] == "user"
    fitted, info = fit_to_budget(messages, 120)
    # The request stays with the reason: only the older turn is left out.
    assert info["dropped_turns"] == 1 and fitted[0]["content"] == "add a file"
    # Later messages keep their order.
    later = to_messages(rows + [row("user", "and now?")])
    assert [m["content"] for m in later[-2:]] == [
        "I rejected your change to a. Call it b.", "and now?"]


def test_providers_receive_only_the_words():
    message = {"role": "user", "follow_up": True, "content": "Not that."}
    plain = {"role": "user", "content": "Not that."}
    assert _for_ollama(message) == plain
    openai = OpenAICompatibleClient("openai", "http://localhost:1/v1", "m", "k", "OPENAI_API_KEY",
                                    "OpenAI")
    assert openai._messages([message], ToolNames(None)) == [plain]
    anthropic = AnthropicClient("m", "k", "ANTHROPIC_API_KEY", "http://localhost:1", 8192)
    assert anthropic._messages([message], ToolNames(None)) == [
        {"role": "user", "content": [{"type": "text", "text": "Not that."}]}]


# ---------------------------------------------------------------- large projects
def make_files(folder: Path, folders: int, each: int) -> None:
    for number in range(folders):
        target = folder / f"pkg{number}"
        target.mkdir()
        for item in range(each):
            (target / f"m{item:03}.py").write_text("")


def test_projects_over_500_files_are_fully_listed(chat, folder):
    make_files(folder, folders=3, each=250)
    listed = chat.get("/api/files").get_json()
    assert len(listed["files"]) == 751 and listed["truncated"] is False

    box = agent_tools.ToolBox(None, "s", folder, app_module.mcp_manager, max_result_tokens=4000)
    top = box.execute("list_files", {}).content
    assert top.splitlines()[0].startswith("[751 files.")
    assert "pkg2/ (250 files)" in top and "notes.txt" in top and "pkg0/m000.py" not in top
    inside = box.execute("list_files", {"path": "pkg2"}).content
    assert "pkg2/m000.py" in inside and "50 more entries not shown" in inside


def test_a_small_folder_is_listed_in_full(folder):
    make_files(folder, folders=1, each=3)
    box = agent_tools.ToolBox(None, "s", folder, app_module.mcp_manager)
    assert box.execute("list_files", {}).content.splitlines() == [
        "notes.txt", "pkg0/m000.py", "pkg0/m001.py", "pkg0/m002.py"]


def test_a_cut_off_listing_says_so(chat, folder, monkeypatch):
    make_files(folder, folders=1, each=5)
    for module in ("core.aci.sandbox", "core.agent.tools", "core.agent.codemap"):
        monkeypatch.setattr(f"{module}.MAX_LIST_FILES", 4)
    monkeypatch.setattr(app_module, "MAX_LIST_FILES", 4)
    assert chat.get("/api/files").get_json()["truncated"] is True
    box = agent_tools.ToolBox(None, "s", folder, app_module.mcp_manager)
    assert box.execute("list_files", {}).content.startswith("[Only 4 files")


def test_folder_view_inside_a_subfolder():
    files = ["a/b/one.py", "a/b/two.py", "a/c.py"]
    assert folder_view(files, "a").splitlines()[1:] == ["a/b/ (2 files)", "a/c.py"]
