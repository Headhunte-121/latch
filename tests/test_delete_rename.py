"""
Deleting and renaming files: only with permission, never over another file, and each can
be undone.
"""
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine

import app as app_module
from core.agent.permissions import Permissions
from core.storage.models import ChatMessage, FileProposal, init_db
from core.storage.db import SessionLocal
from fakes import FakeModel

MARKED = b"\xef\xbb\xbfx = 1\r\ny = 2\r\n"  # a byte order mark and Windows line endings


@pytest.fixture
def folder():
    path = Path(tempfile.mkdtemp(prefix="agent_remove_test_")).resolve()
    (path / "old.py").write_bytes(MARKED)
    (path / "notes.txt").write_text("alpha\n", encoding="utf-8")
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def chat(folder, monkeypatch):
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"remove-{uuid.uuid4()}"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(folder)})

    class Chat:
        id = headers["X-Session-ID"]

        def model(self, *script):
            self.fake = FakeModel(*script)
            monkeypatch.setattr(app_module, "model_client", self.fake)
            return self.fake

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

        def get(self, url):
            return client.get(url, headers=headers).get_json()

        def stream(self, **body):
            response = self.post("/api/chat/stream", **body)
            assert response.status_code == 200, response.get_data(as_text=True)
            return [json.loads(line) for line in response.get_data(as_text=True).splitlines()]

        def results(self):
            return [m for m in self.get("/history")["history"] if m["role"] == "tool"]

        def ask(self, tool, **arguments):
            """One request from the model. Returns its result message."""
            self.model([(tool, arguments)], "Done.")
            self.stream(prompt="go")
            return self.results()[-1]

        def decide(self, result, decision="approve", **body):
            proposal = result["metadata"]["proposal"]
            return self.post(f"/api/proposals/{proposal['id']}/decision",
                             decision=decision, **body)

        def undo(self, result):
            return self.post(f"/api/proposals/{result['metadata']['proposal']['id']}/undo")

        def mode(self, mode):
            assert self.post("/api/permissions", mode=mode).status_code == 200

    yield Chat()
    app_module.mcp_manager.close_all()


def waiting(result) -> bool:
    return result["metadata"]["status"] == "pending"


def names(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


# ---------------------------------------------------------------- deleting
def test_a_file_is_deleted_only_after_approval_and_comes_back_exactly(chat, folder):
    result = chat.ask("delete_file", path="old.py")
    proposal = result["metadata"]["proposal"]
    assert waiting(result) and (folder / "old.py").exists()
    assert proposal["action"] == "delete" and "-x = 1" in proposal["diff"]
    [listed] = chat.get("/api/proposals")["proposals"]
    assert listed["action"] == "delete" and listed["file_path"] == "old.py"

    decided = chat.decide(result, hash=proposal["hash"]).get_json()
    assert decided["status"] == "APPROVED" and decided["resume"] is True
    assert not (folder / "old.py").exists()
    assert "was deleted" in chat.results()[-1]["content"]

    assert chat.undo(result).status_code == 200
    assert (folder / "old.py").read_bytes() == MARKED
    assert "undid this" in chat.results()[-1]["content"]
    assert chat.undo(result).status_code == 400  # only once


def test_a_binary_file_can_be_deleted_and_restored(chat, folder):
    data = bytes(range(256)) * 20
    (folder / "logo.bin").write_bytes(data)
    result = chat.ask("delete_file", path="logo.bin")
    assert "binary file of 5,120 bytes" in result["metadata"]["proposal"]["diff"].lower()
    assert chat.decide(result).status_code == 200 and not (folder / "logo.bin").exists()
    assert chat.undo(result).status_code == 200 and (folder / "logo.bin").read_bytes() == data


@pytest.mark.parametrize("content", ["line\n" * 5000, "x" * 400_000],
                         ids=["many lines", "one long line"])
def test_a_large_file_is_previewed_in_part_and_restored_whole(chat, folder, content):
    (folder / "big.txt").write_text(content, encoding="utf-8", newline="")
    result = chat.ask("delete_file", path="big.txt")
    preview = result["metadata"]["proposal"]["diff"]
    assert len(preview) < 31_000 and "The whole file" in preview
    assert chat.decide(result).status_code == 200
    assert chat.undo(result).status_code == 200
    assert (folder / "big.txt").read_bytes() == content.encode()


def test_a_rejected_delete_keeps_the_file_and_passes_on_the_reason(chat, folder):
    result = chat.ask("delete_file", path="notes.txt")
    chat.decide(result, "reject", reason="I still need it.")
    assert (folder / "notes.txt").exists()
    assert "still there" in chat.results()[-1]["content"]
    model = chat.model("All right.")
    chat.stream(resume=True)
    said = [m["content"] for m in model.calls[0][0] if m["role"] == "user"]
    assert "I rejected deleting notes.txt. I still need it." in said


def test_deleting_asks_even_when_changes_apply_on_their_own(chat, folder):
    chat.mode("edits")
    result = chat.ask("delete_file", path="notes.txt")
    assert waiting(result) and (folder / "notes.txt").exists()


def test_nothing_is_deleted_if_the_file_changed_meanwhile(chat, folder):
    result = chat.ask("delete_file", path="notes.txt")
    (folder / "notes.txt").write_text("my later work\n", encoding="utf-8")
    response = chat.decide(result)
    assert response.status_code == 409 and response.get_json()["status"] == "STALE"
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "my later work\n"
    assert "was not deleted" in chat.results()[-1]["content"]


def test_undo_never_replaces_a_file_that_is_there_again(chat, folder):
    result = chat.ask("delete_file", path="notes.txt")
    chat.decide(result)
    (folder / "notes.txt").write_text("a new one\n", encoding="utf-8")
    response = chat.undo(result)
    assert response.status_code == 409 and "not undone" in response.get_json()["error"]
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "a new one\n"


@pytest.mark.parametrize("path, why", [
    (".env", "passwords or keys"),
    ("missing.txt", "File not found"),
    ("pkg", "is a folder"),
    ("../outside.txt", "escapes workspace"),
])
def test_what_cannot_be_deleted(chat, folder, path, why):
    (folder / ".env").write_text("KEY=1\n", encoding="utf-8")
    (folder / "pkg").mkdir()
    result = chat.ask("delete_file", path=path)
    assert result["metadata"]["status"] == "error" and why in result["content"]
    assert (folder / ".env").exists() and (folder / "pkg").is_dir()


def test_a_link_is_not_followed(chat, folder, monkeypatch):
    try:
        os.symlink(folder / "notes.txt", folder / "link.txt")
    except OSError:  # Windows allows links only with extra rights: pretend one is there
        (folder / "link.txt").write_text("stands in for a link\n", encoding="utf-8")
        monkeypatch.setattr(Path, "is_symlink", lambda path: path.name == "link.txt")
    for tool, arguments in (("delete_file", {"path": "link.txt"}),
                            ("rename_file", {"path": "link.txt", "new_path": "other.txt"})):
        result = chat.ask(tool, **arguments)
        assert result["metadata"]["status"] == "error" and "is a link" in result["content"]
    assert (folder / "notes.txt").exists()


def test_a_request_altered_after_it_was_made_is_refused(chat, folder):
    result = chat.ask("delete_file", path="notes.txt")
    db = SessionLocal()
    stored = db.get(FileProposal, result["metadata"]["proposal"]["id"])
    stored.file_path = "old.py"
    stored.old_bytes = MARKED
    db.commit()
    db.close()
    response = chat.decide(result)
    assert response.status_code == 400 and "integrity" in response.get_json()["error"]
    assert (folder / "old.py").exists() and (folder / "notes.txt").exists()


@pytest.mark.parametrize("request_", [("delete_file", {"path": "notes.txt"}),
                                      ("rename_file", {"path": "notes.txt", "new_path": "n.txt"})])
def test_clearing_the_chat_removes_the_kept_copy(chat, folder, request_):
    result = chat.ask(request_[0], **request_[1])
    chat.decide(result)
    before = names(folder)
    assert chat.post("/clear").status_code == 200
    db = SessionLocal()
    stored = db.get(FileProposal, result["metadata"]["proposal"]["id"])
    assert stored.old_bytes is None and stored.status == "APPROVED"
    db.close()
    response = chat.undo(result)
    assert response.status_code == 409 and "chat was cleared" in response.get_json()["error"]
    assert names(folder) == before


def test_a_new_file_is_not_written_over_one_that_appeared(chat, folder):
    result = chat.ask("write_file", path="fresh.txt", content="from the model\n")
    (folder / "fresh.txt").write_bytes(b"")
    response = chat.decide(result)
    assert response.status_code == 409 and response.get_json()["status"] == "STALE"
    assert (folder / "fresh.txt").read_bytes() == b""


# ---------------------------------------------------------------- renaming
def test_a_file_is_renamed_after_approval_and_can_be_moved_back(chat, folder):
    result = chat.ask("rename_file", path="old.py", new_path="pkg/core/new.py")
    proposal = result["metadata"]["proposal"]
    assert waiting(result) and proposal["action"] == "rename"
    assert proposal["new_path"] == "pkg/core/new.py" and (folder / "old.py").exists()

    assert chat.decide(result).status_code == 200
    assert names(folder) == ["notes.txt", "pkg/core/new.py"]
    assert (folder / "pkg/core/new.py").read_bytes() == MARKED
    assert "is now pkg/core/new.py" in chat.results()[-1]["content"]

    assert chat.undo(result).status_code == 200
    assert (folder / "old.py").read_bytes() == MARKED and "pkg/core/new.py" not in names(folder)


@pytest.mark.parametrize("target", ["lib", "lib/", "made/"])
def test_moving_into_a_folder_keeps_the_name(chat, folder, target):
    (folder / "lib").mkdir()
    result = chat.ask("rename_file", path="old.py", new_path=target)
    expected = target.rstrip("/") + "/old.py"
    assert result["metadata"]["proposal"]["new_path"] == expected
    assert chat.decide(result).status_code == 200 and (folder / expected).read_bytes() == MARKED


def test_only_the_capitals_can_change(chat, folder):
    result = chat.ask("rename_file", path="notes.txt", new_path="Notes.TXT")
    assert waiting(result), result["content"]
    assert chat.decide(result).status_code == 200
    assert "Notes.TXT" in os.listdir(folder) and "notes.txt" not in os.listdir(folder)
    assert chat.undo(result).status_code == 200 and "notes.txt" in os.listdir(folder)


@pytest.mark.parametrize("new_path, why", [
    ("notes.txt", "already exists"),
    ("old.py", "name already"),
    ("../gone.py", "escapes workspace"),
    ("a/../b.py", "without '..'"),
    ("con.txt", "cannot be used"),
    ("what?.py", "cannot be used"),
    ("trailing.py.", "cannot be used"),
    ("file.py:stream", "cannot be used"),
    ("notes.txt/inside.py", "is a file"),
    (".env", "passwords or keys"),
    ("keys/server.pem", "passwords or keys"),
])
def test_names_a_file_cannot_be_given(chat, folder, new_path, why):
    result = chat.ask("rename_file", path="old.py", new_path=new_path)
    assert result["metadata"]["status"] == "error" and why in result["content"], result["content"]
    assert names(folder) == ["notes.txt", "old.py"]


def test_a_secret_file_cannot_be_renamed_to_read_it(chat, folder):
    (folder / ".env").write_text("TOKEN=abc\n", encoding="utf-8")
    result = chat.ask("rename_file", path=".env", new_path="plain.txt")
    assert result["metadata"]["status"] == "error" and not (folder / "plain.txt").exists()


def test_a_full_path_inside_the_project_is_accepted(chat, folder):
    result = chat.ask("rename_file", path=str(folder / "old.py"),
                      new_path=str(folder / "sub" / "new.py"))
    proposal = result["metadata"]["proposal"]
    assert (proposal["file_path"], proposal["new_path"]) == ("old.py", "sub/new.py")


@pytest.mark.parametrize("meanwhile", ["target appears", "source changes", "source goes"])
def test_nothing_moves_if_the_files_changed_meanwhile(chat, folder, meanwhile):
    result = chat.ask("rename_file", path="old.py", new_path="new.py")
    if meanwhile == "target appears":
        (folder / "new.py").write_text("mine\n", encoding="utf-8")
    elif meanwhile == "source changes":
        (folder / "old.py").write_text("mine\n", encoding="utf-8")
    else:
        (folder / "old.py").unlink()
    before = {name: (folder / name).read_bytes() for name in names(folder)}
    response = chat.decide(result)
    assert response.status_code == 409 and response.get_json()["status"] == "STALE"
    assert {name: (folder / name).read_bytes() for name in names(folder)} == before


def test_after_a_rename_the_model_is_shown_what_still_uses_the_old_name(chat, folder):
    files = {"main.py": "from old import x\nimport old\nbold = 1  # old habits\n",
             "web/view.js": "const m = require('../old')\n",
             "README.md": "Run old.py first. See also threshold.py.\nThe old way.\n",
             ".env": "SCRIPT=old.py\n"}
    for name, text in files.items():
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    result = chat.ask("rename_file", path="old.py", new_path="fresh.py")
    chat.decide(result)
    told = chat.results()[-1]["content"]
    assert "still use the old name" in told
    listed = {line.split(": ")[0] for line in told.rstrip("]").splitlines()[2:]}
    assert listed == {"main.py:1", "main.py:2", "web/view.js:1", "README.md:1"}


def test_the_same_note_comes_when_a_rename_applies_on_its_own(chat, folder):
    (folder / "main.py").write_text("import old\n" * 20, encoding="utf-8")
    chat.mode("edits")
    result = chat.ask("rename_file", path="old.py", new_path="lib/old.py")
    assert result["metadata"]["auto"] and result["content"].count("main.py:") == 5


def test_no_note_when_nothing_uses_the_name(chat, folder):
    result = chat.ask("rename_file", path="notes.txt", new_path="kept.txt")
    chat.decide(result)
    assert chat.results()[-1]["content"].endswith("No other file was changed.")


def test_a_taken_name_is_for_the_user_to_sort_out(chat, folder):
    result = chat.ask("rename_file", path="old.py", new_path="notes.txt")
    assert "notes.txt already exists" in result["content"]
    assert "ask the user what they want" in result["content"]


def test_undo_refuses_when_either_place_has_changed(chat, folder):
    result = chat.ask("rename_file", path="old.py", new_path="new.py")
    chat.decide(result)
    (folder / "old.py").write_text("a new one\n", encoding="utf-8")
    assert chat.undo(result).status_code == 409
    (folder / "old.py").unlink()
    (folder / "new.py").write_text("edited since\n", encoding="utf-8")
    assert chat.undo(result).status_code == 409
    assert (folder / "new.py").read_text(encoding="utf-8") == "edited since\n"


def test_renames_apply_on_their_own_only_between_ordinary_places(chat, folder):
    chat.mode("edits")
    result = chat.ask("rename_file", path="old.py", new_path="new.py")
    assert result["metadata"]["auto"] and result["metadata"]["proposal"]["status"] == "APPROVED"
    assert "Renamed old.py to new.py" in result["content"] and (folder / "new.py").exists()
    assert chat.undo(result).status_code == 200 and (folder / "old.py").exists()

    for new_path in (".github/run.py", "setup.bat", "AGENTS.md"):
        result = chat.ask("rename_file", path="old.py", new_path=new_path)
        assert waiting(result) and (folder / "old.py").exists(), new_path
        chat.decide(result, "reject")


def test_after_reading_the_web_a_rename_asks_again(chat, folder):
    chat.mode("edits")
    db = SessionLocal()
    db.add(ChatMessage(session_id=chat.id, role="tool", content="page",
                       metadata_json={"tool_name": "web_fetch", "status": "ok"}))
    db.commit()
    db.close()
    result = chat.ask("rename_file", path="old.py", new_path="new.py")
    assert waiting(result) and (folder / "old.py").exists()


# ---------------------------------------------------------------- together with other changes
EDIT = ("edit_file", {"path": "notes.txt", "old_text": "alpha", "new_text": "beta"})
MOVE = ("rename_file", {"path": "notes.txt", "new_path": "moved.txt"})
DELETE = ("delete_file", {"path": "notes.txt"})


@pytest.mark.parametrize("first, second", [
    (EDIT, MOVE), (EDIT, DELETE), (MOVE, EDIT), (MOVE, DELETE), (DELETE, EDIT), (DELETE, MOVE),
    (DELETE, ("write_file", {"path": "notes.txt", "content": "new\n"})),
    (MOVE, ("write_file", {"path": "moved.txt", "content": "new\n"})),
    (MOVE, ("rename_file", {"path": "old.py", "new_path": "moved.txt"})),
    (DELETE, ("rename_file", {"path": "old.py", "new_path": "notes.txt"})),
])
def test_one_waiting_change_per_file(chat, folder, first, second):
    chat.model([first, second])
    chat.stream(prompt="go")
    one, two = chat.results()
    assert waiting(one)
    assert two["metadata"]["status"] == "error" and "waiting for approval" in two["content"]
    assert len(chat.get("/api/proposals")["proposals"]) == 1


def test_changes_to_other_files_wait_together(chat, folder):
    chat.model([MOVE, ("edit_file", {"path": "old.py", "old_text": "x = 1", "new_text": "x = 3"})])
    chat.stream(prompt="go")
    first, second = chat.results()
    assert waiting(first) and waiting(second)
    assert chat.decide(first).get_json()["resume"] is False
    assert chat.decide(second).get_json()["resume"] is True


def test_plan_mode_changes_nothing(chat, folder):
    chat.mode("plan")
    model = chat.model([DELETE, MOVE], "Plan: delete it.")
    chat.stream(prompt="clean up")
    assert [r["metadata"]["status"] for r in chat.results()] == ["error", "error"]
    offered = {t["function"]["name"] for t in model.calls[0][1]}
    assert not {"delete_file", "rename_file"} & offered
    assert names(folder) == ["notes.txt", "old.py"]


def test_the_model_is_told_to_use_these_instead_of_commands(chat):
    model = chat.model("ok")
    chat.stream(prompt="hi")
    messages, tools = model.calls[0]
    assert "delete_file and rename_file, not with a command" in messages[0]["content"]
    assert {"delete_file", "rename_file"} <= {t["function"]["name"] for t in tools}


@pytest.mark.parametrize("command, advice", [
    ("del notes.txt", "call delete_file with path notes.txt"),
    ('ERASE /q "notes.txt"', "call delete_file with path notes.txt"),
    ("rm -f notes.txt old.py", "call delete_file once for each of: notes.txt, old.py"),
    ("mv old.py lib/new.py", "call rename_file with path old.py and new_path lib/new.py"),
    ("move /y old.py lib", "call rename_file with path old.py and new_path lib"),
    ("ren pkg\\inner.py outer.py", "path pkg\\inner.py and new_path pkg/outer.py"),
    ("rename old.py new.py", "call rename_file with path old.py and new_path new.py"),
])
def test_a_plain_file_command_is_sent_to_the_file_tools(chat, folder, command, advice):
    (folder / "pkg").mkdir()
    (folder / "pkg" / "inner.py").write_text("x = 1\n", encoding="utf-8")
    result = chat.ask("run_command", command=command)
    assert result["metadata"]["status"] == "error" and "mcp_call" not in result["metadata"]
    assert result["content"].startswith("Error: not run.") and advice in result["content"]
    assert (folder / "notes.txt").exists() and (folder / "old.py").exists()


@pytest.mark.parametrize("command", [
    "mkdir pkg", "mkdir -p a b", "mkdir lib && cd lib", "git mv old.py new.py", "rm -rf pkg", "rmdir pkg", "del /s notes.txt",
    "del *.txt", "rm missing.txt", "rm notes.txt && echo done", "mv old.py notes.txt extra",
    "del ..\\outside.txt", "del .env", "python -m pytest", "rm", "echo del notes.txt",
])
def test_other_commands_are_asked_about_as_before(chat, folder, command):
    (folder / "pkg").mkdir()
    (folder / ".env").write_text("A=1\n", encoding="utf-8")
    result = chat.ask("run_command", command=command)
    assert waiting(result) and result["metadata"]["mcp_call"]["arguments"] == {"command": command}


@pytest.mark.parametrize("command", ["mkdir lib", 'MD "new folder"', "mkdir -p a/b/c"])
def test_making_a_folder_is_first_answered_with_how_folders_appear(chat, folder, command):
    chat.model([("run_command", {"command": command})], [("run_command", {"command": command})])
    chat.stream(prompt="set up")
    first, second = chat.results()
    assert first["metadata"]["status"] == "error" and "make new folders" in first["content"]
    assert waiting(second)  # asked for again: the user decides


def test_the_answer_about_folders_is_given_once_in_a_chat(chat, folder):
    chat.ask("run_command", command="mkdir lib")
    assert waiting(chat.ask("run_command", command="mkdir lib"))


def test_a_file_command_the_user_always_allows_still_runs(chat, folder):
    command = "del notes.txt" if os.name == "nt" else "rm notes.txt"
    db = SessionLocal()
    Permissions(db, chat.id, folder).allow("command", command)
    db.close()
    result = chat.ask("run_command", command=command)
    assert result["metadata"]["auto"] and not (folder / "notes.txt").exists()


def test_planning_knows_what_it_can_do_later(chat):
    chat.mode("plan")
    model = chat.model("Plan: rename it.")
    chat.stream(prompt="tidy")
    assert "delete and rename files with your own tools" in model.calls[0][0][0]["content"]


def test_the_model_may_call_several_tools_at_once(chat):
    model = chat.model("ok")
    chat.stream(prompt="hi")
    assert "several tools in one reply" in model.calls[0][0][0]["content"]


def test_an_older_database_gains_the_new_columns(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with engine.connect() as conn:
        conn.exec_driver_sql("CREATE TABLE file_proposals (id INTEGER PRIMARY KEY, session_id TEXT)")
        conn.commit()
    init_db(engine)
    init_db(engine)  # safe to repeat
    with engine.connect() as conn:
        columns = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(file_proposals)")}
    engine.dispose()
    assert {"action", "new_path", "old_bytes"} <= columns
