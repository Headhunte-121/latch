"""
Tests for project discovery, secret protection, tolerant editing, safety checks on
proposed changes, the code map and chat housekeeping.
"""
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import pytest

import app as app_module
from core.aci.sandbox import is_secret_file, list_workspace_files, search_workspace_files
from core.agent.codemap import definitions, project_map
from core.agent.editing import EditError, added_placeholder, replace_block, syntax_problem
from fakes import FakeModel


def write(root: Path, name: str, text: str = "x\n") -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


@pytest.fixture
def folder():
    path = Path(tempfile.mkdtemp(prefix="agent_improve_test_")).resolve()
    yield path
    shutil.rmtree(path, ignore_errors=True)


def names(files):
    return {f["path"] for f in files}


# ---------------------------------------------------------------- discovery
def test_gitignore_rules_are_followed(folder):
    write(folder, ".gitignore",
          "# comment\nbuild/\n*.log\n!keep.log\n/top.txt\ndocs/**/draft.md\n")
    for name in ["build/a.py", "src/build/b.py", "x.log", "src/y.log", "keep.log", "top.txt",
                 "src/top.txt", "docs/draft.md", "docs/a/b/draft.md", "docs/final.md",
                 "buildfile.py", "node_modules/pkg/index.js"]:
        write(folder, name)
    assert names(list_workspace_files(folder)) == {
        ".gitignore", "keep.log", "src/top.txt", "docs/final.md", "buildfile.py"}
    assert [m["file"] for m in search_workspace_files(folder, "x")] == [
        ".gitignore", "buildfile.py", "keep.log", "docs/final.md", "src/top.txt"]


def test_unusual_gitignore_lines_do_not_break_listing(folder):
    write(folder, ".gitignore", "[\n[z-a]\n!\n/\nfile[0-9].txt\n")
    write(folder, "file1.txt")
    write(folder, "other.txt")
    assert "other.txt" in names(list_workspace_files(folder))
    assert "file1.txt" not in names(list_workspace_files(folder))


def test_binary_files_are_not_searched(folder):
    (folder / "blob.bin").write_bytes(b"needle\0\0\0")
    write(folder, "a.txt", "needle\n")
    assert [m["file"] for m in search_workspace_files(folder, "needle")] == ["a.txt"]


def test_links_leaving_the_project_are_not_followed(folder):
    outside = Path(tempfile.mkdtemp(prefix="agent_outside_test_")).resolve()
    (outside / "private.txt").write_text("OUTSIDE\n", encoding="utf-8")
    link = folder / "link"
    try:
        if os.name == "nt":
            made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)],
                                  capture_output=True).returncode == 0
        else:
            os.symlink(outside, link, target_is_directory=True)
            made = True
        if not made:
            pytest.skip("cannot create a directory link here")
        assert names(list_workspace_files(folder)) == set()
        assert search_workspace_files(folder, "OUTSIDE") == []
    finally:
        if link.exists():
            os.rmdir(link) if os.name == "nt" else link.unlink()
        shutil.rmtree(outside, ignore_errors=True)


# ---------------------------------------------------------------- secrets
@pytest.mark.parametrize("name, secret", [
    (".env", True), (".ENV", True), (".env.local", True), (".env.", True), (".env::$DATA", True),
    ("deploy/server.pem", True), ("id_ed25519", True), ("credentials.json", True),
    ("secrets.yaml", True), (".npmrc", True),
    (".env.example", False), ("secrets.py", False), ("environment.py", False), ("keys.md", False),
])
def test_secret_file_names(name, secret):
    assert is_secret_file(name) is secret


# ---------------------------------------------------------------- tools through the app
@pytest.fixture
def chat(folder, monkeypatch):
    client = app_module.app.test_client()
    sid = f"improve-{uuid.uuid4()}"
    headers = {"X-Session-ID": sid}
    client.post("/api/session/workspace", headers=headers, json={"path": str(folder)})

    class Chat:
        session_id = sid

        def run(self, *script, prompt="go"):
            model = FakeModel(*script)
            monkeypatch.setattr(app_module, "model_client", model)
            reply = client.post("/chat", headers=headers, json={"prompt": prompt})
            assert reply.status_code == 200, reply.get_data(as_text=True)
            data = reply.get_json()
            data["tools"] = [m for m in data["history"] if m["role"] == "tool"]
            return data, model

        def get(self, url):
            return client.get(url, headers=headers).get_json()

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

    return Chat()


def test_the_model_never_sees_secrets_but_the_user_does(chat, folder):
    write(folder, ".env", "API_TOKEN=dummy-value-for-test\n")
    write(folder, "app.py", "print('API_TOKEN')\n")
    data, model = chat.run(
        [("read_file", {"path": ".env"}), ("search_code", {"query": "API_TOKEN"}),
         ("list_files", {}), ("write_file", {"path": ".env", "content": "A=1\n"}),
         ("edit_file", {"path": ".env", "old_text": "A", "new_text": "B"})], "ok")
    everything = str(model.calls)
    assert "dummy-value-for-test" not in everything
    statuses = [t["metadata"]["status"] for t in data["tools"]]
    assert statuses == ["error", "ok", "ok", "error", "error"]
    assert data["tools"][2]["content"] == "app.py"
    assert ".env" in names(chat.get("/api/files")["files"])


def test_indentation_differences_are_tolerated(chat, folder):
    write(folder, "stack.py", "class Stack:\n    def peek(self):\n        return self.items[-1]\n")
    data, _ = chat.run([("edit_file", {
        "path": "stack.py",
        "old_text": "def peek(self):\n    return self.items[-1]",
        "new_text": "def peek(self):\n    if not self.items:\n        return None\n"
                    "    return self.items[-1]"})])
    proposal = data["proposal"]
    assert chat.post(f"/api/proposals/{proposal['id']}/decision",
                     decision="approve").status_code == 200
    assert (folder / "stack.py").read_text(encoding="utf-8") == (
        "class Stack:\n    def peek(self):\n        if not self.items:\n"
        "            return None\n        return self.items[-1]\n")


@pytest.mark.parametrize("path, content, reason", [
    ("a.py", "def f(:\n    pass\n", "valid py"),
    ("a.json", '{"a": 1,}', "valid json"),
    ("a.toml", "a = = 1", "valid toml"),
    ("a.py", "def f():\n    pass\n\n# ... rest of the code unchanged\n", "stand in for real code"),
])
def test_broken_changes_are_returned_to_the_model(chat, folder, path, content, reason):
    data, model = chat.run([("write_file", {"path": path, "content": content})], "ok")
    assert data["proposal"] is None and reason in data["tools"][0]["content"]
    assert not (folder / path).exists()
    assert reason in model.calls[1][0][-1]["content"]  # the model gets to fix it


def test_a_file_that_was_already_broken_can_still_be_edited(chat, folder):
    write(folder, "bad.py", "def f(:\n    x = 1\n")
    data, _ = chat.run([("edit_file", {"path": "bad.py", "old_text": "x = 1", "new_text": "x = 2"})])
    assert data["proposal"] is not None


def test_empty_new_file_can_be_created(chat, folder):
    data, _ = chat.run([("write_file", {"path": "pkg/__init__.py", "content": ""})])
    assert data["proposal"] is not None


# ---------------------------------------------------------------- editing functions
def test_replace_block_variants():
    assert replace_block("a = 1\nb = 2\n", "a = 1", "a = 3") == "a = 3\nb = 2\n"
    # trailing spaces in the file
    assert replace_block("x = 1  \ny = 2\n", "x = 1\ny = 2\n", "z\n") == "z\n"
    # removing lines
    assert replace_block("  a\n  b\n  c\n", "b\n", "") == "  a\n  c\n"
    # model indented more than the file
    assert replace_block("def f():\n    pass\n", "    def f():\n        pass", "    def g():\n        pass") \
        == "def g():\n    pass\n"


@pytest.mark.parametrize("content, old, message", [
    ("a\na\n", "a", "appears 2 times"),
    ("    x  \n        y\n    x\n", "x \n", "matches 2 places"),
    ("one\ntwo\n", "   \n  \n  ", "blank"),
    ("alpha = 1\n", "something else entirely", "Read the file again"),
])
def test_replace_block_refusals(content, old, message):
    with pytest.raises(EditError, match=message):
        replace_block(content, old, "new")


def test_a_near_miss_shows_the_closest_text():
    content = "def total(items):\n    return sum(item.price for item in items)\n"
    with pytest.raises(EditError) as error:
        replace_block(content, "    return sum(item['price'] for item in items)", "    return 0")
    assert "line 2" in str(error.value) and "item.price" in str(error.value)


def test_different_structure_is_not_treated_as_indentation():
    content = "if a:\n    b()\nc()\n"
    with pytest.raises(EditError):
        replace_block(content, "if a:\n    b()\n    c()", "pass")


def test_placeholder_and_syntax_checks():
    assert added_placeholder("", "x = 1\n# ... existing code ...\n")
    assert added_placeholder("", "// rest of the file remains the same\n")
    assert added_placeholder("# ... existing code ...", "# ... existing code ...") is None
    assert added_placeholder("", "    # existing methods ...\n")
    for fine in ("# Return the remaining items", "# check existing code paths", "x = ...", "# TODO",
                 "# Loading... see the other module", "# ...", "# Keeps the rest of the list"):
        assert added_placeholder("", fine) is None, fine
    assert syntax_problem("notes.md", None, "def (") is None
    assert syntax_problem("a.py", "x = 1", "x = (") and syntax_problem("a.py", "x = (", "x = (") is None


# ---------------------------------------------------------------- code map
def test_code_map_lists_definitions(folder):
    write(folder, "pkg/shapes.py",
          "def area(a):\n    pass\n\nclass Box:\n    def __init__(self):\n        pass\n"
          "    def volume(self):\n        pass\n")
    write(folder, "web/app.ts", "export function start() {}\nexport const port = 1\nclass Server {}\n")
    write(folder, "broken.py", "def (")
    write(folder, ".env", "A=1\n")
    assert project_map(folder).splitlines() == [
        "broken.py", "pkg/shapes.py: area, Box(volume)", "web/app.ts: start, port, Server"]
    assert definitions("readme.md", "def x():") == []


def test_code_map_stays_small(folder):
    for i in range(80):
        write(folder, f"m{i:02}.py", "".join(f"def function_number_{n}():\n    pass\n" for n in range(40)))
    overview = project_map(folder)
    assert len(overview) < 4000 and "more files" in overview


# ---------------------------------------------------------------- chat housekeeping
def test_a_chat_is_named_after_its_first_message(chat):
    chat.run("hi", prompt="Please explain   the parser module in some detail, thank you very much")
    chat.run("sure", prompt="second message")
    [mine] = [s for s in chat.get("/api/sessions")["sessions"] if s["session_id"] == chat.session_id]
    assert mine["name"].startswith("Please explain the parser module") and mine["name"].endswith("…") and len(mine["name"]) <= 48  # cut at a word


def test_clearing_a_chat_drops_waiting_requests(chat, folder):
    data, _ = chat.run([("write_file", {"path": "new.txt", "content": "x\n"}),
                        ("project__append_note", {"text": "n"})])
    proposal, [call] = data["proposal"], data["mcp_calls"]
    chat.post("/clear")
    assert chat.get("/api/proposals")["proposals"] == []
    assert [c["status"] for c in chat.get("/api/mcp/calls")["calls"]] == ["REJECTED"]
    for url in (f"/api/proposals/{proposal['id']}/decision", f"/api/mcp/calls/{call['id']}/decision"):
        assert chat.post(url, decision="approve").status_code == 400
    assert not (folder / "new.txt").exists()


def test_status_checks_do_not_create_chats(monkeypatch):
    monkeypatch.setattr(app_module, "model_client", FakeModel())
    client = app_module.app.test_client()
    count = lambda: len(app_module.app.test_client().get(
        "/api/sessions", headers={"X-Session-ID": "status-observer"}).get_json()["sessions"])
    before = count()
    assert client.get("/api/system/status").get_json()["session_id"] is None
    assert client.get("/api/system/status", headers={"X-Session-ID": "never-created"}).status_code == 200
    assert count() == before


def test_two_requests_creating_one_chat_do_not_fail(monkeypatch):
    """Simulates the second request finding the row missing just before the first saves it."""
    from sqlalchemy.orm import Query
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"race-{uuid.uuid4()}"}
    assert client.get("/api/session/info", headers=headers).status_code == 200
    original = Query.first
    seen = []

    def miss_once(query):
        if not seen:
            seen.append(True)
            return None
        return original(query)

    monkeypatch.setattr(Query, "first", miss_once)
    assert client.get("/api/session/info", headers=headers).status_code == 200
    assert seen


def test_a_crashing_tool_does_not_stay_running(chat, monkeypatch):
    data, _ = chat.run([("project__append_note", {"text": "n"})])
    [call] = data["mcp_calls"]
    monkeypatch.setattr(app_module.mcp_manager, "call",
                        lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    decided = chat.post(f"/api/mcp/calls/{call['id']}/decision", decision="approve").get_json()
    assert decided["call"]["status"] == "FAILED" and "boom" in decided["call"]["result"]
