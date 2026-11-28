import os
import shutil
import tempfile
from pathlib import Path
import pytest

from app import app
from tool_executor import (
    validate_workspace,
    resolve_safe_path,
    list_workspace_files,
    read_workspace_file,
    search_workspace_files,
    generate_diff,
    compute_content_hash,
    apply_approved_file_write,
)


@pytest.fixture
def temp_workspace():
    """Create a temporary workspace directory populated with sample files."""
    tmp_dir = tempfile.mkdtemp(prefix="agent_ws_test_")
    ws_path = Path(tmp_dir).resolve()

    # Create test files
    (ws_path / "hello.py").write_text("def hello():\n    print('Hello World')\n", encoding="utf-8")
    (ws_path / "config.txt").write_text("PORT=8000\nENV=production\n", encoding="utf-8")

    sub = ws_path / "subdir"
    sub.mkdir(parents=True, exist_ok=True)
    (sub / "nested.md").write_text("# Documentation\nNested file here.\n", encoding="utf-8")

    yield ws_path

    # Cleanup
    shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.fixture
def client():
    """Flask test client."""
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


# ===========================================================================
# 1. Workspace Boundary Validation & Path Traversal Prevention
# ===========================================================================
def test_validate_workspace_valid_and_invalid(temp_workspace):
    assert validate_workspace(str(temp_workspace)) == temp_workspace

    with pytest.raises(ValueError):
        validate_workspace("")

    with pytest.raises(FileNotFoundError):
        validate_workspace(str(temp_workspace / "non_existent_folder_xyz"))


def test_path_traversal_attempts_blocked(temp_workspace):
    # Attempting to escape with ..
    with pytest.raises(PermissionError):
        resolve_safe_path(temp_workspace, "../../../Windows/System32/drivers/etc/hosts")

    with pytest.raises(PermissionError):
        resolve_safe_path(temp_workspace, "subdir/../../outside.txt")

    # Attempting absolute path outside workspace
    outside_file = Path(tempfile.gettempdir()).resolve() / "outside.txt"
    outside_file.write_text("secret", encoding="utf-8")
    try:
        with pytest.raises(PermissionError):
            resolve_safe_path(temp_workspace, str(outside_file))
    finally:
        outside_file.unlink(missing_ok=True)


def test_file_not_found_and_not_regular_file(temp_workspace):
    with pytest.raises(FileNotFoundError):
        resolve_safe_path(temp_workspace, "does_not_exist.txt", must_exist=True)

    with pytest.raises(ValueError):
        # directory where file expected
        resolve_safe_path(temp_workspace, "subdir", must_exist=True)


# ===========================================================================
# 2. Read-Only Tools (list, read, search)
# ===========================================================================
def test_list_files(temp_workspace):
    files = list_workspace_files(temp_workspace)
    rel_paths = [f["path"] for f in files]
    assert "hello.py" in rel_paths
    assert "config.txt" in rel_paths
    assert "subdir/nested.md" in rel_paths


def test_read_file(temp_workspace):
    content = read_workspace_file(temp_workspace, "hello.py")
    assert "def hello():" in content


def test_search_code(temp_workspace):
    matches = search_workspace_files(temp_workspace, "PORT")
    assert len(matches) == 1
    assert matches[0]["file"] == "config.txt"
    assert "PORT=8000" in matches[0]["text"]


# ===========================================================================
# 3. Diff Generation & Proposal Creation
# ===========================================================================
def test_generate_diff():
    old = "line 1\nline 2\n"
    new = "line 1\nline 2 modified\nline 3 added\n"
    diff = generate_diff("sample.txt", old, new)
    assert "--- a/sample.txt" in diff
    assert "+++ b/sample.txt" in diff
    assert "-line 2" in diff
    assert "+line 2 modified" in diff


# ===========================================================================
# 4. Session Isolation & API Workflow
# ===========================================================================
def test_session_isolation(client, temp_workspace):
    # Session A sets workspace
    sid_a = "session-test-alpha"
    resp = client.post(
        "/api/session/workspace",
        headers={"X-Session-ID": sid_a},
        json={"workspace": str(temp_workspace)},
    )
    assert resp.status_code == 200
    assert resp.get_json()["workspace"] == str(temp_workspace)

    # Session B is fresh and does NOT have workspace
    sid_b = "session-test-beta"
    resp_b = client.get("/api/session/info", headers={"X-Session-ID": sid_b})
    assert resp_b.status_code == 200
    assert resp_b.get_json()["workspace"] is None

    # Session B cannot list files without workspace
    resp_files_b = client.get("/api/files", headers={"X-Session-ID": sid_b})
    assert resp_files_b.status_code == 400
    assert "No workspace configured" in resp_files_b.get_json()["error"]

    # Session A CAN list files
    resp_files_a = client.get("/api/files", headers={"X-Session-ID": sid_a})
    assert resp_files_a.status_code == 200
    assert len(resp_files_a.get_json()["files"]) >= 3


def test_proposal_approval_modifies_file(client, temp_workspace):
    sid = "session-approval-test"
    client.post(
        "/api/session/workspace",
        headers={"X-Session-ID": sid},
        json={"workspace": str(temp_workspace)},
    )

    # 1. Propose edit
    new_content = "def hello():\n    print('Hello Approved World!')\n"
    resp = client.post(
        "/api/proposals",
        headers={"X-Session-ID": sid},
        json={"path": "hello.py", "new_content": new_content},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    proposal_id = data["proposal_id"]
    assert data["status"] == "PENDING"
    assert "Hello Approved World!" in data["diff"]

    # Verify file is NOT changed yet!
    orig_content = (temp_workspace / "hello.py").read_text(encoding="utf-8")
    assert "Hello Approved World!" not in orig_content

    # 2. Approve proposal
    resp_decide = client.post(
        f"/api/proposals/{proposal_id}/decision",
        headers={"X-Session-ID": sid},
        json={"decision": "approve"},
    )
    assert resp_decide.status_code == 200
    assert resp_decide.get_json()["status"] == "APPROVED"

    # Verify file on disk IS now changed!
    updated_content = (temp_workspace / "hello.py").read_text(encoding="utf-8")
    assert updated_content == new_content


def test_proposal_rejection_leaves_file_untouched(client, temp_workspace):
    sid = "session-rejection-test"
    client.post(
        "/api/session/workspace",
        headers={"X-Session-ID": sid},
        json={"workspace": str(temp_workspace)},
    )

    original_content = (temp_workspace / "config.txt").read_text(encoding="utf-8")

    # 1. Propose edit
    bad_content = "PORT=9999\nENV=corrupted\n"
    resp = client.post(
        "/api/proposals",
        headers={"X-Session-ID": sid},
        json={"path": "config.txt", "new_content": bad_content},
    )
    assert resp.status_code == 200
    proposal_id = resp.get_json()["proposal_id"]

    # 2. Reject proposal
    resp_decide = client.post(
        f"/api/proposals/{proposal_id}/decision",
        headers={"X-Session-ID": sid},
        json={"decision": "reject"},
    )
    assert resp_decide.status_code == 200
    assert resp_decide.get_json()["status"] == "REJECTED"

    # Verify file on disk is STRICTLY UNTOUCHED
    current_content = (temp_workspace / "config.txt").read_text(encoding="utf-8")
    assert current_content == original_content


def test_cross_session_approval_blocked(client, temp_workspace):
    sid_a = "session-owner"
    sid_b = "session-intruder"

    client.post(
        "/api/session/workspace",
        headers={"X-Session-ID": sid_a},
        json={"workspace": str(temp_workspace)},
    )

    # Session A creates proposal
    resp = client.post(
        "/api/proposals",
        headers={"X-Session-ID": sid_a},
        json={"path": "hello.py", "new_content": "# hacked\n"},
    )
    proposal_id = resp.get_json()["proposal_id"]

    # Session B attempts to approve Session A's proposal
    resp_intruder = client.post(
        f"/api/proposals/{proposal_id}/decision",
        headers={"X-Session-ID": sid_b},
        json={"decision": "approve"},
    )
    # Must be blocked!
    assert resp_intruder.status_code in (400, 403, 404)

    # Proposal remains PENDING
    proposals_a = client.get("/api/proposals", headers={"X-Session-ID": sid_a}).get_json()["proposals"]
    assert any(p["id"] == proposal_id and p["status"] == "PENDING" for p in proposals_a)


def test_open_workspace_in_explorer_endpoint(client, temp_workspace, monkeypatch):
    sid = "session-open-explorer"
    client.post(
        "/api/session/workspace",
        headers={"X-Session-ID": sid},
        json={"workspace": str(temp_workspace)},
    )

    # Mock os.startfile so it does not pop up a window during automated test
    called_paths = []
    if hasattr(os, "startfile"):
        monkeypatch.setattr(os, "startfile", lambda p: called_paths.append(p))
    else:
        monkeypatch.setattr("subprocess.run", lambda args: called_paths.append(args[1]))

    resp = client.post("/api/workspace/open", headers={"X-Session-ID": sid})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "opened"
    assert len(called_paths) == 1
    assert str(temp_workspace) in called_paths[0]


def test_extract_tool_calls_multi_syntax():
    from app import extract_tool_calls

    # Python-style call
    py_text = 'I will inspect the file:\n```python\nread_file(path="config.py")\n```'
    calls = extract_tool_calls(py_text)
    assert len(calls) == 1
    assert calls[0]["tool"] == "read_file"
    assert calls[0]["args"]["path"] == "config.py"

    # Multi-line NDJSON
    ndjson_text = (
        'Here are the files:\n```json\n'
        '{"tool": "read_file", "args": {"path": "config.py"}}\n'
        '{"tool": "read_file", "args": {"path": "app.py"}}\n'
        '```'
    )
    calls_multi = extract_tool_calls(ndjson_text)
    assert len(calls_multi) == 2
    assert calls_multi[0]["args"]["path"] == "config.py"
    assert calls_multi[1]["args"]["path"] == "app.py"


def test_auto_file_detection_in_chat(client, temp_workspace, monkeypatch):
    sid = "session-auto-file"
    client.post(
        "/api/session/workspace",
        headers={"X-Session-ID": sid},
        json={"workspace": str(temp_workspace)},
    )

    captured_prompt = []

    def mock_gen(prompt, system_prompt=None):
        captured_prompt.append(prompt)
        return "Summarized hello.py successfully."

    import app
    monkeypatch.setattr(app, "generate_response", mock_gen)

    # Prompt mentions existing file "hello.py"
    resp = client.post(
        "/chat",
        headers={"X-Session-ID": sid},
        json={"prompt": "Read hello.py and summarize the settings", "session_id": sid},
    )
    assert resp.status_code == 200
    assert len(captured_prompt) >= 1
    # Check that file content was automatically attached!
    assert "Active File 'hello.py' content:" in captured_prompt[0]
    assert "print('Hello World')" in captured_prompt[0]
