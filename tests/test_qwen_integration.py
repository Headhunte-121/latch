import json
import pytest
import tempfile
import shutil
import urllib.request
from pathlib import Path
from app import app
from model_adapter import MODEL


def model_available() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as resp:
            return MODEL in [m.get("name") for m in json.load(resp).get("models", [])]
    except Exception:
        return False


# Needs a real model, so it is skipped on machines (and CI) without one.
pytestmark = pytest.mark.skipif(not model_available(), reason=f"Ollama with {MODEL} is not running")


@pytest.fixture
def workspace_with_code():
    tmp_dir = tempfile.mkdtemp(prefix="agent_qwen_test_")
    ws = Path(tmp_dir).resolve()
    (ws / "math_utils.py").write_text("def add(a, b):\n    return a - b  # buggy!\n", encoding="utf-8")
    yield ws
    shutil.rmtree(tmp_dir, ignore_errors=True)


def test_qwen_propose_edit_and_approval_flow(workspace_with_code):
    app.config["TESTING"] = True
    with app.test_client() as client:
        sid = "qwen-live-test-session"

        # 1. Configure workspace
        ws_resp = client.post(
            "/api/session/workspace",
            headers={"X-Session-ID": sid},
            json={"workspace": str(workspace_with_code)},
        )
        assert ws_resp.status_code == 200

        # 2. Ask Qwen in /chat to output the propose_edit JSON
        prompt = (
            "Output ONLY the JSON tool call for propose_edit to fix math_utils.py:\n"
            '```json\n{"tool": "propose_edit", "args": {"path": "math_utils.py", "new_content": "def add(a, b):\\n    return a + b\\n"}}\n```'
        )

        chat_resp = client.post(
            "/chat",
            headers={"X-Session-ID": sid},
            json={"prompt": prompt, "session_id": sid},
        )
        assert chat_resp.status_code == 200
        data = chat_resp.get_json()

        print("\nDEBUG MODEL REPLY:\n", data.get("response"))
        assert data.get("proposal") is not None, f"Model reply was: {data.get('response')}"
        proposal = data["proposal"]
        assert proposal["file_path"] == "math_utils.py"
        assert proposal["status"] == "PENDING"
        assert "return a + b" in proposal["diff"]

        # 3. Approve proposal
        decide_resp = client.post(
            f"/api/proposals/{proposal['id']}/decision",
            headers={"X-Session-ID": sid},
            json={"decision": "approve"},
        )
        assert decide_resp.status_code == 200
        assert decide_resp.get_json()["status"] == "APPROVED"

        # Verify file on disk IS updated now!
        after_file = (workspace_with_code / "math_utils.py").read_text(encoding="utf-8")
        assert "return a + b" in after_file
