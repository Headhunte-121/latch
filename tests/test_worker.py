"""The worker: a second model that takes reading jobs and can change nothing."""
import json
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest

import app as app_module
from core.agent import worker as worker_module
from core.agent.worker import run_worker
from core.inference.ollama_client import ModelError
from fakes import FakeModel


@pytest.fixture
def folder():
    path = Path(tempfile.mkdtemp(prefix="agent_worker_test_")).resolve()
    (path / "auth.py").write_text("def check_login(user):\n    return user.ok\n", encoding="utf-8")
    (path / ".env").write_text("TOKEN=zq81kk\n", encoding="utf-8")
    yield path
    shutil.rmtree(path, ignore_errors=True)


def helper(*script, num_ctx=8192):
    model = FakeModel(*script, num_ctx=num_ctx)
    model.model = "small-helper"
    return model


@pytest.fixture
def chat(folder, monkeypatch):
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"worker-{uuid.uuid4()}"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(folder)})

    class Chat:
        def models(self, main, worker):
            monkeypatch.setattr(app_module, "model_client", main)
            real = app_module.models_hub.client
            monkeypatch.setattr(app_module.models_hub, "client",
                                lambda role="main": worker if role == "worker" else real(role))
            return main, worker

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

        def stream(self, **body):
            response = client.post("/api/chat/stream", headers=headers, json=body)
            assert response.status_code == 200, response.get_data(as_text=True)
            return [json.loads(line) for line in response.get_data(as_text=True).splitlines()]

    yield Chat()
    app_module.mcp_manager.close_all()


ASK = [("ask_worker", {"job": "Where are logins checked?"})]


def test_the_main_model_gets_the_workers_short_answer(chat):
    main, worker = chat.models(
        FakeModel(ASK, "Logins are checked in auth.py."),
        helper([("search_code", {"query": "login"})], [("read_file", {"path": "auth.py"})],
               "check_login in auth.py, line 1."))
    events = chat.stream(prompt="where are logins checked?")
    assert [e["reason"] for e in events if e["type"] == "done"] == ["complete"]

    result = main.calls[1][0][-1]
    assert result["role"] == "tool" and "check_login in auth.py, line 1." in result["content"]
    assert "worker model small-helper. It read: auth.py." in result["content"]
    assert "read a file yourself before changing it" in result["content"]

    # The worker started fresh: its own rules, the job, and nothing of the chat.
    messages, tools = worker.calls[0]
    assert messages[0]["content"].startswith("You are a helper inside Latch")
    assert messages[1:] == [{"role": "user", "content": "Where are logins checked?"}]
    assert {t["function"]["name"] for t in tools} == {"list_files", "read_file", "search_code"}
    assert "def check_login" in worker.calls[2][0][-1]["content"]


def test_the_tool_and_its_rule_appear_only_with_a_worker(chat):
    main, _ = chat.models(FakeModel("hi"), None)
    chat.stream(prompt="hi")
    messages, tools = main.calls[0]
    assert "ask_worker" not in {t["function"]["name"] for t in tools}
    assert "ask_worker" not in messages[0]["content"]

    main, _ = chat.models(FakeModel("hi"), helper())
    chat.stream(prompt="hi")
    messages, tools = main.calls[0]
    assert "ask_worker" in {t["function"]["name"] for t in tools}
    assert "hand the job to ask_worker" in messages[0]["content"]


@pytest.mark.parametrize("request_", [
    ("edit_file", {"path": "auth.py", "old_text": "ok", "new_text": "admin"}),
    ("write_file", {"path": "new.py", "content": "x"}),
    ("delete_file", {"path": "auth.py"}),
    ("run_command", {"command": "echo hi"}),
    ("ask_worker", {"job": "again"}),
])
def test_the_worker_can_change_nothing(folder, request_):
    worker = helper([request_], "Done.")
    answer, worked = run_worker(worker, folder, "change it")
    assert worked and (folder / "auth.py").read_text(encoding="utf-8").endswith("user.ok\n")
    assert not (folder / "new.py").exists()
    assert "you can only use list_files, read_file, search_code" in worker.calls[1][0][-1]["content"]


def test_the_worker_cannot_read_credential_files(folder):
    worker = helper([("read_file", {"path": ".env"})], "I could not read it.")
    answer, _ = run_worker(worker, folder, "what is the token?")
    assert "zq81kk" not in worker.calls[1][0][-1]["content"] and "zq81kk" not in answer
    assert "It read no files." in answer


def test_a_failing_worker_is_reported_as_an_error(chat):
    main, _ = chat.models(FakeModel(ASK, "I will look myself."),
                          helper(ModelError("Cannot reach Ollama.")))
    chat.stream(prompt="go")
    result = main.calls[1][0][-1]["content"]
    assert result.startswith("Error: the worker model failed") and "Cannot reach Ollama" in result


def test_a_worker_that_never_finishes_is_stopped(folder, monkeypatch):
    monkeypatch.setattr(worker_module, "MAX_WORKER_STEPS", 3)
    worker = helper(*[[("search_code", {"query": f"q{n}"})] for n in range(3)])
    answer, worked = run_worker(worker, folder, "search forever")
    assert not worked and "did not finish within 3 steps" in answer and len(worker.calls) == 3


def test_an_empty_answer_is_an_error(folder):
    answer, worked = run_worker(helper({"content": ""}), folder, "anything")
    assert not worked and "empty answer" in answer


def test_a_long_answer_is_cut(folder):
    answer, worked = run_worker(helper("word " * 5000), folder, "say a lot")
    assert worked and "result cut off" in answer and len(answer) < 8000


def test_long_reading_jobs_stay_within_the_workers_window(folder):
    for n in range(8):
        (folder / f"big{n}.txt").write_text(f"line {n} of a long file\n" * 900, encoding="utf-8")
    worker = helper(*[[("read_file", {"path": f"big{n}.txt"})] for n in range(8)], "Read them.",
                    num_ctx=4096)
    run_worker(worker, folder, "read every big file")
    for messages, tools in worker.calls:
        assert sum(len(json.dumps(m)) for m in messages) / 3.6 < 4096


def test_plan_mode_keeps_the_worker(chat):
    assert chat.post("/api/permissions", mode="plan").status_code == 200
    main, _ = chat.models(FakeModel(ASK, "Plan: change auth.py."), helper("In auth.py."))
    chat.stream(prompt="plan it")
    assert "ask_worker" in {t["function"]["name"] for t in main.calls[0][1]}
    assert "In auth.py." in main.calls[1][0][-1]["content"]


def test_the_worker_job_is_offered_in_the_model_panel():
    data = app_module.app.test_client().get("/api/settings").get_json()
    assert "worker" in data["roles"]
    gemini = next(p for p in data["providers"] if p["id"] == "gemini")
    assert gemini["picks"]["worker"] == gemini["picks"]["helper"]
