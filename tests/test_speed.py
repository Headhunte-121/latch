"""Speed: reaching Ollama directly, timing each call, and preparing the model while you type."""
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import app as app_module
from core.agent import Agent
from core.inference.base import prefer_ipv4
from core.inference.ollama_client import OllamaClient
from core.inference.providers import build_client
from db import SessionLocal
from fakes import FakeModel


@pytest.mark.parametrize("given, expected", [
    ("http://localhost:11434/api/chat", "http://127.0.0.1:11434/api/chat"),
    ("http://LOCALHOST/v1", "http://127.0.0.1/v1"),
    ("http://user:pass@localhost:1234/v1", "http://user:pass@127.0.0.1:1234/v1"),
    ("http://[::1]:11434", "http://[::1]:11434"),
    ("http://localhost.example.com/v1", "http://localhost.example.com/v1"),
    ("https://api.example.com/v1", "https://api.example.com/v1"),
    ("not a url", "not a url"),
])
def test_localhost_is_reached_over_ipv4(given, expected):
    assert prefer_ipv4(given) == expected


def test_ollama_and_your_own_server_use_ipv4(monkeypatch, tmp_path):
    assert OllamaClient().api_url.startswith("http://127.0.0.1:11434/")
    monkeypatch.setenv("LATCH_OLLAMA_URL", "http://localhost:9999")
    assert OllamaClient.from_env().api_url == "http://127.0.0.1:9999/api/chat"
    monkeypatch.setenv("LATCH_CUSTOM_URL", "http://localhost:1234/v1")
    custom = build_client("custom", "m", 8192, tmp_path / ".env", 0.3)
    assert custom.base_url == "http://127.0.0.1:1234/v1" and not custom.problem


class FakeOllama(BaseHTTPRequestHandler):
    received = []

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.received.append(payload)
        done = {"done": True, "message": {"content": "ok"}, "prompt_eval_count": 900,
                "eval_count": 1, "prompt_eval_duration": 123_000_000,
                "eval_duration": 45_000_000, "load_duration": 2_000_000_000}
        lines = [done] if not payload["stream"] else [{"message": {"content": "ok"}}, done]
        self.send_response(200)
        self.end_headers()
        self.wfile.write("".join(json.dumps(line) + "\n" for line in lines).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def ollama():
    FakeOllama.received = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield OllamaClient(api_url=f"http://127.0.0.1:{server.server_port}/api/chat")
    server.shutdown()


def test_each_call_reports_where_its_time_went(ollama):
    done = [e for e in ollama.stream_chat([{"role": "user", "content": "hi"}])
            if e["type"] == "done"][0]
    stats = done["stats"]
    assert (stats["prompt_seconds"], stats["reply_seconds"], stats["load_seconds"]) == (
        0.123, 0.045, 2.0)


def test_preparing_sends_the_same_request_with_one_token(ollama):
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    list(ollama.stream_chat(messages, tools))
    ollama.prepare(messages, tools)
    real, prepared = FakeOllama.received
    assert prepared["options"].pop("num_predict") == 1 and prepared.pop("stream") is False
    real.pop("stream")
    assert prepared == real  # anything else different would stop Ollama reusing it


class Preparing(FakeModel):
    provider = "ollama"

    def __init__(self, *script):
        super().__init__(*script)
        self.prepared = []

    def prepare(self, messages, tools=None):
        self.prepared.append((messages, tools))


def test_warm_reads_the_chat_exactly_as_the_next_request_begins(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    sid = f"speed-{uuid.uuid4()}"
    client = app_module.app.test_client()
    client.post("/api/session/workspace", headers={"X-Session-ID": sid}, json={"path": str(tmp_path)})
    model = Preparing("Hello.", "Next.")
    agent = Agent(model, app_module.mcp_manager, SessionLocal, commands=False)
    list(agent.run(sid, tmp_path, "hi"))
    assert agent.warm(sid, tmp_path) is True
    list(agent.run(sid, tmp_path, "and now?"))
    (prepared, prepared_tools), (real, real_tools) = model.prepared[0], model.calls[1]
    assert real[:len(prepared)] == prepared and prepared_tools == real_tools
    assert real[len(prepared):] == [{"role": "user", "content": "and now?"}]


def test_a_model_that_cannot_prepare_is_left_alone(tmp_path):
    agent = Agent(FakeModel(), app_module.mcp_manager, SessionLocal)
    assert agent.warm("anything", tmp_path) is False


@pytest.fixture
def chat(monkeypatch, tmp_path):
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"speed-{uuid.uuid4()}"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(tmp_path)})
    return lambda: client.post("/api/chat/warm", headers=headers).get_json()


def test_the_page_can_ask_for_a_head_start(chat, monkeypatch):
    model = Preparing()
    monkeypatch.setattr(app_module, "model_client", model)
    assert chat() == {"status": "warming"}
    for _ in range(100):
        if model.prepared:
            break
        time.sleep(0.05)
    assert model.prepared and model.prepared[0][0][0]["role"] == "system"


def test_cloud_models_are_never_sent_a_head_start(chat, monkeypatch):
    model = Preparing()
    model.provider = "gemini"
    monkeypatch.setattr(app_module.models_hub, "client", lambda role="main": model)
    assert chat()["status"] == "skipped" and not model.prepared


def test_no_head_start_while_the_chat_is_working(chat, monkeypatch):
    model = Preparing()
    monkeypatch.setattr(app_module, "model_client", model)

    class EveryChatIsBusy(set):
        def __contains__(self, item):
            return True

    monkeypatch.setattr(app_module, "_busy_sessions", EveryChatIsBusy())
    assert chat()["reason"] == "The chat is working" and not model.prepared
