"""
Tests for the agent: tools, conversation memory, context budget, approvals,
streaming and stopping. A scripted model stands in for Ollama.
"""
import json
import shutil
import tempfile
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

import app as app_module
from core.agent import parse_text_tool_call
from core.agent.loop import MAX_STEPS
from core.agent.tools import names_in_message
from core.agent.history import count_tokens, estimate_correction, estimate_tokens, fit_to_budget
from core.aci.sandbox import apply_approved_file_write, read_workspace_file
from core.inference.ollama_client import ModelError, OllamaClient
from fakes import FakeModel


@pytest.fixture
def folder():
    path = Path(tempfile.mkdtemp(prefix="agent_loop_test_")).resolve()
    (path / "math_utils.py").write_bytes(b"def add(a, b):\r\n    return a - b\r\n")
    (path / "notes.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def chat(folder, monkeypatch):
    """A chat bound to the folder. Call chat.model(...) to script the model."""
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"agent-{uuid.uuid4()}"}
    assert client.post("/api/session/workspace", headers=headers,
                       json={"path": str(folder)}).status_code == 200

    class Chat:
        def model(self, *script, **options):
            fake = FakeModel(*script, **options)
            monkeypatch.setattr(app_module, "model_client", fake)
            return fake

        def stream(self, **body):
            response = client.post("/api/chat/stream", headers=headers, json=body)
            assert response.status_code == 200, response.get_data(as_text=True)
            return [json.loads(line) for line in response.get_data(as_text=True).splitlines()]

        def history(self):
            return client.get("/history", headers=headers).get_json()["history"]

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

    return Chat()


def reasons(events):
    return [e["reason"] for e in events if e["type"] == "done"]


EDIT = [("edit_file", {"path": "math_utils.py", "old_text": "return a - b", "new_text": "return a + b"})]


# ---------------------------------------------------------------- loop and memory
def test_tool_results_go_back_to_the_model_with_native_messages(chat):
    model = chat.model([("read_file", {"path": "notes.txt"})], "It lists two letters.")
    events = chat.stream(prompt="what is in notes?")

    kinds = [e["type"] for e in events]
    assert kinds[:4] == ["user", "assistant", "tool_start", "tool"] and reasons(events) == ["complete"]
    assert "".join(e["text"] for e in events if e["type"] == "content") == "It lists two letters."

    messages, tools = model.calls[1]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert messages[3]["tool_name"] == "read_file" and "alpha" in messages[3]["content"]
    names = {t["function"]["name"] for t in tools}
    assert {"read_file", "edit_file", "write_file", "project__workspace_stats"} <= names
    assert "math_utils.py" in messages[0]["content"]  # project overview in the system prompt


def test_the_model_remembers_earlier_turns(chat):
    model = chat.model("Nice to meet you.", "You said your name is Sam.")
    chat.stream(prompt="My name is Sam.")
    chat.stream(prompt="What is my name?")
    contents = [m["content"] for m in model.calls[1][0]]
    assert "My name is Sam." in contents and "Nice to meet you." in contents


def test_project_instructions_are_included(chat, folder):
    (folder / "AGENTS.md").write_text("Always use tabs.", encoding="utf-8")
    model = chat.model("ok")
    chat.stream(prompt="hi")
    assert "Always use tabs." in model.calls[0][0][0]["content"]


def test_tool_errors_are_reported_to_the_model(chat):
    model = chat.model(
        [("read_file", {"path": "../outside.txt"}), ("read_file", {}), ("nope", {})], "Sorry.")
    chat.stream(prompt="go")
    results = [m["content"] for m in model.calls[1][0] if m["role"] == "tool"]
    assert "escapes workspace" in results[0]
    assert "Missing required argument" in results[1]
    assert "no tool named nope" in results[2]


def test_repeated_calls_and_step_limit_stop_the_loop(chat):
    same = [("list_files", {})]
    chat.model(same, same, same)
    assert reasons(chat.stream(prompt="loop")) == ["loop"]

    chat.model(*[[("search_code", {"query": f"q{i}"})] for i in range(MAX_STEPS)])
    assert reasons(chat.stream(prompt="forever")) == ["step_limit"]


def test_model_errors_are_not_saved_as_replies(chat):
    chat.model(ModelError("Cannot reach Ollama."))
    events = chat.stream(prompt="hi")
    assert {"type": "error", "message": "Cannot reach Ollama."} in events
    assert [m["role"] for m in chat.history()] == ["user"]

    chat.model(ModelError("Cannot reach Ollama."))
    assert chat.post("/chat", prompt="again").status_code == 502


def test_stopping_midway_leaves_a_consistent_conversation(chat, folder):
    model = chat.model([("read_file", {"path": "notes.txt"}), ("list_files", {})])
    agent = app_module.agent_core.Agent(model, app_module.mcp_manager, app_module.SessionLocal)
    sid = chat.post("/api/session/workspace", path=str(folder)).get_json()["session_id"]
    events = agent.run(sid, folder, "go")
    while next(events)["type"] != "tool_start":
        pass
    events.close()  # what the Stop button does
    history = chat.history()
    assert [m["role"] for m in history] == ["user", "assistant", "tool", "tool"]
    assert all("Stopped" in m["content"] for m in history[2:])


def test_bad_requests_get_400(chat):
    chat.model()
    assert chat.post("/api/chat/stream", prompt=5).status_code == 400
    assert chat.post("/api/chat/stream", prompt="   ").status_code == 400
    assert chat.post("/api/chat/stream", resume=True).status_code == 400
    assert chat.post("/api/proposals", path=5, new_content="x").status_code == 400
    assert chat.post("/api/search", query=5).status_code == 400
    client = app_module.app.test_client()
    assert client.post("/chat", json=[1]).status_code == 400


def test_one_run_per_chat_at_a_time(chat):
    chat.model("first", "second")
    chat.stream(prompt="a")
    chat.stream(prompt="b")  # the session was released after the first run


# ---------------------------------------------------------------- approvals
def test_edit_waits_for_approval_then_resumes(chat, folder):
    model = chat.model(EDIT, "Fixed.")
    events = chat.stream(prompt="fix add")
    assert reasons(events) == ["approval"]
    assert b"a - b" in (folder / "math_utils.py").read_bytes()  # nothing written yet
    [tool] = [e["message"] for e in events if e["type"] == "tool"]
    proposal = tool["metadata"]["proposal"]

    decided = chat.post(f"/api/proposals/{proposal['id']}/decision", decision="approve").get_json()
    assert decided["resume"] is True
    assert (folder / "math_utils.py").read_bytes() == b"def add(a, b):\r\n    return a + b\r\n"

    assert reasons(chat.stream(resume=True)) == ["complete"]
    assert "was updated" in model.calls[1][0][-1]["content"]
    assert chat.post("/api/chat/stream", resume=True).status_code == 400  # already answered
    stored = [m for m in chat.history() if m["role"] == "tool"][0]["metadata"]
    assert stored["proposal"]["status"] == "APPROVED"


def test_rejection_does_not_resume(chat, folder):
    chat.model(EDIT)
    events = chat.stream(prompt="fix add")
    proposal = [e for e in events if e["type"] == "tool"][0]["message"]["metadata"]["proposal"]
    decided = chat.post(f"/api/proposals/{proposal['id']}/decision", decision="reject").get_json()
    assert decided["resume"] is False
    assert b"a - b" in (folder / "math_utils.py").read_bytes()


def test_stale_proposal_is_not_applied(chat, folder):
    chat.model(EDIT)
    events = chat.stream(prompt="fix add")
    proposal = [e for e in events if e["type"] == "tool"][0]["message"]["metadata"]["proposal"]
    (folder / "math_utils.py").write_bytes(b"# my own newer work\r\n")

    response = chat.post(f"/api/proposals/{proposal['id']}/decision", decision="approve")
    assert response.status_code == 409 and response.get_json()["status"] == "STALE"
    assert (folder / "math_utils.py").read_bytes() == b"# my own newer work\r\n"
    assert "changed after this proposal" in chat.history()[-1]["content"]


def test_edits_to_one_file_in_one_reply_become_one_change(chat, folder):
    second = ("edit_file", {"path": "./math_utils.py", "old_text": "def add", "new_text": "def plus"})
    model = chat.model(EDIT + [second], "Done.")
    events = chat.stream(prompt="two changes")
    statuses = [e["message"]["metadata"]["status"] for e in events if e["type"] == "tool"]
    assert statuses == ["pending", "ok"] and reasons(events) == ["approval"] and len(model.calls) == 1

    [update] = [e["message"] for e in events if e["type"] == "tool_update"]
    proposal = update["metadata"]["proposal"]
    assert "+def plus" in proposal["diff"] and "+    return a + b" in proposal["diff"]
    [stored, _] = [m for m in chat.history() if m["role"] == "tool"]
    assert stored["metadata"]["proposal"] == proposal

    chat.post(f"/api/proposals/{proposal['id']}/decision", decision="approve", hash=proposal["hash"])
    assert (folder / "math_utils.py").read_bytes() == b"def plus(a, b):\r\n    return a + b\r\n"
    assert reasons(chat.stream(resume=True)) == ["complete"]
    # The model is told that both edits were applied, so it does not redo the second one.
    results = [m["content"] for m in model.calls[1][0] if m["role"] == "tool"]
    assert "was updated" in results[0] and "applied as part of the change" in results[1]


def test_the_non_streaming_reply_shows_the_latest_diff(chat):
    chat.model(EDIT + [("edit_file", {"path": "math_utils.py", "old_text": "add", "new_text": "plus"})])
    data = chat.post("/chat", prompt="two changes").get_json()
    assert "+def plus" in data["proposal"]["diff"]


def test_an_approval_of_an_outdated_diff_is_refused(chat, folder):
    chat.model(EDIT + [("edit_file", {"path": "math_utils.py", "old_text": "add", "new_text": "plus"})])
    events = chat.stream(prompt="two changes")
    first = [e for e in events if e["type"] == "tool"][0]["message"]["metadata"]["proposal"]
    response = chat.post(f"/api/proposals/{first['id']}/decision", decision="approve", hash=first["hash"])
    assert response.status_code == 409 and response.get_json()["status"] == "CHANGED"
    assert b"a - b" in (folder / "math_utils.py").read_bytes()
    assert chat.post(f"/api/proposals/{first['id']}/decision", decision="reject").status_code == 200


def test_a_later_message_cannot_add_to_a_waiting_change(chat):
    chat.model(EDIT)
    chat.stream(prompt="first change")
    model = chat.model([("write_file", {"path": "math_utils.py", "content": "x = 1\n"})], "ok")
    events = chat.stream(prompt="second change")
    assert [e["message"]["metadata"]["status"] for e in events if e["type"] == "tool"] == ["error"]
    assert "already waiting" in model.calls[1][0][-1]["content"]


def test_a_crashed_model_is_tried_once_more(chat):
    chat.model(ModelError("model runner has unexpectedly stopped", transient=True), "Recovered.")
    events = chat.stream(prompt="hi")
    assert [e["type"] for e in events].count("notice") == 1 and reasons(events) == ["complete"]
    assert chat.history()[-1]["content"] == "Recovered."

    crash = ModelError("still broken", transient=True)
    chat.model(crash, crash)
    assert reasons(chat.stream(prompt="again")) == ["error"]


@pytest.mark.parametrize("old_text, expected", [
    ("not there", "was not found"),
    ("a", "appears"),
])
def test_edit_requires_exactly_one_match(chat, old_text, expected):
    model = chat.model(
        [("edit_file", {"path": "math_utils.py", "old_text": old_text, "new_text": "z"})], "ok")
    chat.stream(prompt="edit")
    assert expected in model.calls[1][0][-1]["content"]


def test_read_file_returns_long_files_in_parts(chat, folder):
    (folder / "long.txt").write_text("".join(f"line {i}\n" for i in range(1, 601)), encoding="utf-8")
    model = chat.model([("read_file", {"path": "long.txt"})],
                       [("read_file", {"path": "long.txt", "start_line": 251, "line_count": 2})], "ok")
    chat.stream(prompt="read")
    first = model.calls[1][0][-1]["content"]
    assert first.startswith("[Lines 1-250 of 600") and "start_line=251" in first
    assert "line 251\nline 252\n" in model.calls[2][0][-1]["content"]


# ---------------------------------------------------------------- files
def test_writes_keep_line_endings_and_byte_order_mark(folder):
    (folder / "bom.txt").write_bytes(b"\xef\xbb\xbfone\r\ntwo\r\n")
    assert read_workspace_file(folder, "bom.txt") == "one\ntwo\n"
    apply_approved_file_write(folder, "bom.txt", "one\n2\n")
    assert (folder / "bom.txt").read_bytes() == b"\xef\xbb\xbfone\r\n2\r\n"
    apply_approved_file_write(folder, "notes.txt", "gamma\r\n")
    assert (folder / "notes.txt").read_bytes() in (b"gamma\n", b"gamma\r\n")
    apply_approved_file_write(folder, "new.txt", "a\nb\n")
    assert (folder / "new.txt").read_bytes() == b"a\nb\n"


def test_number_heavy_files_are_cut_by_tokens_and_say_so(chat, folder):
    table = "".join(f'    "item_{i}": {100000 + i},\n' for i in range(1, 700))
    (folder / "codes.py").write_text("CODES = {\n" + table + "}\n", encoding="utf-8")
    model = chat.model([("read_file", {"path": "codes.py"})], "ok")
    chat.stream(prompt="read the codes")
    result = model.calls[1][0][-1]["content"]
    assert count_tokens(result) <= int(8192 * 0.3) + 100
    assert result.rstrip().endswith("Do not guess.]") and "search_code" in result
    assert "item_600" not in result


def test_a_partial_read_points_to_names_the_user_asked_about(chat, folder):
    text = "".join(f"def handler_{i}(value):\n    return value + {i}\n" for i in range(1, 400))
    (folder / "handlers.py").write_text(text, encoding="utf-8")
    read = ("read_file", {"path": "handlers.py"})
    model = chat.model([read], [("read_file", {"path": "handlers.py", "start_line": 601})], "ok")
    chat.stream(prompt="What does handler_350 return? Compare it with handler_2.")
    first, second = model.calls[1][0][-1]["content"], model.calls[2][0][-1]["content"]
    assert "handler_350 is at line 699" in first and "handler_2 is at" not in first
    assert "handler_350 is at" not in second and "handler_2 is at line 3" in second


def test_names_are_picked_out_of_a_message():
    message = "In shop/codes.py what is item_640, parseHeader and sha256 for the Cart?"
    assert names_in_message(message) == ["item_640", "parseHeader", "sha256"]


# ---------------------------------------------------------------- token estimates
def test_token_estimate_counts_digits_one_by_one():
    assert count_tokens("1234567890") == 10
    assert count_tokens("a" * 36) == 10


def test_correction_only_ever_tightens_the_budget():
    assert estimate_correction(1500, 1000) == 1.5
    assert estimate_correction(500, 1000) == 1.0
    assert estimate_correction(90_000, 1000) == 3.0
    assert estimate_correction(None, 1000) == 1.0


def test_an_underestimate_shrinks_the_next_step(chat, folder):
    (folder / "big.txt").write_text("word " * 1500, encoding="utf-8")
    read = ("read_file", {"path": "big.txt"})
    plain = chat.model([read], "ok")
    chat.stream(prompt="first")
    plain_size = len(json.dumps(plain.calls[1][0]))

    chat.post("/clear")
    heavy = {"tool_calls": [{"name": read[0], "arguments": read[1]}],
             "stats": {"prompt_tokens": 100_000}}
    corrected = chat.model(heavy, "ok")
    chat.stream(prompt="first")
    assert len(json.dumps(corrected.calls[1][0])) < plain_size


def test_the_correction_carries_over_to_the_next_message(chat):
    chat.model({"content": "noted", "stats": {"prompt_tokens": 100_000}})
    chat.stream(prompt="hello")
    long_prompt = "word " * 1500
    model = chat.model("ok")
    chat.stream(prompt=long_prompt)
    assert len(model.calls[0][0][-1]["content"]) < len(long_prompt.strip())


def test_temperature_setting(monkeypatch):
    monkeypatch.setenv("LATCH_TEMPERATURE", "0.7")
    assert OllamaClient.from_env().temperature == 0.7
    monkeypatch.setenv("LATCH_TEMPERATURE", "warm")
    assert OllamaClient.from_env().temperature == 0.3


# ---------------------------------------------------------------- context budget
def conversation(turns, size):
    messages = []
    for i in range(turns):
        messages += [
            {"role": "user", "content": f"question {i}"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a"}}}]},
            {"role": "tool", "tool_name": "read_file", "content": "x" * size},
            {"role": "assistant", "content": f"answer {i}"},
        ]
    return messages


def test_budget_shortens_old_results_before_dropping_turns():
    messages = conversation(6, 3000)
    fitted, info = fit_to_budget(messages, 3500)
    assert info["shortened_results"] >= 3 and info["dropped_turns"] == 0
    assert fitted[-2]["content"] == "x" * 3000  # recent results stay whole
    assert sum(estimate_tokens(m) for m in fitted) <= 3500


def test_budget_drops_whole_turns_and_shortens_as_last_resort():
    fitted, info = fit_to_budget(conversation(40, 3000), 1500)
    assert info["dropped_turns"] > 0 and fitted[0]["role"] == "user"
    assert fitted[-1]["content"] == "answer 39"
    huge, _ = fit_to_budget(conversation(1, 100_000), 2000)
    assert sum(estimate_tokens(m) for m in huge) <= 2000


# ---------------------------------------------------------------- text fallback
def test_text_tool_calls_must_be_the_whole_reply():
    known = {"list_files"}
    call = '{"tool": "list_files", "args": {}}'
    expected = {"name": "list_files", "arguments": {}}
    assert parse_text_tool_call(call, known) == expected
    assert parse_text_tool_call(f"<tool_call>{call}</tool_call>", known) == expected
    assert parse_text_tool_call(f"```json\n{call}\n```", known) == expected
    for text in (f"Do not run {call} yet.", "Do NOT call list_files() yet.",
                 f"Here is an example:\n```json\n{call}\n```",
                 '{"tool": "unknown", "args": {}}', "[1]", "{broken"):
        assert parse_text_tool_call(text, known) is None


# ---------------------------------------------------------------- Ollama client
def serve(lines, status=200):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            received.append(json.loads(self.rfile.read(length)))
            self.send_response(status)
            self.end_headers()
            for line in lines:
                self.wfile.write((json.dumps(line) + "\n").encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    client = OllamaClient(api_url=f"http://127.0.0.1:{server.server_port}/api/chat", num_ctx=4096)
    return client, received, server


def test_client_streams_and_collects_tool_calls():
    client, received, server = serve([
        {"message": {"thinking": "hm"}, "done": False},
        {"message": {"content": "Hel"}, "done": False},
        {"message": {"content": "lo", "tool_calls": [
            {"function": {"name": "read_file", "arguments": {"path": "a"}}}]}, "done": False},
        {"message": {}, "done": True, "prompt_eval_count": 12, "eval_count": 3, "done_reason": "stop"},
    ])
    try:
        events = list(client.stream_chat([{"role": "user", "content": "x"}], [{"type": "function"}]))
    finally:
        server.shutdown()
    assert [e["type"] for e in events] == ["thinking", "content", "content", "done"]
    done = events[-1]
    assert done["content"] == "Hello" and done["stats"]["prompt_tokens"] == 12
    assert done["tool_calls"] == [{"name": "read_file", "arguments": {"path": "a"}}]
    assert received[0]["options"] == {"num_ctx": 4096, "temperature": 0.3, "presence_penalty": 0}
    assert received[0]["stream"] is True and received[0]["think"] is False and received[0]["tools"]


@pytest.mark.parametrize("lines, status, message", [
    ([{"error": "model not found"}], 404, "404: model not found"),
    ([{"message": {"content": "a"}}, {"error": "out of memory"}], 200, "out of memory"),
    ([{"message": {"content": "a"}}], 200, "before finishing"),
])
def test_client_reports_errors(lines, status, message):
    client, _, server = serve(lines, status)
    try:
        with pytest.raises(ModelError, match=message) as error:
            list(client.stream_chat([{"role": "user", "content": "x"}]))
    finally:
        server.shutdown()
    assert error.value.transient is (status != 404)  # a missing model is not worth retrying


def test_client_reports_unreachable_server():
    client = OllamaClient(api_url="http://127.0.0.1:1/api/chat")
    with pytest.raises(ModelError, match="Cannot reach Ollama"):
        list(client.stream_chat([]))
    assert client.installed_models(timeout=1) is None
