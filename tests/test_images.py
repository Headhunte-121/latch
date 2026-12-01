"""
Images attached to messages: what may be uploaded, how they reach each kind of model,
and what happens when a model cannot see them.
"""
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import app as app_module
from core.agent import images as images_module
from core.agent.history import IMAGE_TOKENS, fit_to_budget, message_tokens, to_messages
from core.inference.anthropic_client import AnthropicClient
from core.inference.base import ModelError, ToolNames
from core.inference.ollama_client import OllamaClient, _for_ollama
from core.inference.openai_client import OpenAICompatibleClient
from core.storage.db import SessionLocal
from core.storage.models import ImageAttachment
from test_permissions import Chat, done, edit, folder  # noqa: F401  (folder is a fixture)

PNG = b"\x89PNG\r\n\x1a\n" + b"picture"
OTHERS = [b"\xff\xd8\xff" + b"jpeg", b"GIF89a....", b"RIFF1234WEBPdata"]


def encoded(data=PNG):
    return base64.b64encode(data).decode("ascii")


@pytest.fixture
def chat(folder, monkeypatch):
    yield Chat(monkeypatch, folder)
    app_module.mcp_manager.close_all()


def add(chat, data=PNG, name="shot.png"):
    response = chat.post("/api/images", name=name, data=encoded(data))
    assert response.status_code == 200, response.get_json()
    return response.get_json()["image"]["id"]


def stored(chat):
    db = SessionLocal()
    try:
        return db.query(ImageAttachment).filter(ImageAttachment.session_id == chat.id).count()
    finally:
        db.close()


def user_messages(chat):
    return [m for m in chat.get("/history").get_json()["history"] if m["role"] == "user"]


def sent(model, call=0):
    return [m for m in model.calls[call][0] if m["role"] == "user"]


# ---------------------------------------------------------------- uploading
@pytest.mark.parametrize("data, kind", list(zip(
    [PNG, *OTHERS], ["image/png", "image/jpeg", "image/gif", "image/webp"])))
def test_images_are_kept_with_their_real_type(chat, data, kind):
    reply = chat.post("/api/images", name="a.txt", data=encoded(data)).get_json()["image"]
    assert reply == {"id": reply["id"], "name": "a.txt", "media_type": kind}
    shown = chat.get(f"/api/images/{reply['id']}")
    assert shown.data == data and shown.mimetype == kind
    assert shown.headers["X-Content-Type-Options"] == "nosniff"
    assert shown.headers["Content-Security-Policy"] == "default-src 'none'"


@pytest.mark.parametrize("body, message", [
    ({"data": encoded(b"<svg onload=alert(1)>")}, "Only PNG, JPEG"),
    ({"data": "not base64 !!"}, "could not be read"),
    ({"data": ""}, "Only PNG, JPEG"),
    ({"data": 7}, "must be text"),
    ({"data": "A" * 7_000_000}, "too large"),
])
def test_what_is_not_an_image_is_refused(chat, body, message):
    response = chat.post("/api/images", name="x", **body)
    assert response.status_code == 400 and message in response.get_json()["error"]
    assert stored(chat) == 0


def test_limits_on_size_and_number(chat, monkeypatch):
    monkeypatch.setattr(images_module, "MAX_IMAGE_BYTES", 10)
    assert chat.post("/api/images", name="x", data=encoded()).status_code == 400
    monkeypatch.undo()
    monkeypatch.setattr(images_module, "MAX_PER_CHAT", 1)
    add(chat)
    assert "too many" in chat.post("/api/images", data=encoded()).get_json()["error"]


def test_a_very_large_request_is_refused_as_json(chat):
    response = chat.post("/api/images", data="A" * (13 * 1024 * 1024))
    assert response.status_code == 413 and response.get_json()["error"]


def test_images_belong_to_one_chat(chat, folder, monkeypatch):
    image = add(chat)
    other = Chat(monkeypatch, folder)
    assert other.get(f"/api/images/{image}").status_code == 404
    assert other.delete(f"/api/images/{image}").status_code == 404
    refused = other.post("/api/chat/stream", prompt="look", images=[image])
    assert refused.status_code == 400 and "not found" in refused.get_json()["error"]
    assert chat.delete(f"/api/images/{image}").status_code == 200 and stored(chat) == 0


@pytest.mark.parametrize("wanted", ["1", [True], ["1"], [1, 2, 3, 4, 5], [999999], {"id": 1}])
def test_a_message_takes_only_real_images(chat, wanted):
    assert chat.post("/api/chat/stream", prompt="look", images=wanted).status_code == 400
    assert chat.post("/api/chat/queue", prompt="look", images=wanted).status_code == 400
    chat.model("ok")
    assert done(chat.stream(prompt="still free")) == ["complete"]


# ---------------------------------------------------------------- sending
def test_the_model_receives_the_image_and_history_keeps_it(chat):
    image = add(chat)
    model = chat.model("A picture.")
    assert done(chat.stream(prompt="what is this?", images=[image])) == ["complete"]
    [message] = sent(model)
    assert message["images"] == [
        {"id": image, "name": "shot.png", "media_type": "image/png", "data": encoded()}]
    [saved] = user_messages(chat)
    assert saved["metadata"]["images"] == [
        {"id": image, "name": "shot.png", "media_type": "image/png"}]
    assert encoded() not in json.dumps(saved)

    model = chat.model("Still the same.")
    chat.stream(prompt="look again")
    assert sent(model)[0]["images"][0]["data"] == encoded()
    assert chat.delete(f"/api/images/{image}").status_code == 404  # in use


def test_an_image_alone_is_a_message(chat):
    model = chat.model("Seen.")
    chat.stream(prompt="", images=[add(chat)])
    assert sent(model)[0]["content"] == "" and sent(model)[0]["images"]
    names = {s["session_id"]: s["name"] for s in
             chat.get("/api/sessions").get_json()["sessions"]}
    assert chat.id in names


def test_a_queued_message_carries_its_images(chat, folder):
    image = add(chat)
    model = chat.model(edit("alpha", "beta"), "Done.")
    events = chat.agent(model).run(chat.id, folder, "change it")
    for event in events:
        if event["type"] == "tool_start":
            state = chat.post("/api/chat/queue", prompt="", images=[image]).get_json()
            assert [i["id"] for i in state["messages"][0]["images"]] == [image]
            assert chat.delete(f"/api/images/{image}").status_code == 404
            break
    list(events)
    assert user_messages(chat)[0]["metadata"] is None
    chat.client.post(f"/api/proposals/{chat.get('/api/proposals').get_json()['proposals'][0]['id']}"
                     "/decision", headers=chat.headers, json={"decision": "approve"})
    list(chat.agent(model).run(chat.id, folder))
    assert user_messages(chat)[-1]["metadata"]["images"][0]["id"] == image
    assert sent(model, -1)[-1]["images"][0]["data"] == encoded()


@pytest.mark.parametrize("how", ["clear", "delete"])
def test_images_go_with_their_chat(chat, how):
    add(chat)
    if how == "clear":
        assert chat.post("/clear").status_code == 200
    else:
        assert chat.delete(f"/api/sessions/{chat.id}").status_code == 200
    assert stored(chat) == 0


# ---------------------------------------------------------------- models that cannot see
@pytest.mark.parametrize("refusal", [
    "Ollama error 500: this model is missing data required for image input",
    "DeepSeek error 400: unknown variant `image_url`, expected `text`",
    "Groq error 400: messages[1].content must be a string",
])
def test_a_refused_image_is_left_out_and_the_chat_goes_on(chat, refusal):
    image = add(chat)
    model = chat.model(ModelError(refusal, status=400, transient="500" in refusal), "No picture.")
    events = chat.stream(prompt="look", images=[image])
    assert done(events) == ["complete"]
    assert any("without the images" in e.get("message", "")
               for e in events if e["type"] == "notice")
    [again] = sent(model, 1)
    assert "images" not in again and "cannot see images" in again["content"]


def test_other_errors_are_not_blamed_on_images(chat):
    chat.model(ModelError("OpenAI error 400: context too long", status=400))
    events = chat.stream(prompt="look", images=[add(chat)])
    assert done(events) == ["error"]


@pytest.mark.parametrize("can_see, expected", [(False, False), (True, True), (None, True)])
def test_a_model_that_says_it_cannot_see_gets_no_images(chat, can_see, expected):
    model = chat.model("ok")
    model.can_see = lambda: can_see
    events = chat.stream(prompt="look", images=[add(chat)])
    assert ("images" in sent(model)[0]) is expected
    assert any("cannot see images" in e.get("message", "") for e in events) is not expected


def test_the_fallback_model_gets_the_images_again(chat, folder):
    image = add(chat)
    blind = chat.model("unused")
    blind.can_see = lambda: False
    blind.script = [ModelError("busy", unavailable=True)]
    spare = type(blind)("Seen.")
    spare.model = "spare-model"
    agent = app_module.agent_core.Agent(blind, app_module.mcp_manager, SessionLocal,
                                        fallback=spare)
    references = [{"id": image, "name": "shot.png", "media_type": "image/png"}]
    list(agent.run(chat.id, folder, "look", images=references))
    assert "images" not in sent(blind)[0] and sent(spare)[0]["images"]


# ---------------------------------------------------------------- each kind of model
MESSAGE = {"role": "user", "content": "look",
           "images": [{"id": 1, "media_type": "image/png", "data": "QUJD"}]}


def test_ollama_takes_the_data_beside_the_text():
    assert _for_ollama(MESSAGE) == {"role": "user", "content": "look", "images": ["QUJD"]}
    assert "images" not in _for_ollama({"role": "user", "content": "x"})


def test_openai_style_services_take_parts():
    client = OpenAICompatibleClient("openai", "http://localhost:1", "m")
    [wire] = client._messages([MESSAGE], ToolNames(None))
    assert wire["content"] == [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]
    [empty] = client._messages([{**MESSAGE, "content": ""}], ToolNames(None))
    assert empty["content"][0]["text"] == "See the attached image."
    [plain] = client._messages([{"role": "user", "content": "x"}], ToolNames(None))
    assert plain == {"role": "user", "content": "x"}


def test_claude_takes_image_blocks_before_the_text():
    [turn] = AnthropicClient("m")._messages([MESSAGE], ToolNames(None))
    assert turn["content"] == [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
        {"type": "text", "text": "look"}]


@pytest.mark.parametrize("reply, expected", [
    ({"capabilities": ["completion", "vision"]}, True),
    ({"capabilities": ["completion", "tools"]}, False),
    ({}, None),
])
def test_ollama_says_whether_a_model_can_see(reply, expected):
    class Show(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps(reply if self.path == "/api/show" and asked == {"model": "m"}
                              else {"error": "?"}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Show)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = OllamaClient(f"http://127.0.0.1:{server.server_address[1]}/api/chat", "m")
        assert client.can_see() is expected
    finally:
        server.shutdown()
    assert OllamaClient("http://127.0.0.1:9/api/chat", "m").can_see(timeout=0.2) is None


# ---------------------------------------------------------------- fitting the window
def row(role, content, **meta):
    return SimpleNamespace(id=1, role=role, content=content, metadata_json=meta or None)


def test_images_count_and_older_ones_go_first():
    reference = {"id": 1, "name": "a", "media_type": "image/png"}
    messages = to_messages([row("user", "first", images=[reference]), row("assistant", "seen"),
                            row("user", "second", images=[reference])])
    assert message_tokens(messages[0]) > IMAGE_TOKENS
    fitted, info = fit_to_budget(messages, 2 * IMAGE_TOKENS)
    assert "images" not in fitted[0] and "left out" in fitted[0]["content"]
    assert fitted[-1]["images"] and info["dropped_turns"] == 0
    assert fit_to_budget(messages, 10 * IMAGE_TOKENS)[0] == messages


def test_an_old_database_gains_the_image_column(tmp_path):
    from sqlalchemy import create_engine

    from core.storage.models import init_db

    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with engine.connect() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE queued_messages (id INTEGER PRIMARY KEY, session_id VARCHAR(64) "
            "NOT NULL, content TEXT NOT NULL, created_at DATETIME)")
        conn.exec_driver_sql(
            "INSERT INTO queued_messages (session_id, content) VALUES ('old', 'waiting')")
        conn.commit()
    init_db(engine)
    init_db(engine)
    with engine.connect() as conn:
        found = conn.exec_driver_sql("SELECT content, images FROM queued_messages").fetchone()
        tables = {r[0] for r in conn.exec_driver_sql("SELECT name FROM sqlite_master")}
    engine.dispose()
    assert tuple(found) == ("waiting", None) and "image_attachments" in tables
