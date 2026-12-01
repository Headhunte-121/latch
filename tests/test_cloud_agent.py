"""The agent with cloud models: whole turns, fallback, waiting, summaries and reviews."""
import dataclasses
import json
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest

import app as app_module
from core.agent import Agent, session_rows
from core.inference import providers
from core.inference.base import ModelError
from fake_provider import FakeProvider, failure, reply, sse, text_reply, tool_reply
from fakes import FakeModel

SIGNATURE = {"google": {"thought_signature": "SIG=="}}


@pytest.fixture
def folder():
    path = Path(tempfile.mkdtemp(prefix="agent_cloud_test_")).resolve()
    (path / "notes.txt").write_text("the secret word is plum\n", encoding="utf-8")
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def chat(folder, monkeypatch, tmp_path):
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"cloud-{uuid.uuid4()}"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(folder)})
    monkeypatch.setattr(app_module, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(app_module, "KEYS_PATH", tmp_path / ".env")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=g\nOPENROUTER_API_KEY=o\n")
    servers = []

    class Chat:
        session_id = headers["X-Session-ID"]

        def local(self, *script, **kwargs):
            model = FakeModel(*script, **kwargs)
            monkeypatch.setattr(app_module, "model_client", model)
            return model

        def cloud(self, provider, role, *script):
            server = FakeProvider(*script)
            servers.append(server)
            monkeypatch.setitem(providers.PROVIDERS, provider, dataclasses.replace(
                providers.PROVIDERS[provider], base_url=server.url))
            response = client.post("/api/settings", json={
                "consent": provider, "roles": {role: {"provider": provider, "model": f"{provider}-m"}}})
            assert response.status_code == 200, response.get_json()
            return server

        def send(self, prompt="go", **body):
            response = client.post("/api/chat/stream", headers=headers,
                                   json={"prompt": prompt, **body})
            return [json.loads(line) for line in response.get_data(as_text=True).splitlines()]

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

        def history(self):
            return client.get("/history", headers=headers).get_json()["history"]

    chat = Chat()
    chat.local()
    yield chat
    for server in servers:
        server.close()


def kinds(events, kind):
    return [e for e in events if e["type"] == kind]


def test_a_gemini_turn_uses_a_tool_and_returns_its_signature(chat):
    server = chat.cloud("gemini", "main",
                        tool_reply("read_file", {"path": "notes.txt"}, extra_content=SIGNATURE),
                        text_reply("It is plum."))
    events = chat.send("What is the secret word?")
    assert events[-1] == {"type": "done", "reason": "complete"}, events
    assert kinds(events, "assistant")[-1]["message"]["content"] == "It is plum."

    second = server.requests[1]["json"]["messages"]
    [call] = second[2]["tool_calls"]
    assert call["extra_content"] == SIGNATURE and call["id"] == "abc"
    assert second[3]["tool_call_id"] == "abc" and "plum" in second[3]["content"]

    first = kinds(events, "assistant")[0]["message"]["metadata"]
    assert (first["provider"], first["model"]) == ("gemini", "gemini-m")
    assert "provider_data" not in json.dumps(events) and "SIG==" not in json.dumps(chat.history())


def test_the_fallback_takes_over_from_a_limited_model(chat):
    main = chat.cloud("gemini", "main", failure(429, {"error": {"message": "daily quota"}}))
    spare = chat.cloud("openrouter", "fallback",
                       tool_reply("read_file", {"path": "notes.txt"}, "z"), text_reply("plum"))
    events = chat.send()
    assert events[-1]["reason"] == "complete", events
    assert "Switching to openrouter-m" in kinds(events, "notice")[0]["message"]
    assert len(main.requests) == 1 and len(spare.requests) == 2  # stays switched for this reply
    assert kinds(events, "assistant")[-1]["message"]["metadata"]["model"] == "openrouter-m"


def test_a_local_model_can_back_up_a_cloud_one(chat):
    local = chat.local("from this computer")
    chat.cloud("gemini", "main", failure(503, {"error": {"message": "down"}}),
               failure(503, {"error": {"message": "down"}}))
    assert chat.post("/api/settings", roles={
        "fallback": {"provider": "ollama", "model": "fake-model"}}).status_code == 200
    events = chat.send()
    assert kinds(events, "assistant")[-1]["message"]["content"] == "from this computer"
    assert len(local.calls) == 1 and len(kinds(events, "notice")) == 2  # one retry, then switch


def agent_events(model, folder, **kwargs):
    session = f"agent-{uuid.uuid4()}"
    agent = Agent(model, app_module.mcp_manager, app_module.SessionLocal, **kwargs)
    return list(agent.run(session, folder, "go"))


def test_a_short_rate_limit_is_waited_out(folder):
    waits = []
    model = FakeModel(ModelError("slow down", rate_limited=True, retry_after=2.4), "done")
    spare = FakeModel()
    events = agent_events(model, folder, fallback=spare, sleep=waits.append)
    assert events[-1]["reason"] == "complete" and spare.calls == []
    assert waits == [1, 1, 1]
    assert [e["seconds"] for e in kinds(events, "waiting")] == [3, 2, 1]


def test_it_waits_only_once(folder):
    limit = ModelError("slow down", rate_limited=True, retry_after=1)
    events = agent_events(FakeModel(limit, limit), folder, sleep=lambda _: None)
    assert events[-1]["reason"] == "error" and len(kinds(events, "error")) == 1


@pytest.mark.parametrize("error", [
    ModelError("long limit", rate_limited=True, retry_after=3600),
    ModelError("offline", unavailable=True),
])
def test_what_cannot_be_waited_out_goes_to_the_fallback(folder, error):
    spare = FakeModel("saved")
    spare.model = "spare"
    events = agent_events(FakeModel(error), folder, fallback=spare, sleep=pytest.fail)
    assert events[-1]["reason"] == "complete"
    assert kinds(events, "assistant")[0]["message"]["content"] == "saved"


@pytest.mark.parametrize("error", [ModelError("bad key", status=401), ModelError("bad request")])
def test_a_mistake_is_not_hidden_by_the_fallback(folder, error):
    spare = FakeModel("should not run")
    spare.model = "spare"
    events = agent_events(FakeModel(error), folder, fallback=spare)
    assert events[-1]["reason"] == "error" and spare.calls == []


def test_the_same_model_is_no_fallback(folder):
    spare = FakeModel("should not run")
    events = agent_events(FakeModel(ModelError("offline", unavailable=True)), folder, fallback=spare)
    assert events[-1]["reason"] == "error" and spare.calls == []


def test_a_failing_fallback_ends_with_its_error(folder):
    spare = FakeModel(ModelError("also offline", unavailable=True))
    spare.model = "spare"
    events = agent_events(FakeModel(ModelError("offline", unavailable=True)), folder, fallback=spare)
    assert kinds(events, "error")[0]["message"] == "also offline"


def long_chat(turns=6):
    """A session whose early turns cannot fit in a small window."""
    session = f"long-{uuid.uuid4()}"
    db = app_module.SessionLocal()
    try:
        for number in range(turns):
            Agent._save(db, session, "user", f"question {number} " + "word " * 700)
            Agent._save(db, session, "assistant", f"answer {number}")
    finally:
        db.close()
    return session


def ask(model, session, helper, prompt="and now?"):
    agent = Agent(model, app_module.mcp_manager, app_module.SessionLocal, helper=helper,
                  commands=False)
    return list(agent.run(session, None, prompt))


def test_a_helper_summarizes_what_no_longer_fits(folder):
    session = long_chat()
    model = FakeModel("first", "second", num_ctx=4096)
    helper = FakeModel("User asked six questions.", "User asked seven questions.", num_ctx=4096)
    events = ask(model, session, helper)
    assert events[-1]["reason"] == "complete"
    sent = model.calls[0][0]
    assert sent[1]["role"] == "user" and "User asked six questions." in sent[1]["content"]
    assert "question 0" in helper.calls[0][0][1]["content"] and helper.calls[0][1] is None
    assert any("Summarizing" in e["message"] for e in kinds(events, "notice"))
    assert kinds(events, "assistant")[0]["message"]["metadata"]["stats"]["summarized"] is True

    db = app_module.SessionLocal()
    try:  # the stored conversation is not rewritten
        assert all("six questions" not in row.content for row in session_rows(db, session))
    finally:
        db.close()

    ask(model, session, helper, "more " + "word " * 700)
    update = helper.calls[1][0][1]["content"]
    assert update.startswith("Notes so far:\nUser asked six questions.")
    assert "question 0" not in update  # only what is newly left out


def test_without_working_help_the_turns_are_just_left_out(folder):
    model = FakeModel("answer", num_ctx=4096)
    events = ask(model, long_chat(), FakeModel(ModelError("helper offline"), num_ctx=4096))
    assert events[-1]["reason"] == "complete"
    assert any("helper offline" in e["message"] for e in kinds(events, "notice"))
    assert "[Notes on earlier turns" not in model.calls[0][0][1]["content"]


def test_a_second_opinion_on_a_change(chat, folder):
    chat.local([("write_file", {"path": "new.txt", "content": "hello\n"})], "Applied.")
    proposal = chat.send("make a greeting file")
    [card] = [e["message"] for e in kinds(proposal, "tool")]
    item = card["metadata"]["proposal"]
    url = f"/api/proposals/{item['id']}/review"

    response = chat.post(url)
    assert response.status_code == 400 and "reviewer" in response.get_json()["error"]

    server = chat.cloud("gemini", "reviewer", text_reply("Verdict: looks correct"),
                        failure(500, {"error": {"message": "broken"}}))
    review = chat.post(url).get_json()["review"]
    assert review == {"text": "Verdict: looks correct", "model": "gemini-m",
                      "provider": "gemini", "hash": item["hash"]}
    request = server.requests[0]["json"]
    assert "tools" not in request
    assert "make a greeting file" in request["messages"][1]["content"]
    assert "+hello" in request["messages"][1]["content"]
    assert not (folder / "new.txt").exists()  # a review applies nothing

    assert chat.post(url).status_code == 502
    stranger = app_module.app.test_client().post(url, headers={"X-Session-ID": "someone-else"})
    assert stranger.status_code == 404

    chat.post(f"/api/proposals/{item['id']}/decision", decision="approve")
    [result] = [m for m in chat.history() if m["role"] == "tool"]
    assert result["metadata"]["review"]["text"] == "Verdict: looks correct"
    assert chat.post(url).status_code == 400  # already decided
