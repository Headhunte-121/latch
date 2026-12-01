"""The client for OpenAI-compatible providers, against a fake server."""
import json
import re

import pytest

from core.inference.base import ModelError
from core.inference.openai_client import SKIP_SIGNATURE, OpenAICompatibleClient
from fake_provider import KEY, FakeProvider, failure, reply, sse, text_reply

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"], "additionalProperties": False}}}]
ASK = [{"role": "system", "content": "rules"}, {"role": "user", "content": "hi"}]


@pytest.fixture
def serve():
    servers = []

    def start(*script):
        servers.append(FakeProvider(*script))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def client(server, provider="openai", **kwargs):
    return OpenAICompatibleClient(provider, server.url, kwargs.pop("model", "m1"),
                                  kwargs.pop("api_key", KEY), "TEST_API_KEY", "Test", **kwargs)


def run(model, messages=ASK, tools=TOOLS):
    return list(model.stream_chat(messages, tools))


def history(**assistant):
    """A conversation in which the assistant used two tools."""
    return [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "function": {"name": "read_file", "arguments": {"path": "x"}}},
            {"id": "b", "function": {"name": "read_file", "arguments": {"path": "y"}}}],
         **assistant},
        {"role": "tool", "tool_name": "read_file", "tool_call_id": "a", "content": "one"},
        {"role": "tool", "tool_name": "read_file", "tool_call_id": "b", "content": "two"},
    ]


def test_a_reply_is_streamed_and_totalled(serve):
    server = serve(sse(
        ": keep-alive",
        reply({"reasoning_content": "let me see"}),
        reply({"content": "Hel"}),
        reply({"content": "lo"}, "stop"),
        {"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 3}},
    ))
    events = run(client(server))
    assert [e["type"] for e in events] == ["thinking", "content", "content", "done"]
    done = events[-1]
    assert (done["content"], done["thinking"], done["tool_calls"]) == ("Hello", "let me see", [])
    assert done["stats"]["prompt_tokens"] == 42 and done["stats"]["reply_tokens"] == 3

    request = server.requests[0]
    assert request["path"] == "/chat/completions"
    assert request["headers"]["authorization"] == f"Bearer {KEY}"
    assert request["json"]["model"] == "m1" and request["json"]["stream"] is True
    assert request["json"]["messages"] == ASK
    assert request["json"]["tools"] == TOOLS
    assert "temperature" not in request["json"]


def test_tool_calls_arriving_in_pieces_are_joined(serve):
    def piece(index, arguments, **first):
        return reply({"tool_calls": [{"index": index, "function": {"arguments": arguments, **first.pop("function", {})},
                                      **first}]})

    server = serve(sse(
        piece(0, '{"pa', id="one", function={"name": "read_file"}),
        piece(0, 'th": "a.py"}'),
        piece(1, '{"path": "b.py"}', id="two", function={"name": "read_file"}),
        reply({}, "tool_calls"),
    ))
    calls = run(client(server))[-1]["tool_calls"]
    assert calls == [
        {"id": "one", "name": "read_file", "arguments": {"path": "a.py"}},
        {"id": "two", "name": "read_file", "arguments": {"path": "b.py"}},
    ]


def test_calls_without_positions_and_bad_json_survive(serve):
    server = serve(sse(
        reply({"tool_calls": [{"function": {"name": "read_file", "arguments": '{"path": "a"}'}}]}),
        reply({"tool_calls": [{"function": {"name": "read_file", "arguments": "{broken"}}]}),
        reply({}, "tool_calls"),
    ))
    calls = run(client(server, "gemini"))[-1]["tool_calls"]
    assert [c["arguments"] for c in calls] == [{"path": "a"}, "{broken"]


def test_the_history_keeps_calls_and_results_paired(serve):
    server = serve(text_reply("ok"))
    run(client(server), history()[:3])  # the second result is missing
    sent = server.requests[0]["json"]["messages"]
    assert [c["id"] for c in sent[1]["tool_calls"]] == ["a", "b"]
    assert json.loads(sent[1]["tool_calls"][0]["function"]["arguments"]) == {"path": "x"}
    assert sent[2] == {"role": "tool", "tool_call_id": "a", "content": "one"}
    assert sent[3]["tool_call_id"] == "b" and "No result" in sent[3]["content"]
    assert "provider" not in sent[1] and "tool_name" not in sent[2]


@pytest.mark.parametrize("provider, pattern", [
    ("mistral", r"[A-Za-z0-9]{9}"), ("openai", r".{1,40}"), ("gemini", r"long.{60}"),
])
def test_call_ids_fit_what_each_provider_accepts(serve, provider, pattern):
    server = serve(text_reply("ok"))
    long_id = "long" + "x" * 60
    messages = history()
    messages[1]["tool_calls"][0]["id"] = messages[2]["tool_call_id"] = long_id
    messages[1]["tool_calls"] = messages[1]["tool_calls"][:1]
    run(client(server, provider), messages[:3])
    sent = server.requests[0]["json"]["messages"]
    call_id = sent[1]["tool_calls"][0]["id"]
    assert re.fullmatch(pattern, call_id)
    assert sent[2] == {"role": "tool", "tool_call_id": call_id, "content": "one"}


def test_tool_names_providers_refuse_are_translated_both_ways(serve):
    long_name = "server.with.dots__" + "x" * 70
    tools = [{"type": "function", "function": {"name": long_name, "parameters": {"type": "object"}}}]
    first = serve(text_reply("ok"))
    run(client(first), tools=tools)
    wire = first.requests[0]["json"]["tools"][0]["function"]["name"]
    assert len(wire) <= 64 and "." not in wire

    second = serve(sse(reply({"tool_calls": [
        {"index": 0, "id": "1", "function": {"name": wire, "arguments": "{}"}}]}), reply({}, "stop")))
    assert run(client(second), tools=tools)[-1]["tool_calls"][0]["name"] == long_name


def test_gemini_thought_signatures_go_back_unchanged(serve):
    signature = {"google": {"thought_signature": "SIG=="}}
    server = serve(sse(
        reply({"tool_calls": [{"id": "a", "function": {"name": "read_file", "arguments": "{}"},
                               "extra_content": signature}]}),
        reply({"tool_calls": [{"id": "b", "function": {"name": "read_file", "arguments": "{}"}}]}),
        reply({}, "tool_calls"),
    ), text_reply("ok"))
    model = client(server, "gemini", model="gemini-x")
    done = run(model)[-1]
    assert done["provider_data"] == {"calls": [signature, {}]}

    run(model, history(provider="gemini", model="gemini-x", provider_data=done["provider_data"]))
    calls = server.requests[1]["json"]["messages"][1]["tool_calls"]
    assert calls[0]["extra_content"] == signature
    assert "extra_content" not in calls[1]


@pytest.mark.parametrize("origin", [{}, {"provider": "gemini", "model": "another"},
                                    {"provider": "ollama", "model": "gemini-x"}])
def test_gemini_accepts_calls_another_model_made(serve, origin):
    server = serve(text_reply("ok"))
    stale = {**origin, "provider_data": {"calls": [{"google": {"thought_signature": "old"}}]}}
    run(client(server, "gemini", model="gemini-x"), history(**stale))
    calls = server.requests[0]["json"]["messages"][1]["tool_calls"]
    assert calls[0]["extra_content"]["google"]["thought_signature"] == SKIP_SIGNATURE
    assert "extra_content" not in calls[1]


def test_gemini_gets_schemas_without_unsupported_keywords(serve):
    server = serve(text_reply("ok"))
    run(client(server, "gemini"))
    parameters = server.requests[0]["json"]["tools"][0]["function"]["parameters"]
    assert "additionalProperties" not in parameters and parameters["required"] == ["path"]


def test_deepseek_reasoning_goes_back(serve):
    server = serve(sse(reply({"reasoning_content": "why"}), reply({"content": "x"}, "stop")),
                   text_reply("ok"), text_reply("ok"))
    model = client(server, "deepseek")
    done = run(model)[-1]
    run(model, history(provider="deepseek", model="m1", provider_data=done["provider_data"]))
    assert server.requests[1]["json"]["messages"][1]["reasoning_content"] == "why"
    run(model, history())  # written by someone else: an empty value is still required
    assert server.requests[2]["json"]["messages"][1]["reasoning_content"] == ""


def test_openrouter_reasoning_details_are_joined_and_returned(serve):
    detail = {"type": "reasoning.text", "index": 0}
    server = serve(sse(
        reply({"reasoning_details": [{**detail, "text": "ab"}]}),
        reply({"reasoning_details": [{**detail, "text": "cd", "signature": "s"}]}),
        reply({"content": "x"}, "stop"),
    ), text_reply("ok"))
    model = client(server, "openrouter")
    done = run(model)[-1]
    expected = [{**detail, "text": "abcd", "signature": "s"}]
    assert done["provider_data"] == {"reasoning_details": expected}
    run(model, history(provider="openrouter", model="m1", provider_data=done["provider_data"]))
    assert server.requests[1]["json"]["messages"][1]["reasoning_details"] == expected


def test_a_short_rate_limit_says_how_long_to_wait(serve):
    server = serve(failure(429, {"error": {"message": "slow down"}}, {"Retry-After": "7"}))
    with pytest.raises(ModelError) as error:
        run(client(server))
    assert error.value.rate_limited and error.value.retry_after == 7
    assert error.value.worth_a_fallback and not error.value.transient


def test_gemini_puts_the_wait_inside_a_list(serve):
    server = serve(failure(429, [{"error": {
        "code": 429, "message": "Resource exhausted", "status": "RESOURCE_EXHAUSTED",
        "details": [{"retryDelay": "19s"}]}}]))
    with pytest.raises(ModelError, match="Resource exhausted") as error:
        run(client(server, "gemini"))
    assert error.value.retry_after == 19


def test_a_spent_budget_is_not_worth_waiting_for(serve):
    server = serve(failure(429, {"error": {"message": "Quota", "code": "insufficient_quota"}},
                           {"Retry-After": "2"}))
    with pytest.raises(ModelError) as error:
        run(client(server))
    assert error.value.rate_limited and error.value.retry_after is None


def test_a_wait_written_in_the_message_is_read(serve):
    server = serve(failure(429, {"error": {"message": "Please try again in 1m2.5s."}}))
    with pytest.raises(ModelError) as error:
        run(client(server, "groq"))
    assert error.value.retry_after == 62.5


@pytest.mark.parametrize("status, transient, limited", [
    (500, True, False), (503, True, False), (400, False, False), (413, False, True),
    (401, False, False), (404, False, False),
])
def test_errors_are_sorted(serve, status, transient, limited):
    server = serve(failure(status, {"error": {"message": f"bad key {KEY}"}}))
    with pytest.raises(ModelError) as error:
        run(client(server))
    assert (error.value.transient, error.value.rate_limited) == (transient, limited)
    assert KEY not in str(error.value)


def test_a_refused_setting_is_dropped_and_sent_again(serve):
    server = serve(failure(400, {"error": {"message": "temperature is not supported"}}),
                   text_reply("ok"))
    assert run(client(server, "custom", temperature=0.3))[-1]["content"] == "ok"
    assert server.requests[0]["json"]["temperature"] == 0.3
    assert "temperature" not in server.requests[1]["json"]


def test_errors_inside_a_reply_are_reported(serve):
    server = serve(sse(reply({"content": "par"}), {"error": {"message": "overloaded"}}))
    with pytest.raises(ModelError, match="overloaded") as error:
        run(client(server))
    assert error.value.transient

    server = serve(sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "error",
                                     "error": {"message": "rate limit hit", "code": 429}}]}))
    with pytest.raises(ModelError) as error:
        run(client(server, "openrouter"))
    assert error.value.rate_limited


@pytest.mark.parametrize("broken", [
    sse(reply({"content": "half"}), done=False),
    sse("data: {not json", done=False),
    sse("data: [1, 2]"),
])
def test_a_broken_reply_is_an_error(serve, broken):
    with pytest.raises(ModelError) as error:
        run(client(serve(broken)))
    assert error.value.transient


def test_without_a_usable_key_nothing_is_sent(serve):
    server = serve()
    for key in ("", "has space", "line\nbreak"):
        model = client(server, api_key=key)
        assert not model.ready
        with pytest.raises(ModelError, match="TEST_API_KEY") as error:
            run(model)
        assert "has space" not in str(error.value)
    assert server.requests == []


def test_a_redirect_is_not_followed_with_the_key(serve):
    target = serve()
    server = serve(failure(307, "", {"Location": f"{target.url}/chat/completions"}),
                   failure(302, "", {"Location": f"{target.url}/models"}))
    with pytest.raises(ModelError):
        run(client(server))
    with pytest.raises(ModelError):
        client(server).list_models()
    assert target.requests == []


def test_an_unreachable_server_can_be_replaced():
    model = OpenAICompatibleClient("custom", "http://127.0.0.1:9", "m", needs_key=False, timeout=2)
    with pytest.raises(ModelError) as error:
        run(model)
    assert error.value.unavailable and error.value.worth_a_fallback


def test_the_model_list_leaves_out_other_kinds(serve):
    server = serve({"status": 200, "type": "application/json", "body": json.dumps({"data": [
        {"id": "models/gemini-b"}, {"id": "models/gemini-a"},
        {"id": "models/gemini-embedding-001"}, {"id": "whisper-1"}]})})
    assert client(server, "gemini").list_models() == ["gemini-a", "gemini-b"]
    assert server.requests[0]["method"] == "GET" and server.requests[0]["path"] == "/models"
