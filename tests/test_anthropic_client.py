"""The Claude client, against a fake server."""
import pytest

from core.inference.anthropic_client import AnthropicClient
from core.inference.base import ModelError
from fake_provider import KEY, FakeProvider, failure, sse

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


@pytest.fixture
def serve():
    servers = []

    def start(*script):
        servers.append(FakeProvider(*script))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def client(server, **kwargs):
    return AnthropicClient("claude-test", kwargs.pop("api_key", KEY), base_url=server.url)


def start(index, block):
    return {"type": "content_block_start", "index": index, "content_block": block}


def delta(index, kind, **value):
    return {"type": "content_block_delta", "index": index, "delta": {"type": kind, **value}}


def stream(*events, stop="end_turn"):
    return sse(
        {"type": "message_start", "message": {"usage": {
            "input_tokens": 10, "cache_read_input_tokens": 30, "cache_creation_input_tokens": 0}}},
        "event: ping\ndata: {\"type\": \"ping\"}",
        *events,
        {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
        done=False,
    )


TOOL_TURN = stream(
    start(0, {"type": "thinking", "thinking": "", "signature": ""}),
    delta(0, "thinking_delta", thinking="hmm"),
    delta(0, "signature_delta", signature="SIG"),
    {"type": "content_block_stop", "index": 0},
    start(1, {"type": "text", "text": ""}),
    delta(1, "text_delta", text="Reading."),
    start(2, {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {}}),
    delta(2, "input_json_delta", partial_json='{"path": '),
    delta(2, "input_json_delta", partial_json='"a.py"}'),
    {"type": "content_block_stop", "index": 2},
    stop="tool_use",
)


def after_tool(done):
    return [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": done["content"], "provider": "anthropic",
         "model": "claude-test", "provider_data": done["provider_data"],
         "tool_calls": [{"id": "toolu_1", "function": {"name": "read_file",
                                                       "arguments": {"path": "a.py"}}}]},
        {"role": "tool", "tool_name": "read_file", "tool_call_id": "toolu_1", "content": "body"},
    ]


def test_a_tool_turn_is_read(serve):
    server = serve(TOOL_TURN)
    events = list(client(server).stream_chat(
        [{"role": "system", "content": "rules"}, {"role": "user", "content": "go"}], TOOLS))
    assert [e["type"] for e in events] == ["thinking", "content", "done"]
    done = events[-1]
    assert done["content"] == "Reading." and done["thinking"] == "hmm"
    assert done["tool_calls"] == [{"id": "toolu_1", "name": "read_file",
                                   "arguments": {"path": "a.py"}}]
    assert done["stats"]["prompt_tokens"] == 40 and done["stats"]["reply_tokens"] == 5

    request = server.requests[0]
    assert request["path"] == "/v1/messages"
    assert request["headers"]["x-api-key"] == KEY and "anthropic-version" in request["headers"]
    body = request["json"]
    assert body["system"][0]["text"] == "rules" and body["max_tokens"] > 0
    assert "temperature" not in body
    assert body["tools"][0]["input_schema"]["properties"] == {"path": {"type": "string"}}
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "go"}]}]


def test_reasoning_goes_back_with_the_tool_result(serve):
    server = serve(TOOL_TURN, stream(start(0, {"type": "text", "text": "Done."})))
    model = client(server)
    done = list(model.stream_chat([{"role": "user", "content": "go"}], TOOLS))[-1]
    assert list(model.stream_chat(after_tool(done), TOOLS))[-1]["content"] == "Done."
    turns = server.requests[1]["json"]["messages"]
    assert [turn["role"] for turn in turns] == ["user", "assistant", "user"]
    assert turns[1]["content"][0] == {"type": "thinking", "thinking": "hmm", "signature": "SIG"}
    assert [block["type"] for block in turns[1]["content"]] == ["thinking", "text", "tool_use"]
    assert turns[2]["content"] == [{"type": "tool_result", "tool_use_id": "toolu_1",
                                    "content": "body"}]


@pytest.mark.parametrize("change", ["another model", "shortened"])
def test_old_reasoning_is_left_out_when_it_no_longer_fits(serve, change):
    server = serve(TOOL_TURN, stream(start(0, {"type": "text", "text": "ok"})))
    model = client(server)
    done = list(model.stream_chat([{"role": "user", "content": "go"}], TOOLS))[-1]
    messages = after_tool(done)
    if change == "another model":
        messages[2]["model"] = "claude-older"
    else:
        messages[2]["tool_calls"][0]["function"]["arguments"] = {"path": "[omitted]"}
    list(model.stream_chat(messages, TOOLS))
    blocks = server.requests[1]["json"]["messages"][1]["content"]
    assert [block["type"] for block in blocks] == ["text", "tool_use"]


def test_calls_from_other_providers_are_made_acceptable(serve):
    server = serve(stream(start(0, {"type": "text", "text": "ok"})))

    def turn(call_id):
        return [
            {"role": "assistant", "content": "", "provider": "gemini", "tool_calls": [
                {"id": call_id, "function": {"name": "read_file", "arguments": "{bad"}},
                {"id": "second", "function": {"name": "read_file", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": call_id, "content": ""},
        ]

    list(client(server).stream_chat(
        [{"role": "user", "content": "go"}, *turn("fn:1"), *turn("fn:1"),
         {"role": "user", "content": "next"}], TOOLS))
    turns = server.requests[0]["json"]["messages"]
    assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant", "user"]
    ids = [b["id"] for t in turns for b in t["content"] if b["type"] == "tool_use"]
    assert len(set(ids)) == 4 and all(":" not in i for i in ids)
    assert turns[1]["content"][0]["input"] == {}
    last = turns[4]["content"]
    assert [b["type"] for b in last] == ["tool_result", "tool_result", "text"]
    assert last[1]["is_error"] is True and last[0]["tool_use_id"] == ids[2]


@pytest.mark.parametrize("response, transient, limited", [
    (failure(529, {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}),
     True, False),
    (failure(429, {"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}},
             {"retry-after": "3"}), False, True),
    (sse({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}, done=False),
     True, False),
    (sse({"type": "message_start", "message": {}}, done=False), True, False),
])
def test_errors_are_sorted(serve, response, transient, limited):
    with pytest.raises(ModelError) as error:
        list(client(serve(response)).stream_chat([{"role": "user", "content": "x"}]))
    assert (error.value.transient, error.value.rate_limited) == (transient, limited)


def test_a_refusal_is_said_plainly(serve):
    server = serve(stream(stop="refusal"))
    done = list(client(server).stream_chat([{"role": "user", "content": "x"}]))[-1]
    assert "declined" in done["content"] and "provider_data" not in done


def test_without_a_key_nothing_is_sent(serve):
    server = serve()
    with pytest.raises(ModelError, match="ANTHROPIC_API_KEY"):
        list(client(server, api_key="").stream_chat([{"role": "user", "content": "x"}]))
    assert server.requests == []
