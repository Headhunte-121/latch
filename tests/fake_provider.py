"""
A model provider on 127.0.0.1 that answers from a script, so the cloud clients can be
tested over real HTTP without keys or the internet.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "test-key-123"


def sse(*events, done=True):
    """A server-sent event reply. Dicts become data lines; strings are sent as they are."""
    lines = [event if isinstance(event, str) else f"data: {json.dumps(event)}" for event in events]
    if done:
        lines.append("data: [DONE]")
    return {"status": 200, "body": "".join(line + "\n\n" for line in lines),
            "type": "text/event-stream"}


def reply(delta, finish=None):
    """One OpenAI-style chunk."""
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def text_reply(text):
    return sse(reply({"content": text}), reply({}, "stop"))


def tool_reply(name, arguments, call_id="abc", **extra):
    call = {"index": 0, "id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}, **extra}
    return sse(reply({"tool_calls": [call]}), reply({}, "tool_calls"))


def failure(status, body, headers=None):
    return {"status": status, "body": body if isinstance(body, str) else json.dumps(body),
            "type": "application/json", "headers": headers or {}}


class FakeProvider:
    def __init__(self, *script):
        self.script = list(script)
        self.requests = []  # {"method", "path", "headers", "json"}
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                provider.requests.append({
                    "method": self.command, "path": self.path,
                    "headers": {name.lower(): value for name, value in self.headers.items()},
                    "json": json.loads(body) if body else None})
                step = (provider.script.pop(0) if provider.script
                        else failure(599, "the provider was called more often than expected"))
                data = step["body"].encode("utf-8")
                self.send_response(step["status"])
                self.send_header("Content-Type", step["type"])
                self.send_header("Content-Length", str(len(data)))
                for name, value in step.get("headers", {}).items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _serve

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
