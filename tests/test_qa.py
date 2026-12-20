"""QA testing on its own: no approvals, only the browser, only the site named, and a report."""
import json
import uuid

import pytest

import app as app_module
from core.agent import qa
from fakes import FakeModel
from test_browser import FakeBrowser


@pytest.fixture
def chat(monkeypatch):
    browser = FakeBrowser()
    monkeypatch.setattr(app_module, "browser_access", browser)
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"qa-{uuid.uuid4()}"}

    class Chat:
        def model(self, *script):
            self.fake = FakeModel(*script)
            monkeypatch.setattr(app_module, "model_client", self.fake)
            return self.fake

        def stream(self, **body):
            response = client.post("/api/chat/stream", headers=headers, json=body)
            return [json.loads(line) for line in response.get_data(as_text=True).splitlines()]

        def history(self):
            return client.get("/history", headers=headers).get_json()["history"]

        def get(self, url):
            return client.get(url, headers=headers)

    Chat.browser = browser
    yield Chat()
    app_module.mcp_manager.close_all()


def open_page(url="https://shop.test/cart"):
    return [("browser_open", {"url": url})]


def test_a_run_asks_nothing_and_reports_each_case(chat):
    model = chat.model(open_page(), "PASS: it loads.", "PASS: shown",
                       open_page(), "FAIL: the total is wrong.", "FAIL: 2 x 5 is not 12")
    events = chat.stream(prompt="Test https://shop.test/cart\n1. open it\n2. check the total", qa=True)
    assert [e for e in events if e["type"] == "done"][-1]["reason"] == "complete"
    offered = {s["function"]["name"] for s in model.calls[0][1]}
    assert offered and all(name.startswith("browser_") for name in offered)
    text = chat.history()[-1]["content"]
    assert "2 test cases: 1 passed, 1 failed" in text
    link = text.split("[Full report](")[1].split(")")[0]
    assert "check the total" in chat.get(link).get_data(as_text=True)


def test_other_sites_are_left_alone(chat):
    chat.model(open_page("https://evil.test/"), open_page(), "BLOCKED: could not.", "BLOCKED: same",
               open_page(), "PASS: ok.", "PASS: ok")
    chat.stream(prompt="Test shop.test please: https://shop.test\n1. a\n2. b", qa=True)
    assert all("evil" not in args["url"] for _, args in chat.browser.done)


def test_a_bug_that_does_not_hold_up_is_marked(chat):
    chat.model(open_page(), "FAIL: price broken.", "PASS: the price is right",
               open_page(), "PASS: ok.", "PASS: ok")
    chat.stream(prompt="https://shop.test\n1. a\n2. b", qa=True)
    assert "1 possible bugs not confirmed" in chat.history()[-1]["content"]


def test_an_address_is_needed(chat):
    model = chat.model()
    events = chat.stream(prompt="test my shop", qa=True)
    assert model.calls == [] and any("web address" in e.get("message", "") for e in events
                                     if e["type"] == "error")


def test_devices_are_read_from_the_request():
    assert qa.devices_in("test https://m.shop.test on the iPad and phone") == ["phone", "ipad"]
    assert qa.devices_in("test https://shop.test/mobile") == ["desktop"]
    assert qa.devices_in("on all devices") == ["desktop", "tablet", "phone", "ipad"]
    assert qa.device_of("[tablet] add") == "tablet" and qa.device_of("add") == "desktop"


def test_addresses_and_sites():
    assert qa.addresses("go to www.shop.test/x, then localhost:8000.") == [
        "https://www.shop.test/x", "http://localhost:8000"]
    assert qa.on_site("eu.shop.test", ["shop.test"]) and not qa.on_site("shop.test.evil.com", ["shop.test"])
    assert qa.verdict_of("**PASS** fine") == "PASS" and qa.verdict_of("It works") == "UNCLEAR"
