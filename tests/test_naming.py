"""Chats get names a person can read."""
from core.agent.naming import ask_name, clean, quick_name


class Model:
    no_thinking, thinking_budget = False, 3000

    def __init__(self, reply):
        self.reply = reply

    def stream_chat(self, messages, tools=None):
        if isinstance(self.reply, Exception):
            raise self.reply
        yield {"type": "done", "content": self.reply}


def test_a_name_is_short_and_clean():
    assert clean('"casio calculator clone."') == "Casio calculator clone"
    assert clean("Title: Dark mode toggle\n\nBecause ...".replace("\n", "\n")) == "Dark mode toggle"
    assert clean("I would be happy to help you with this calculator, first let us look at it") == "" == clean("")
    assert quick_name("fix it") == "Fix it" and quick_name("word " * 30).endswith("…")


def test_a_name_is_asked_for_without_thinking_and_never_fails():
    model = Model("Login page bugs")
    assert ask_name(model, "the login page has bugs") == "Login page bugs" and model.no_thinking
    assert ask_name(Model(RuntimeError("down")), "x") == ""


def test_a_chat_gets_a_name_but_a_name_a_person_gave_stays(monkeypatch):
    import time

    import app
    monkeypatch.setattr(app, "NAME_CHATS", True)
    monkeypatch.setattr(app.models_hub, "client", lambda role: Model("Casio calculator clone") if role == "main" else None)
    with app.app.test_client() as page:
        sid = page.post("/api/session/new", json={}).get_json()["session_id"]
        named = lambda: next(s["name"] for s in page.get("/api/sessions").get_json()["sessions"] if s["session_id"] == sid)
        app._name_chat_after(sid, "lets make this claucatoer beahve like a casio")
        for _ in range(50):
            if named() == "Casio calculator clone":
                break
            time.sleep(0.05)
        assert named() == "Casio calculator clone"
        page.post(f"/api/sessions/{sid}/rename", json={"name": "Mine"})
        app._name_chat_after(sid, "something else")
        time.sleep(0.1)
        assert named() == "Mine"
