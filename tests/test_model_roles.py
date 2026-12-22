"""Choosing a model for each job, and agreeing to use a cloud provider."""
import dataclasses
import json

import pytest

import app as app_module
from core.inference import providers
from fake_provider import FakeProvider
from fakes import FakeModel

SECRET = "sk-private-987654321"


@pytest.fixture
def app(monkeypatch, tmp_path):
    local = FakeModel()
    local.model = "small:4b"
    local.installed_models = lambda timeout=2: ["small:4b", "tiny:1b"]
    monkeypatch.setattr(app_module, "model_client", local)
    monkeypatch.setattr(app_module, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(app_module, "KEYS_PATH", tmp_path / ".env")

    class App:
        client = app_module.app.test_client()
        hub = app_module.models_hub
        keys = tmp_path / ".env"
        settings = tmp_path / "settings.json"
        model = local

        def post(self, **body):
            return self.client.post("/api/settings", json=body)

        def get(self):
            return self.client.get("/api/settings").get_json()

        def provider(self, name):
            return next(p for p in self.get()["providers"] if p["id"] == name)

    return App()


def choose(provider, model, role="main"):
    return {role: {"provider": provider, "model": model}}


def test_a_cloud_model_needs_agreement_and_then_a_key(app):
    response = app.post(roles=choose("gemini", "gemini-test"))
    assert response.status_code == 409
    assert response.get_json()["needs_consent"] == "gemini"
    assert "free tier" in response.get_json()["error"]

    response = app.post(consent="gemini", roles=choose("gemini", "gemini-test"))
    assert response.status_code == 400 and "GEMINI_API_KEY" in response.get_json()["error"]
    assert not app.settings.exists()  # nothing is half saved

    app.keys.write_text(f"GEMINI_API_KEY={SECRET}\n", encoding="utf-8")
    response = app.post(consent="gemini", roles=choose("gemini", "gemini-test"))
    assert response.status_code == 200
    assert response.get_json()["roles"]["main"] == {"provider": "gemini", "model": "gemini-test"}
    main = app.hub.client("main")
    assert (main.provider, main.model, main.num_ctx, main.ready) == ("gemini", "gemini-test", 1000000, True)
    assert main.temperature is None
    assert app.model.model == "small:4b"  # the local choice is untouched


def test_the_key_never_reaches_the_page_or_the_settings_file(app):
    app.keys.write_text(f"GEMINI_API_KEY={SECRET}\n", encoding="utf-8")
    app.post(consent="gemini", roles=choose("gemini", "gemini-test"))
    pages = [app.client.get("/api/settings"), app.client.get("/api/system/status"),
             app.client.get("/api/context/manifest"), app.client.get("/")]
    assert all(SECRET not in page.get_data(as_text=True) for page in pages)
    assert SECRET not in app.settings.read_text()
    assert app.provider("gemini")["has_key"] is True
    status = pages[1].get_json()
    assert (status["provider"], status["cloud"], status["ready"]) == ("gemini", True, True)
    assert status["active_model"] == "gemini-test" and status["context_window"] == 1000000


@pytest.mark.parametrize("text", [
    "# mine\nGEMINI_API_KEY = 'abc'\n", 'export GEMINI_API_KEY="abc"\r\n', "GEMINI_API_KEY=abc",
])
def test_key_files_are_read_forgivingly(tmp_path, text):
    for encoding in ("utf-8", "utf-8-sig", "utf-16"):  # Windows PowerShell writes UTF-16
        (tmp_path / ".env").write_text(text, encoding=encoding)
        assert providers.api_key("gemini", tmp_path / ".env") == "abc", encoding


def test_an_environment_key_wins(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("GEMINI_API_KEY=file\n")
    monkeypatch.setenv("GEMINI_API_KEY", " env ")
    assert providers.api_key("gemini", tmp_path / ".env") == "env"
    assert providers.api_key("openai", tmp_path / "missing") == ""
    assert providers.api_key("ollama", tmp_path / ".env") == ""


def test_other_jobs_can_be_set_and_cleared(app):
    assert app.post(roles=choose("ollama", "tiny:1b", "helper")).status_code == 200
    helper = app.hub.client("helper")
    assert helper.model == "tiny:1b" and helper is not app.model
    assert app.hub.client("fallback") is None and app.hub.client("reviewer") is None
    assert app.hub.client("main") is app.model
    assert app.post(roles={"helper": None}).status_code == 200
    assert app.hub.client("helper") is None


@pytest.mark.parametrize("body", [
    {"roles": {"main": None}}, {"roles": {"boss": None}}, {"roles": []},
    {"roles": {"main": {"provider": "nowhere", "model": "m"}}},
    {"roles": {"main": {"provider": ["gemini"], "model": "m"}}},
    {"roles": {"main": {"provider": "ollama", "model": "has space"}}},
    {"roles": {"main": {"provider": "ollama", "model": "missing:1b"}}},
    {"roles": {"main": "ollama"}}, {"consent": ["gemini"]}, {"consent": "nobody"},
    {"cloud_ctx": 123}, {"cloud_ctx": "8192"},
])
def test_invalid_settings_change_nothing(app, body):
    assert app.post(**body).status_code == 400
    assert not app.settings.exists()


@pytest.mark.parametrize("saved", [
    {"roles": "x", "consent": "gemini"},
    {"roles": {"main": {"provider": ["a"], "model": "m"}}, "consent": [{}]},
    {"roles": {"main": {"provider": "gemini", "model": "m"}}},  # never agreed to
])
def test_a_strange_settings_file_falls_back_to_the_local_model(app, saved):
    app.settings.write_text(json.dumps(saved))
    assert app.get()["roles"]["main"] == {"provider": "ollama", "model": "small:4b"}
    assert app.hub.client("main") is app.model
    response = app.post(consent="groq", roles=choose("ollama", "tiny:1b", "helper"))
    assert response.status_code == 200, response.get_json()
    assert app.hub.client("helper").model == "tiny:1b"


def test_settings_from_the_previous_version_still_apply(app):
    app.settings.write_text(json.dumps({"model": "tiny:1b", "num_ctx": 16384}))
    app.hub.apply()
    assert (app.model.model, app.model.num_ctx) == ("tiny:1b", 16384)
    app.post(num_ctx=4096)
    assert json.loads(app.settings.read_text())["local_model"] == "tiny:1b"


def test_the_local_model_is_remembered_while_a_cloud_model_is_used(app):
    app.keys.write_text("GEMINI_API_KEY=k\n")
    app.post(model="tiny:1b")
    app.post(consent="gemini", roles=choose("gemini", "gemini-test"))
    app.model.model = "small:4b"  # as after a restart
    app.hub.apply()
    assert app.model.model == "tiny:1b"
    assert app.get()["roles"]["main"]["provider"] == "gemini"


def test_cloud_context_is_automatic_until_chosen(app):
    app.keys.write_text("GROQ_API_KEY=k\n")
    app.post(consent="groq", roles=choose("groq", "m"))
    assert app.hub.client("main").num_ctx == 8192  # the free tier cannot take more
    assert app.hub.client("main").temperature == 0.3
    app.post(cloud_ctx=65536)
    assert app.hub.client("main").num_ctx == 65536
    app.post(cloud_ctx=0)
    assert app.hub.client("main").num_ctx == 8192


def test_naming_a_provider_in_the_environment_is_agreeing_to_it(app, monkeypatch):
    monkeypatch.setenv("LATCH_PROVIDER", "gemini")
    roles = app.get()["roles"]
    assert roles["main"] == {"provider": "gemini",
                             "model": providers.PROVIDERS["gemini"].models[0]}
    monkeypatch.setenv("LATCH_MODEL", "gemini-other")
    assert app.get()["roles"]["main"]["model"] == "gemini-other"
    app.post(model="tiny:1b")  # a choice made in the app wins
    assert app.get()["roles"]["main"] == {"provider": "ollama", "model": "tiny:1b"}


def test_the_benchmark_can_use_another_model(app):
    from core.inference import SettingsError
    from evals.run import choose_model

    assert choose_model(app_module, None, None) is app.model
    assert choose_model(app_module, None, "tiny:1b").model == "tiny:1b"
    with pytest.raises(SettingsError, match="GEMINI_API_KEY"):
        choose_model(app_module, "gemini", None)
    app.keys.write_text("GEMINI_API_KEY=k\n")
    chosen = choose_model(app_module, "gemini", None)
    assert (chosen.provider, chosen.model) == ("gemini", "gemini-4-hydrogen")
    with pytest.raises(SettingsError, match="known provider|Unknown provider"):
        choose_model(app_module, "nowhere", "m")


def test_your_own_server(app, monkeypatch):
    monkeypatch.delenv("LATCH_CUSTOM_URL", raising=False)
    assert app.provider("custom")["cloud"] is False
    assert app.post(roles=choose("custom", "local-model")).status_code == 200
    assert app.hub.client("main").ready  # no key needed

    monkeypatch.setenv("LATCH_CUSTOM_URL", "http://example.com/v1")
    response = app.post(roles=choose("custom", "m", "helper"))
    assert response.status_code == 400 and "https" in response.get_json()["error"]
    assert app.get()["roles"]["main"]["provider"] == "ollama"  # no longer on this computer

    monkeypatch.setenv("LATCH_CUSTOM_URL", "https://one.example/v1")
    assert app.post(roles=choose("custom", "m")).status_code == 409
    assert app.post(consent="custom", roles=choose("custom", "m")).status_code == 200
    monkeypatch.setenv("LATCH_CUSTOM_URL", "https://two.example/v1")
    assert app.post(roles=choose("custom", "m")).status_code == 409  # a new address, ask again


def test_a_provider_is_contacted_only_after_agreement(app, monkeypatch):
    server = FakeProvider({"status": 200, "type": "application/json", "body": json.dumps(
        {"data": [{"id": "zeta"}, {"id": providers.PROVIDERS["gemini"].models[1]}]})})
    monkeypatch.setitem(providers.PROVIDERS, "gemini", dataclasses.replace(
        providers.PROVIDERS["gemini"], base_url=server.url))
    app.keys.write_text("GEMINI_API_KEY=k\n")
    try:
        def listed():
            return app.client.get("/api/models?provider=gemini").get_json()

        assert listed()["source"] == "suggested" and server.requests == []
        app.post(consent="gemini")
        assert listed() == {"source": "live",
                            "models": [providers.PROVIDERS["gemini"].models[1], "zeta"]}
        assert listed()["source"] == "live" and len(server.requests) == 1  # remembered
    finally:
        server.close()
    assert app.client.get("/api/models?provider=ollama").get_json()["models"] == ["small:4b", "tiny:1b"]
    assert app.client.get("/api/models?provider=nobody").status_code == 400


def test_a_failed_model_list_keeps_the_suggestions(app, monkeypatch):
    server = FakeProvider({"status": 401, "type": "application/json", "body": "{}"})
    monkeypatch.setitem(providers.PROVIDERS, "gemini", dataclasses.replace(
        providers.PROVIDERS["gemini"], base_url=server.url))
    app.keys.write_text("GEMINI_API_KEY=k\n")
    app.post(consent="gemini")
    try:
        data = app.client.get("/api/models?provider=gemini").get_json()
    finally:
        server.close()
    assert data["source"] == "suggested" and data["models"] and "401" in data["error"]
