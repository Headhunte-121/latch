"""Choosing the model and context size in the app."""
import json

import app as app_module
from fakes import FakeModel


def use_fake(monkeypatch, tmp_path, installed=("small:4b", "big:9b")):
    model = FakeModel()
    model.model = "small:4b"
    model.installed_models = lambda timeout=2: None if installed is None else list(installed)
    monkeypatch.setattr(app_module, "model_client", model)
    monkeypatch.setattr(app_module, "SETTINGS_PATH", tmp_path / "settings.json")
    return app_module.app.test_client(), model


def test_a_choice_is_applied_and_saved(monkeypatch, tmp_path):
    client, model = use_fake(monkeypatch, tmp_path)
    data = client.post("/api/settings", json={"model": "big:9b", "num_ctx": 16384}).get_json()
    assert (data["model"], data["num_ctx"]) == ("big:9b", 16384)
    assert (model.model, model.num_ctx) == ("big:9b", 16384)
    saved = json.loads((tmp_path / "settings.json").read_text())
    assert (saved["local_model"], saved["num_ctx"]) == ("big:9b", 16384)

    model.model, model.num_ctx = "small:4b", 8192  # as after a restart
    app_module.models_hub.apply()
    assert (model.model, model.num_ctx) == ("big:9b", 16384)


def test_invalid_choices_change_nothing(monkeypatch, tmp_path):
    client, model = use_fake(monkeypatch, tmp_path)
    for body in ({"model": "missing:1b"}, {"num_ctx": 123}, {"num_ctx": "8192"}, {"model": 5}):
        assert client.post("/api/settings", json=body).status_code == 400, body
    assert (model.model, model.num_ctx) == ("small:4b", 8192)
    assert not (tmp_path / "settings.json").exists()


def test_without_ollama_the_model_cannot_be_changed(monkeypatch, tmp_path):
    client, _ = use_fake(monkeypatch, tmp_path, installed=None)
    assert client.post("/api/settings", json={"model": "big:9b"}).status_code == 503
    assert client.get("/api/settings").get_json()["models"] == []


def test_a_damaged_settings_file_is_ignored(monkeypatch, tmp_path):
    use_fake(monkeypatch, tmp_path)
    for text in ("not json", "[1]"):
        (tmp_path / "settings.json").write_text(text)
        assert app_module.models_hub.load() == {}
