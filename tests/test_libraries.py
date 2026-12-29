"""The page's libraries are fetched by their links, and only the exact files are taken."""
import io
import json

from core import libraries


def serve(monkeypatch, folder, data):
    (folder / "links.json").write_text(json.dumps({"a/b.js": {
        "url": "https://example.test/b.js",
        "sha256": "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"}}), encoding="utf-8")  # "hello"
    asked = []

    def answer(url, timeout):
        asked.append(url)
        if data is None:
            raise OSError("offline")
        return io.BytesIO(data)

    monkeypatch.setattr(libraries, "FOLDER", folder)
    monkeypatch.setattr(libraries.urllib.request, "urlopen", answer)
    return asked


def test_a_missing_file_is_fetched_once(tmp_path, monkeypatch):
    asked = serve(monkeypatch, tmp_path, b"hello")
    assert libraries.fetch(tmp_path) == [] and (tmp_path / "a/b.js").read_bytes() == b"hello"
    assert libraries.fetch(tmp_path) == [] and len(asked) == 1


def test_a_changed_file_or_no_connection_leaves_nothing_behind(tmp_path, monkeypatch):
    for data in (b"something else", None):
        serve(monkeypatch, tmp_path, data)
        assert libraries.fetch(tmp_path) == ["a/b.js"] and not (tmp_path / "a/b.js").exists()
