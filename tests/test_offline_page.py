"""The page loads everything from Latch itself, so it works offline after the first start."""
import re
from pathlib import Path

import pytest

import app as app_module
from core import libraries

ROOT = Path(app_module.__file__).parent


def page():
    return app_module.app.test_client().get("/")


def test_the_page_names_no_other_site():
    html = page().get_data(as_text=True)
    assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", html)
    assert "cdn.jsdelivr" not in (ROOT / "templates" / "index.html").read_text(encoding="utf-8")


def test_the_policy_allows_only_latch_itself():
    policy = page().headers["Content-Security-Policy"]
    assert "http" not in policy and "font-src 'self' data:" in policy


def test_every_library_the_page_names_is_served():
    assert libraries.fetch() == []
    html = page().get_data(as_text=True)
    used = set(re.findall(r"/static/vendor/[\w./-]+\.(?:js|css)", html))
    used |= {"/static/vendor/highlight/github.min.css"}  # the light theme, switched in by script
    client = app_module.app.test_client()
    for path in sorted(used):
        response = client.get(path)
        assert response.status_code == 200 and len(response.data) > 500, path


def test_the_maths_fonts_are_there():
    assert libraries.fetch() == []
    css = (ROOT / "static/vendor/katex/katex.min.css").read_text(encoding="utf-8")
    for name in set(re.findall(r"url\(fonts/([\w-]+\.woff2)\)", css)):
        assert (ROOT / "static/vendor/katex/fonts" / name).is_file(), name


@pytest.mark.access_code
def test_the_libraries_also_need_the_access_code(monkeypatch):
    monkeypatch.setattr(app_module, "LAUNCH_TOKEN", "code-for-this-test")
    client = app_module.app.test_client()
    assert client.get("/static/vendor/marked/marked.min.js").status_code == 401
