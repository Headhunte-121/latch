"""
Unit test verifying rich UI endpoint contracts and template assets.
"""
import pytest
from app import app


def test_index_page_includes_rich_assets():
    """Verify that templates/index.html includes KaTeX, Marked, and Highlight.js assets."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.data.decode("utf-8")

        # KaTeX
        assert "katex.min.css" in html
        assert "katex.min.js" in html

        # Marked.js
        assert "marked.min.js" in html

        # Highlight.js
        assert "highlight.min.js" in html

        # Thought accordion styles
        assert "thought-accordion" in html
        assert "latency-pill" in html
        assert "btn-copy-code" in html
