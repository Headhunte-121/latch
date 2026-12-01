"""The page only runs its own scripts."""
import re

from app import app


def test_every_script_carries_the_one_time_value_in_the_policy():
    client = app.test_client()
    response = client.get("/")
    policy = response.headers["Content-Security-Policy"]
    [nonce] = re.findall(r"script-src 'nonce-([\w-]+)';", policy)
    page = response.get_data(as_text=True)
    scripts = re.findall(r"<script\b[^>]*>", page)
    assert len(scripts) == 5 and all(f'nonce="{nonce}"' in tag for tag in scripts)
    assert "unsafe-eval" not in policy and "img-src 'self' data:" in policy
    assert not re.search(r"\son(click|change|input|error|load)=", page)  # blocked by the policy
    assert client.get("/").headers["Content-Security-Policy"] != policy  # new value each time
