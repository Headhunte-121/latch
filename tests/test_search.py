"""Finding files by name, and searching their text plainly or with a regular expression."""
import shutil
import tempfile
import time
from pathlib import Path

import pytest

from core.aci import sandbox
from core.aci.sandbox import name_filter, search_workspace_files
from core.agent.tools import ToolBox

FILES = {
    "app.py": "def load_user(user_id):\n    return None\n",
    "src/models.py": "class User:\n    pass\n",
    "src/api/test_users.py": "def test_load_user():\n    pass\n",
    "src/web/page.ts": "export function loadUser() {}\n",
    "src/web/page.test.js": "loadUser()\n",
    "docs/read me.md": "Call load_user first.\n",
    "docs/café.md": "Un café, s'il vous plaît.\n",
    ".env": "TOKEN=load_user\n",
    "build/out.py": "load_user\n",
    ".gitignore": "build/\n",
}


@pytest.fixture(scope="module")
def project():
    root = Path(tempfile.mkdtemp(prefix="agent_search_test_")).resolve()
    for name, content in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content, encoding="utf-8")
    yield root
    shutil.rmtree(root, ignore_errors=True)


class NoTools:
    def tools(self, workspace):
        return []


def call(project, name, **arguments):
    return ToolBox(None, "search", project, NoTools()).execute(name, arguments)


def found(project, **arguments):
    return call(project, "list_files", **arguments).content.splitlines()


# ---------------------------------------------------------------- file names
@pytest.mark.parametrize("pattern, expected", [
    ("*.py", ["app.py", "src/api/test_users.py", "src/models.py"]),
    ("*.PY", ["app.py", "src/api/test_users.py", "src/models.py"]),
    ("test_*", ["src/api/test_users.py"]),
    ("src/*.py", ["src/models.py"]),
    ("src/**/*.py", ["src/api/test_users.py", "src/models.py"]),
    ("**/*.{ts,js}", ["src/web/page.test.js", "src/web/page.ts"]),
    ("src/web", ["src/web/page.test.js", "src/web/page.ts"]),
    ("src/web/", ["src/web/page.test.js", "src/web/page.ts"]),
    ("models.py", ["src/models.py"]),
    ("./docs/*.md", ["docs/café.md", "docs/read me.md"]),
    ("**/web/", ["src/web/page.test.js", "src/web/page.ts"]),
])
def test_files_are_found_by_pattern(project, pattern, expected):
    assert found(project, pattern=pattern) == expected


def test_a_pattern_can_start_at_the_subfolder_or_the_project(project):
    wanted = ["src/web/page.ts"]
    assert found(project, path="src", pattern="*.ts") == wanted
    assert found(project, path="src", pattern="web/*.ts") == wanted
    assert found(project, path="src", pattern="src/web/*.ts") == wanted
    assert "No files under docs match *.ts" in call(
        project, "list_files", path="docs", pattern="*.ts").content


def test_secret_and_ignored_files_are_never_listed(project):
    listed = found(project, pattern="*")
    assert "app.py" in listed and ".env" not in listed and "build/out.py" not in listed
    assert "No files match *.env" in call(project, "list_files", pattern="*.env").content


def test_a_long_list_says_how_many_there_are(tmp_path):
    for number in range(230):
        (tmp_path / f"item{number:03}.txt").write_text("x", encoding="utf-8")
    text = call(tmp_path, "list_files", pattern="item*").content
    assert text.startswith("[230 files match; only 200 are shown.")
    assert "item199.txt" in text and "item200.txt" not in text


@pytest.mark.parametrize("pattern", ["*a*b*c*d*e*", "{a,b}" * 6 + "*", "x" * 400])
def test_patterns_that_could_take_too_long_are_refused(project, pattern):
    outcome = call(project, "list_files", pattern=pattern)
    assert outcome.status == "error" and "pattern" in outcome.content


def test_an_empty_pattern_means_everything():
    assert name_filter("")("any/file") and name_filter(".")("any/file")


# ---------------------------------------------------------------- text
def test_plain_search_can_be_narrowed_to_some_files(project):
    everywhere = call(project, "search_code", query="LOAD_USER").content
    assert "app.py:1:" in everywhere and "docs/read me.md:1:" in everywhere
    assert ".env" not in everywhere and "build/" not in everywhere
    narrowed = call(project, "search_code", query="load_user", files="docs/").content
    assert narrowed == "docs/read me.md:1: Call load_user first."
    assert call(project, "search_code", query="load_user", files="*.rs").content == (
        "No matches found in files matching *.rs.")


@pytest.mark.parametrize("flag", [True, "true", "True"])
def test_a_regular_expression_search(project, flag):
    outcome = call(project, "search_code", query=r"def \w+\(user_id\)", regex=flag)
    assert outcome.content == "app.py:1: def load_user(user_id):"


def test_regex_ignores_capitals_secrets_and_other_languages_work(project):
    assert [m["file"] for m in search_workspace_files(project, r"^token=", regex=True)] == []
    assert [m["file"] for m in search_workspace_files(project, r"LOAD_?user\(\)", regex=True,
                                                      files="src/")] == [
        "src/api/test_users.py", "src/web/page.test.js", "src/web/page.ts"]
    [match] = search_workspace_files(project, "caf.,", regex=True)
    assert match["file"] == "docs/café.md" and "café" in match["text"]


@pytest.mark.parametrize("query, found_in", [
    (r"def \w+\(user_id\)", "app.py:1:"), ("^class", "src/models.py:1:"),
    ("class|pass$", "src/models.py:1:"), ("export.*loadUser", "src/web/page.ts:1:"),
])
def test_a_pattern_sent_as_plain_text_is_also_tried_as_a_pattern(project, query, found_in):
    content = call(project, "search_code", query=query).content
    assert content.startswith("[No line contains that text as written.") and found_in in content


def test_text_found_as_written_is_not_read_as_a_pattern(tmp_path):
    (tmp_path / "a.txt").write_text("the sign is ^class\nclass here\n", encoding="utf-8")
    assert call(tmp_path, "search_code", query="^class").content == "a.txt:1: the sign is ^class"


def test_when_nothing_matches_either_way_it_says_so(project):
    assert call(project, "search_code", query=r"zzz\d+").content == (
        "No matches found, as written or as a regular expression.")
    for query in ("no such words", "a.b", "x[0]", "cost $5 each", r"broken(\d"):
        assert call(project, "search_code", query=query).content == "No matches found.", query


def test_a_broken_pattern_is_explained(project):
    outcome = call(project, "search_code", query="(unclosed", regex=True)
    assert outcome.status == "error" and "not a valid regular expression" in outcome.content


def test_a_pattern_that_never_finishes_is_stopped(tmp_path, monkeypatch):
    (tmp_path / "long.txt").write_text("a" * 60 + "!\n", encoding="utf-8")
    monkeypatch.setattr(sandbox, "REGEX_SECONDS", 2)
    started = time.perf_counter()
    outcome = call(tmp_path, "search_code", query="(a+)+$", regex=True)
    assert outcome.status == "error" and "took too long" in outcome.content
    assert time.perf_counter() - started < 20


def test_a_match_far_along_a_line_is_shown(tmp_path):
    (tmp_path / "wide.js").write_text("x" * 900 + "needle" + "y" * 900 + "\n", encoding="utf-8")
    for regex in (False, True):
        [match] = search_workspace_files(tmp_path, "needle", regex=regex)
        assert len(match["text"]) == 200 and "needle" in match["text"], regex


def test_binary_files_are_skipped(tmp_path):
    (tmp_path / "data.bin").write_bytes(b"needle\0\x01")
    assert search_workspace_files(tmp_path, "needle") == []
    assert search_workspace_files(tmp_path, "needle", regex=True) == []
