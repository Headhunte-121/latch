"""Unit tests for the parallel git-worktree end-to-end feature cycle."""
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import pytest

from core.agent.parallel import run_feature_cycle
from fakes import FakeModel


def _init_repo(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(path), check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=str(path), check=True)
    (path / "README.md").write_text("# Demo\n", encoding="utf-8")
    (path / "test_demo.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=str(path), check=True, capture_output=True)


@pytest.fixture
def git_repo():
    folder = Path(tempfile.mkdtemp(prefix="latch_par_test_")).resolve()
    _init_repo(folder)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def test_parallel_cycle_runs_in_worktrees_and_merges(git_repo):
    events = []
    scripts = {
        "alpha": [
            [("write_file", {"path": "alpha.py", "content": "def alpha():\n    return 1\n"})],
            "Done alpha.",
            "PASS",
        ],
        "beta": [
            [("write_file", {"path": "beta.py", "content": "def beta():\n    return 2\n"})],
            "Done beta.",
            "PASS",
        ],
    }

    lock = threading.Lock()
    calls = {"n": 0}

    def make_model():
        with lock:
            key = "alpha" if calls["n"] == 0 else "beta"
            calls["n"] += 1
        return FakeModel(*scripts[key])

    report = run_feature_cycle(
        workspace=git_repo,
        feature="Add alpha and beta helpers",
        model_factory=make_model,
        tasks=["Add alpha.py with alpha()", "Add beta.py with beta()"],
        max_workers=2,
        on_event=events.append,
    )

    assert sorted(report.merged) == [1, 2], [(t.index, t.status, t.error) for t in report.tasks]
    assert report.conflicts == []
    assert report.failed == []
    assert report.final_tests_passed is True
    assert (git_repo / "alpha.py").is_file()
    assert (git_repo / "beta.py").is_file()
    # Temporary worktrees should be cleaned up.
    wt_list = subprocess.run(["git", "worktree", "list"], cwd=str(git_repo),
                             capture_output=True, text=True, check=True).stdout
    assert len(wt_list.strip().splitlines()) == 1
    assert any(e["type"] == "done" for e in events)


def test_parallel_cycle_aborts_conflicts_cleanly(git_repo):
    lock = threading.Lock()
    calls = {"n": 0}

    def make_model():
        with lock:
            content = "# Version A\n" if calls["n"] == 0 else "# Version B\n"
            calls["n"] += 1
        return FakeModel(
            [("write_file", {"path": "README.md", "content": content})],
            "Updated README.",
            "PASS",
        )

    report = run_feature_cycle(
        workspace=git_repo,
        feature="Update README",
        model_factory=make_model,
        tasks=["Set README to A", "Set README to B"],
        max_workers=2,
    )

    assert len(report.merged) == 1
    assert len(report.conflicts) == 1
    assert report.failed == []
    # Repository must not be left in a conflicted/merging state.
    status = subprocess.run(["git", "status", "--porcelain"], cwd=str(git_repo),
                            capture_output=True, text=True, check=True).stdout
    non_cache = [line for line in status.splitlines() if "__pycache__" not in line and ".pytest_cache" not in line]
    assert non_cache == []
