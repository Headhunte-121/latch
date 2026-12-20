"""
End-to-end parallel feature cycle built on top of Latch's existing pieces:

  1. Plan      `ask_planner` splits a feature into independent coding tasks.
  2. Isolate   Each task gets its own git worktree on a temporary branch.
  3. Build     Worker threads run `Agent.run(..., verify=True)` simultaneously,
               each with its own throwaway SQLite database and `edits` mode,
               so code -> test -> review -> fix runs per task with no collisions.
  4. Merge     Passing task branches are merged sequentially back into the base
               branch. Conflicts are aborted cleanly and never corrupt the tree.
  5. Verify    The project's test command runs once more on the combined tree.

Rate limits (such as NVIDIA NIM's 40 RPM) are enforced automatically by the
shared `RateLimiter` attached to the model client.
"""
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.storage.models import FileProposal, SessionModel, init_db

from . import checking
from .loop import Agent
from .steps import ask_planner

PARALLEL_PLANNER = (
    "You split one software feature into independent coding tasks that can run at the same time "
    "in separate copies of the repository. Avoid two tasks editing the same file whenever "
    "possible. Write 1 to 6 tasks, one per line, numbered. Each line must say which file(s) "
    "to create or edit and what behavior and tests are needed. Reply with the numbered list only."
)

MAX_PARALLEL_WORKERS = 3
MAX_SUBTASKS = 6


class _NoServers:
    """Parallel coding workers do not connect to MCP servers."""

    def tools(self, workspace):
        return []


@dataclass
class SubTask:
    index: int
    title: str
    status: str = "pending"  # pending | running | passed | failed | merged | conflict
    branch: str = ""
    worktree: Optional[str] = None
    error: str = ""
    changed_files: List[str] = field(default_factory=list)
    duration_s: float = 0.0
    notices: List[str] = field(default_factory=list)


@dataclass
class CycleReport:
    feature: str
    tasks: List[SubTask]
    merged: List[int]
    conflicts: List[int]
    failed: List[int]
    final_tests_command: Optional[str]
    final_tests_passed: bool
    final_tests_output: str
    duration_s: float


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=check,
    )


def _is_git_repo(workspace: Path) -> bool:
    result = _git(workspace, "rev-parse", "--verify", "HEAD", check=False)
    return result.returncode == 0


def _create_worktree(repo: Path, base_dir: Path, run_id: str, index: int) -> Tuple[str, Path]:
    branch = f"latch/par-{run_id}-{index}"
    worktree = base_dir / f"task-{index}"
    _git(repo, "worktree", "add", "-b", branch, str(worktree), "HEAD")
    return branch, worktree


def _remove_worktree(repo: Path, worktree: Optional[Path]) -> None:
    if not worktree:
        return
    _git(repo, "worktree", "remove", "--force", str(worktree), check=False)
    if worktree.exists():
        shutil.rmtree(worktree, ignore_errors=True)


def _is_generated_artifact(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    if any(p in ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache") for p in parts):
        return True
    return rel_path.endswith((".pyc", ".pyo"))


def _commit_changes(worktree: Path, message: str) -> List[str]:
    status = _git(worktree, "status", "--porcelain", check=False)
    files = []
    for line in status.stdout.splitlines():
        if len(line) <= 3:
            continue
        path = line[3:].strip().strip('"')
        if not _is_generated_artifact(path):
            files.append(path)
    if not files:
        return []
    _git(worktree, "add", "--", *files)
    _git(
        worktree,
        "-c", "user.name=Latch",
        "-c", "user.email=latch@local",
        "commit", "-m", message,
    )
    return files


def _make_worker_session_factory(db_path: Path):
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine, factory


def _emit(on_event: Optional[Callable[[Dict[str, Any]], None]], event: Dict[str, Any]) -> None:
    if on_event is not None:
        on_event(event)


def plan_subtasks(model, feature: str, max_tasks: int = MAX_SUBTASKS) -> List[str]:
    """Use Latch's existing planner to split a feature into parallel subtasks."""
    found = ask_planner(model, PARALLEL_PLANNER, feature, tries=2)
    return found[:max_tasks] if found else [feature]


def _run_one_task(
    task: SubTask,
    model_factory: Callable[[], Any],
    reviewer_factory: Optional[Callable[[], Any]],
    temp_root: Path,
    on_event: Optional[Callable[[Dict[str, Any]], None]],
) -> SubTask:
    started = time.perf_counter()
    task.status = "running"
    _emit(on_event, {"type": "task_start", "index": task.index, "title": task.title,
                     "branch": task.branch})

    worktree = Path(task.worktree) if task.worktree else None
    if not worktree or not worktree.is_dir():
        task.status = "failed"
        task.error = "Worktree directory missing."
        task.duration_s = round(time.perf_counter() - started, 2)
        return task

    db_path = temp_root / f"worker-{task.index}.db"
    engine, session_factory = _make_worker_session_factory(db_path)
    sid = f"par-{task.index}-{uuid.uuid4().hex[:8]}"
    try:
        db = session_factory()
        try:
            db.add(SessionModel(session_id=sid, name=task.title[:80],
                                workspace=str(worktree), permission_mode="edits"))
            db.commit()
        finally:
            db.close()

        model = model_factory()
        reviewer = reviewer_factory() if reviewer_factory else None
        agent = Agent(model, _NoServers(), session_factory, commands=False, worker=reviewer)

        prompt = (
            f"Implement this task completely in the current project folder:\n{task.title}\n\n"
            "Keep changes focused strictly on this task. Add or update unit tests for your "
            "changes when appropriate."
        )
        errors: List[str] = []
        for event in agent.run(sid, worktree, prompt=prompt, verify=True):
            kind = event.get("type")
            if kind == "notice":
                task.notices.append(str(event.get("message", "")))
            elif kind == "error":
                errors.append(str(event.get("message", "")))

        if errors:
            task.status = "failed"
            task.error = "; ".join(errors)
        else:
            task.changed_files = _commit_changes(worktree, f"latch: {task.title[:72]}")
            if not task.changed_files:
                db = session_factory()
                try:
                    approved = db.query(FileProposal).filter(
                        FileProposal.session_id == sid,
                        FileProposal.status == "APPROVED",
                    ).count()
                finally:
                    db.close()
                task.status = "failed"
                task.error = ("No files were changed." if not approved
                              else "Changes were approved but left the tree clean.")
            else:
                # Require passing tests on the worker branch before marking it ready to merge.
                _, passed, output = checking.run_tests(worktree)
                if passed:
                    task.status = "passed"
                else:
                    task.status = "failed"
                    task.error = f"Tests failed on worker branch:\n{output[-1500:]}"
    except Exception as exc:
        task.status = "failed"
        task.error = f"{type(exc).__name__}: {exc}"
    finally:
        engine.dispose()
        task.duration_s = round(time.perf_counter() - started, 2)
        _emit(on_event, {"type": "task_done", "index": task.index, "status": task.status,
                         "changed_files": task.changed_files, "error": task.error,
                         "duration_s": task.duration_s})
    return task


def run_feature_cycle(
    workspace: Path,
    feature: str,
    model_factory: Callable[[], Any],
    reviewer_factory: Optional[Callable[[], Any]] = None,
    tasks: Optional[List[str]] = None,
    max_workers: int = MAX_PARALLEL_WORKERS,
    max_tasks: int = MAX_SUBTASKS,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> CycleReport:
    """
    Run a full parallel end-to-end cycle for `feature` inside git repo `workspace`:
      plan -> git worktrees -> parallel (code/test/review/fix) -> merge -> final tests.
    """
    started = time.perf_counter()
    repo = Path(workspace).resolve()
    if not _is_git_repo(repo):
        raise ValueError(f"{repo} must be a git repository with at least one commit.")

    if tasks is None:
        titles = plan_subtasks(model_factory(), feature, max_tasks=max_tasks)
    else:
        titles = [t.strip() for t in tasks if t and t.strip()][:max_tasks]
    if not titles:
        raise ValueError("No subtasks to run.")

    run_id = uuid.uuid4().hex[:8]
    temp_root = Path(tempfile.mkdtemp(prefix=f"latch_par_{run_id}_"))
    subtasks: List[SubTask] = []
    event_lock = threading.Lock()

    def safe_emit(event: Dict[str, Any]) -> None:
        with event_lock:
            _emit(on_event, event)

    safe_emit({"type": "plan", "feature": feature, "tasks": titles})

    merged: List[int] = []
    conflicts: List[int] = []
    failed: List[int] = []
    final_cmd: Optional[str] = None
    final_passed = False
    final_output = ""

    try:
        # 1. Create an isolated git worktree per task.
        for idx, title in enumerate(titles, start=1):
            branch, wt = _create_worktree(repo, temp_root, run_id, idx)
            subtasks.append(SubTask(index=idx, title=title, branch=branch, worktree=str(wt)))

        # 2. Execute all coding tasks concurrently (shared RateLimiter caps RPM).
        workers = max(1, min(max_workers, len(subtasks)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_run_one_task, task, model_factory, reviewer_factory, temp_root, safe_emit)
                for task in subtasks
            ]
            for fut in as_completed(futures):
                fut.result()

        # 3. Sequentially merge passing branches back into the repo.
        for task in subtasks:
            if task.status != "passed":
                failed.append(task.index)
                continue
            merge = _git(repo, "merge", "--no-ff", "-m", f"merge: {task.title[:72]}",
                         task.branch, check=False)
            if merge.returncode == 0:
                task.status = "merged"
                merged.append(task.index)
                safe_emit({"type": "merge", "index": task.index, "status": "merged",
                           "branch": task.branch})
            else:
                _git(repo, "merge", "--abort", check=False)
                task.status = "conflict"
                task.error = (merge.stdout + "\n" + merge.stderr).strip()
                conflicts.append(task.index)
                safe_emit({"type": "merge", "index": task.index, "status": "conflict",
                           "branch": task.branch, "error": task.error})

        # 4. Run full tests once on the merged repository.
        final_cmd, final_passed, final_output = checking.run_tests(repo)
        safe_emit({"type": "final_tests", "command": final_cmd, "passed": final_passed})
    finally:
        # Clean up temporary worktrees; keep unmerged/conflicted branches for inspection.
        for task in subtasks:
            if task.worktree:
                _remove_worktree(repo, Path(task.worktree))
            if task.status == "merged" and task.branch:
                _git(repo, "branch", "-d", task.branch, check=False)
        _git(repo, "worktree", "prune", check=False)
        shutil.rmtree(temp_root, ignore_errors=True)

    report = CycleReport(
        feature=feature,
        tasks=subtasks,
        merged=merged,
        conflicts=conflicts,
        failed=failed,
        final_tests_command=final_cmd,
        final_tests_passed=final_passed,
        final_tests_output=final_output,
        duration_s=round(time.perf_counter() - started, 2),
    )
    safe_emit({"type": "done", "merged": merged, "conflicts": conflicts, "failed": failed,
               "final_tests_passed": final_passed, "duration_s": report.duration_s})
    return report
