"""
Run a command the user approved.

Whether a command is safe is the user's decision: they see the exact text before it
runs. This module limits accidents: a time limit that ends the whole process tree,
no keyboard input, limited output, and no secrets from Latch's environment.
It is not a sandbox: the command can do anything the user's account can.

A command runs in the background, so its output can be followed as it arrives and
it can be stopped.
"""
import codecs
import json
import logging
import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

DEFAULT_TIMEOUT = 120
MAX_COMMAND_CHARS = 2000
MAX_KEPT_BYTES = 200_000    # output kept in memory, from the end
MAX_REPORT_CHARS = 6000     # output shown to the model and the user, from the end
_SECRET_VARIABLE = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.IGNORECASE)
_OWN_VARIABLES = ("LATCH_", "AGENT_", "FLASK_")
# Terminal control sequences, such as the colours some test runners write, and the start
# of one that has not fully arrived.
_CONTROL = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\^_])")
_UNFINISHED = re.compile(r"\x1b(?:\[[0-?]*[ -/]*|\][^\x07\x1b]*\x1b?)?$")


@dataclass
class CommandResult:
    exit_code: Optional[int]  # None if it was stopped before it finished
    output: str
    seconds: float
    stopped: bool = False     # the user stopped it


def command_problem(command: str) -> Optional[str]:
    if not command.strip():
        return "the command is empty."
    if "\n" in command or "\r" in command or "\0" in command:
        return "give one command on one line."
    if len(command) > MAX_COMMAND_CHARS:
        return "the command is too long."
    return None


def time_limit() -> float:
    try:
        return max(1.0, float(os.environ.get("LATCH_COMMAND_TIMEOUT", DEFAULT_TIMEOUT)))
    except ValueError:
        return DEFAULT_TIMEOUT


def command_environment(workspace: Path, path_programs_only: bool = False) -> dict:
    """
    Our environment without secrets, using the project's virtual environment if present.

    With `path_programs_only`, Windows does not run a program from the project folder just
    because its name was typed: a new `git.bat` there cannot stand in for git.
    """
    env = {name: value for name, value in os.environ.items()
           if not _SECRET_VARIABLE.search(name) and not name.upper().startswith(_OWN_VARIABLES)}
    if path_programs_only:
        env["NoDefaultCurrentDirectoryInExePath"] = "1"
    for folder in (".venv", "venv"):
        scripts = Path(workspace) / folder / ("Scripts" if os.name == "nt" else "bin")
        if scripts.is_dir():
            env["VIRTUAL_ENV"] = str(Path(workspace) / folder)
            env["PATH"] = str(scripts) + os.pathsep + env.get("PATH", "")
            break
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"  # so a Python program's output arrives while it runs
    return env


def _stop_tree(process: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.kill()


class CommandRun:
    """One command running through the system shell in the project folder."""

    def __init__(self, command: str, workspace: Path, timeout: Optional[float] = None,
                 on_done: Optional[Callable[[CommandResult], None]] = None,
                 path_programs_only: bool = False):
        self.command = command
        self.workspace = workspace
        self.path_programs_only = path_programs_only  # see command_environment
        self.limit = timeout or time_limit()
        self.on_done = on_done            # called once, before `finished` is set
        self.result: Optional[CommandResult] = None
        self.finished = threading.Event()
        self.started = 0.0
        self._chunks: deque = deque()
        self._kept = 0                    # bytes still held
        self._total = 0                   # bytes ever received
        self._news = threading.Condition()
        self._ended = False               # no more output will be handed out
        self._stop_asked = False
        self._process: Optional[subprocess.Popen] = None

    def start(self) -> "CommandRun":
        self.started = time.monotonic()
        self._process = subprocess.Popen(
            self.command, shell=True, cwd=self.workspace,
            env=command_environment(self.workspace, self.path_programs_only),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        reader = threading.Thread(target=self._collect, daemon=True)
        reader.start()
        threading.Thread(target=self._watch, args=(reader,), daemon=True).start()
        return self

    def stop(self) -> bool:
        """End the command and everything it started. False if it had already ended."""
        if self._process is None or self._process.poll() is not None:
            return False
        self._stop_asked = True
        _stop_tree(self._process)
        return True

    def seconds(self) -> float:
        return round(time.monotonic() - self.started, 1)

    def follow(self, wait: float = 1.0) -> Iterator[str]:
        """
        Yield the output as it arrives, from the oldest part still held. Yields an empty
        string when nothing new came within `wait` seconds. Ends when the command does.
        """
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        position = 0  # bytes already handed out
        held = ""     # a control sequence still arriving
        while True:
            with self._news:
                if position >= self._total and not self._ended:
                    self._news.wait(wait)
                first = self._total - self._kept  # where the held output begins
                new = b"".join(self._chunks)[max(0, position - first):] if position < self._total else b""
                position = self._total
                ended = self._ended
            text = held + decoder.decode(new, final=ended)
            cut = None if ended else _UNFINISHED.search(text)
            text, held = (text[:cut.start()], cut.group()) if cut else (text, "")
            text = _CONTROL.sub("", text).replace("\r\n", "\n")
            if text or not ended:
                yield text
            if ended:
                return
            if new:
                time.sleep(0.1)  # gather a chatty program's output into fewer pieces

    def _collect(self) -> None:
        while chunk := self._process.stdout.read1(65536):
            with self._news:
                self._chunks.append(chunk)
                self._kept += len(chunk)
                self._total += len(chunk)
                while self._kept > MAX_KEPT_BYTES and len(self._chunks) > 1:
                    self._kept -= len(self._chunks.popleft())
                self._news.notify_all()

    def _watch(self, reader: threading.Thread) -> None:
        exit_code: Optional[int] = None
        try:
            try:
                exit_code = self._process.wait(self.limit)
            except subprocess.TimeoutExpired:
                _stop_tree(self._process)
                self._process.wait(10)
            reader.join(5)  # a program left running in the background may hold the output open
        finally:
            with self._news:
                data = b"".join(self._chunks)
                cut = self._total > self._kept
                self._ended = True
                self._news.notify_all()
            output = _CONTROL.sub("", data.decode("utf-8", errors="replace"))
            output = output.replace("\r\n", "\n").rstrip()
            if len(output) > MAX_REPORT_CHARS or cut:
                output = "[earlier output left out]\n" + output[-MAX_REPORT_CHARS:]
            self.result = CommandResult(None if self._stop_asked else exit_code, output,
                                        self.seconds(), self._stop_asked)
            try:
                if self.on_done:
                    self.on_done(self.result)
            except Exception:
                logging.getLogger(__name__).exception("Could not record a command's result")
            finally:
                self.finished.set()


def run_command(command: str, workspace: Path, timeout: Optional[float] = None) -> CommandResult:
    """Run `command` and wait for it to end."""
    run = CommandRun(command, workspace, timeout).start()
    run.finished.wait()
    return run.result


def report(result: CommandResult) -> str:
    if result.stopped:
        status = f"The user stopped it after {result.seconds}s."
    elif result.exit_code is None:
        status = f"Stopped after {result.seconds}s because it took too long."
    else:
        status = f"Exit code {result.exit_code} after {result.seconds}s."
    return f"{status}\n{result.output or '(no output)'}"


def likely_test_command(workspace: Path, files: Iterable[str]) -> Optional[str]:
    """A guess at how this project runs its tests, from its files."""
    names = set(files)
    if any(re.search(r"(^|/)(test_[^/]*|[^/]*_test)\.py$", name) for name in names):
        return "python -m pytest -q"
    if "package.json" in names:
        try:
            scripts = json.loads((Path(workspace) / "package.json").read_text(encoding="utf-8-sig"))
            if "test" in scripts.get("scripts", {}):
                return "npm test"
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    if "Cargo.toml" in names:
        return "cargo test"
    if "go.mod" in names:
        return "go test ./..."
    return None
