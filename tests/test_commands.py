"""
Running commands: nothing runs without approval, and approved commands are bounded.
"""
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

import app as app_module
from core.agent.commands import (CommandRun, command_environment, command_problem,
                                 likely_test_command, run_command)
from fakes import FakeModel

PYTHON = f'"{sys.executable}"'


@pytest.fixture
def folder():
    path = Path(tempfile.mkdtemp(prefix="agent_cmd_test_")).resolve()
    yield path
    shutil.rmtree(path, ignore_errors=True)


def script(folder: Path, name: str, code: str) -> str:
    (folder / name).write_text(code, encoding="utf-8")
    return f"{PYTHON} {name}"


# ---------------------------------------------------------------- the runner
def test_exit_code_output_and_working_folder(folder):
    command = script(folder, "s.py", "import os, sys\nprint(os.getcwd())\nprint('bad', file=sys.stderr)\nsys.exit(3)\n")
    result = run_command(command, folder)
    assert result.exit_code == 3
    assert str(folder) in result.output and "bad" in result.output


def test_long_output_keeps_the_end(folder):
    result = run_command(script(folder, "s.py", "print('x' * 500_000)\nprint('THE END')\n"), folder)
    assert result.output.startswith("[earlier output left out]") and result.output.endswith("THE END")
    assert len(result.output) < 7000


def test_time_limit_ends_the_whole_process_tree(folder):
    child = "import time, pathlib\ntime.sleep(4)\npathlib.Path('survived.txt').write_text('x')\n"
    (folder / "child.py").write_text(child, encoding="utf-8")
    parent = "import subprocess, sys\nsubprocess.run([sys.executable, 'child.py'])\n"
    result = run_command(script(folder, "parent.py", parent), folder, timeout=1.5)
    assert result.exit_code is None and result.seconds < 4
    time.sleep(4)
    assert not (folder / "survived.txt").exists()


def test_commands_get_no_keyboard_input(folder):
    result = run_command(script(folder, "s.py", "print(repr(input()))\n"), folder, timeout=20)
    assert result.exit_code != 0 and "EOFError" in result.output


def test_secrets_and_latch_settings_are_not_passed_on(folder, monkeypatch):
    for name in ("MY_API_KEY", "GITHUB_TOKEN", "DB_PASSWORD", "FLASK_SECRET_KEY", "AGENT_DB_PATH"):
        monkeypatch.setenv(name, "dummy")
    monkeypatch.setenv("ORDINARY_SETTING", "kept")
    env = command_environment(folder)
    assert env["ORDINARY_SETTING"] == "kept"
    assert not {"MY_API_KEY", "GITHUB_TOKEN", "DB_PASSWORD", "FLASK_SECRET_KEY", "AGENT_DB_PATH"} & set(env)


def test_the_project_virtual_environment_comes_first(folder):
    scripts = folder / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    scripts.mkdir(parents=True)
    assert command_environment(folder)["PATH"].startswith(str(scripts) + os.pathsep)


def test_command_checks_and_test_guess(folder):
    assert command_problem("pytest") is None
    assert command_problem("  ") and command_problem("a\nb") and command_problem("x" * 3000)
    assert likely_test_command(folder, ["tests/test_a.py"]) == "python -m pytest -q"
    (folder / "package.json").write_text('{"scripts": {"test": "jest"}}', encoding="utf-8")
    assert likely_test_command(folder, ["package.json"]) == "npm test"
    assert likely_test_command(folder, ["go.mod"]) == "go test ./..."
    assert likely_test_command(folder, ["main.py"]) is None


COLOURS = ("import sys, time\nout = sys.stdout\n"
           "out.write('\\x1b[32m1 passed\\x1b[0m \\x1b]0;title\\x07done\\n\\x1b[3'); out.flush()\n"
           "time.sleep(0.6)\n"
           "out.write('1mred\\x1b[0m [100%] a[0]\\n')\n")


def test_colour_codes_are_removed_from_output(folder):
    run = CommandRun(script(folder, "s.py", COLOURS), folder).start()
    shown = "".join(run.follow(wait=0.1))
    run.finished.wait(20)
    expected = "1 passed done\nred [100%] a[0]"
    assert run.result.output == expected and shown.strip() == expected


# ---------------------------------------------------------------- through the app
@pytest.fixture
def chat(folder, monkeypatch):
    client = app_module.app.test_client()
    headers = {"X-Session-ID": f"cmd-{uuid.uuid4()}"}
    client.post("/api/session/workspace", headers=headers, json={"path": str(folder)})
    monkeypatch.setattr(app_module, "commands_enabled", True)

    class Chat:
        def ask(self, *steps, prompt="go"):
            self.model = FakeModel(*steps)
            monkeypatch.setattr(app_module, "model_client", self.model)
            return client.post("/chat", headers=headers, json={"prompt": prompt}).get_json()

        def post(self, url, **body):
            return client.post(url, headers=headers, json=body)

    return Chat()


def marker_command(folder):
    return script(folder, "mark.py", "open('ran.txt', 'a').write('x')\nprint('tests passed')\n")


def test_a_command_runs_only_after_approval_and_only_once(chat, folder):
    command = marker_command(folder)
    data = chat.ask([("run_command", {"command": command})], "All good.")
    [pending] = data["mcp_calls"]
    assert pending["tool"] == "run_command" and pending["arguments"] == {"command": command}
    assert data["reason"] == "approval" and not (folder / "ran.txt").exists()

    url = f"/api/mcp/calls/{pending['id']}/decision"
    decided = chat.post(url, decision="approve").get_json()
    assert decided["call"]["status"] == "EXECUTED" and "tests passed" in decided["call"]["result"]
    assert chat.post(url, decision="approve").status_code == 400
    assert (folder / "ran.txt").read_text() == "x"

    resumed = chat.post("/chat", resume=True).get_json()
    assert resumed["response"] == "All good."
    assert "Exit code 0" in chat.model.calls[1][0][-1]["content"]


def test_a_rejected_command_never_runs(chat, folder):
    data = chat.ask([("run_command", {"command": marker_command(folder)})])
    decided = chat.post(f"/api/mcp/calls/{data['mcp_calls'][0]['id']}/decision", decision="reject")
    assert decided.get_json()["resume"] is False and not (folder / "ran.txt").exists()


def test_a_failing_command_goes_back_to_the_model(chat, folder):
    command = script(folder, "f.py", "raise SystemExit('2 tests failed')\n")
    data = chat.ask([("run_command", {"command": command})], "Fixing.")
    decided = chat.post(f"/api/mcp/calls/{data['mcp_calls'][0]['id']}/decision", decision="approve")
    assert decided.get_json()["call"]["status"] == "FAILED" and decided.get_json()["resume"] is True
    chat.post("/chat", resume=True)
    assert "2 tests failed" in chat.model.calls[1][0][-1]["content"]


def test_the_model_is_offered_commands_and_the_test_command(chat, folder):
    (folder / "test_app.py").write_text("def test_x():\n    pass\n", encoding="utf-8")
    chat.ask("ok")
    messages, tools = chat.model.calls[0]
    assert "run_command" in {t["function"]["name"] for t in tools}
    assert "python -m pytest -q" in messages[0]["content"]


def test_commands_can_be_turned_off(chat, folder, monkeypatch):
    data = chat.ask([("run_command", {"command": marker_command(folder)})])
    monkeypatch.setattr(app_module, "commands_enabled", False)
    decided = chat.post(f"/api/mcp/calls/{data['mcp_calls'][0]['id']}/decision", decision="approve")
    assert "turned off" in decided.get_json()["call"]["result"] and not (folder / "ran.txt").exists()

    data = chat.ask([("run_command", {"command": "echo hi"})], "ok")
    assert "run_command" not in {t["function"]["name"] for t in chat.model.calls[0][1]}
    assert data["mcp_calls"] == []


def test_the_benchmark_never_runs_commands(monkeypatch, folder):
    from evals.run import run_task
    from evals.tasks import Task

    command = marker_command(folder)
    monkeypatch.setattr(app_module, "commands_enabled", True)
    monkeypatch.setattr(app_module, "model_client", FakeModel([("run_command", {"command": command})]))
    task = Task("probe", ["run it"], lambda root, replies: True, {"mark.py": "open('ran.txt','w')\n"})
    record = run_task(task, app_module.app.test_client(), folder)
    assert record["tools"][0]["status"] == "pending"
    assert not list(folder.rglob("ran.txt"))
