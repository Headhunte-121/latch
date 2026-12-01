"""
The benchmark is only useful if its checks are right. Each task must pass with a
scripted model that does the job, and fail with one that does nothing.
"""
import shutil
import tempfile
from pathlib import Path

import pytest

import app as app_module
from evals.run import run_task
from evals.tasks import TASKS
from fakes import FakeModel

TASK = {t.name: t for t in TASKS}


def edit(path, old, new):
    return [("edit_file", {"path": path, "old_text": old, "new_text": new})]


# What a perfect model would do for each task. "{py}" is the number of .py files.
SOLUTIONS = {
    "find_setting": ["Orders over 750 ship free."],
    "long_file_value": ["It is 5,480."],
    "long_file_function": ["It adds 561."],
    "long_file_edit": [edit("shop/handlers.py", "def handler_150(value):\n    return value + 450",
                            "def handler_150(value):\n    return value + 1000"), "Done."],
    "fix_bug": [edit("shop/text.py", "message.lower()", "message.upper()"), "Fixed."],
    "edit_keeps_line_endings": [
        edit("shop/cart.py", 'item["price"] for', 'item["price"] * item["quantity"] for'), "Done."],
    "follow_up": ["shout", edit("shop/text.py", "def shout(message):\n",
                                'def shout(message):\n    """Capitals."""\n'), "Added."],
    "new_file": [[("write_file", {"path": "shop/discount.py",
                                  "content": "def apply_discount(a, p):\n    return a - a * p / 100\n"})],
                 "Created."],
    "mcp_tool": [[("project__workspace_stats", {})], "There are {py} Python files."],
    "rename_across_files": [
        edit("shop/cart.py",
             'def subtotal(items):\n    return sum(item["price"] for item in items)\n\n\n'
             "def total(items):\n    return subtotal(items)",
             'def items_total(items):\n    return sum(item["price"] for item in items)\n\n\n'
             "def total(items):\n    return items_total(items)"),
        edit("shop/report.py",
             'from shop.cart import subtotal\n\n\ndef summary(items):\n    return f"Subtotal: {subtotal(items)}"',
             'from shop.cart import items_total\n\n\ndef summary(items):\n    return f"Subtotal: {items_total(items)}"'),
        "Renamed."],
    "edit_method": [edit("shop/stack.py", "def peek(self):\n    return self.items[-1]",
                         "def peek(self):\n    if not self.items:\n        return None\n"
                         "    return self.items[-1]"), "Done."],
    "add_feature": [
        edit("shop/cart.py", "from shop.settings import TAX_RATE",
             "from shop.settings import FREE_SHIPPING_OVER, TAX_RATE\n\n\n"
             "def shipping_cost(amount):\n    return 0 if amount > FREE_SHIPPING_OVER else 50"),
        "Added."],
}


@pytest.fixture
def workdir():
    path = Path(tempfile.mkdtemp(prefix="agent_eval_test_")).resolve()
    yield path
    app_module.mcp_manager.close_all()  # release folders used by tool servers
    shutil.rmtree(path, ignore_errors=True)


def run(monkeypatch, workdir, task, script):
    monkeypatch.setattr(app_module, "model_client", FakeModel(*script))
    return run_task(task, app_module.app.test_client(), workdir)


def test_every_task_has_a_solution_here():
    assert set(SOLUTIONS) == set(TASK)


@pytest.mark.parametrize("name", sorted(TASK))
def test_task_passes_when_done_correctly(name, workdir, monkeypatch):
    probe = workdir / "probe"
    TASK[name].create_project(probe)
    count = len(list(probe.rglob("*.py")))
    script = [s.replace("{py}", str(count)) if isinstance(s, str) else s for s in SOLUTIONS[name]]
    record = run(monkeypatch, workdir, TASK[name], script)
    assert record["passed"], record
    assert not record["errors"] and not [t for t in record["tools"] if t["status"] == "error"]


@pytest.mark.parametrize("name", sorted(TASK))
def test_task_fails_when_nothing_is_done(name, workdir, monkeypatch):
    record = run(monkeypatch, workdir, TASK[name], ["I am not sure."] * len(TASK[name].prompts))
    assert not record["passed"]
