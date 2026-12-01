"""
Coding tasks used to measure how well Latch works with a real model.

Each task starts from the same small project, sends one or more messages, and then
checks the files and replies. Checks read the code; they never execute it.
Every check is itself tested with a scripted model in tests/test_evals.py.
"""
import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List

BASE_FILES = {
    "README.md": "# Shop\nA tiny order calculator.\n",
    "shop/__init__.py": "",
    "shop/settings.py": '"""Settings."""\n\nTAX_RATE = 0.18\nCURRENCY = "INR"\nFREE_SHIPPING_OVER = 750\n',
    # Windows line endings on purpose: edits must keep them.
    "shop/cart.py": (
        "from shop.settings import TAX_RATE\r\n\r\n\r\n"
        "def subtotal(items):\r\n"
        '    return sum(item["price"] for item in items)\r\n\r\n\r\n'
        "def total(items):\r\n"
        "    return subtotal(items) * (1 + TAX_RATE)\r\n"),
    "shop/report.py": (
        "from shop.cart import subtotal\n\n\n"
        "def summary(items):\n"
        '    return f"Subtotal: {subtotal(items)}"\n'),
    "shop/text.py": "def shout(message):\n    return message.upper()\n",
    "shop/stack.py": (
        "class Stack:\n"
        "    def __init__(self):\n"
        "        self.items = []\n\n"
        "    def push(self, item):\n"
        "        self.items.append(item)\n\n"
        "    def peek(self):\n"
        "        return self.items[-1]\n"),
}

CODES = "CODES = {\n" + "".join(f'    "item_{i}": {1000 + i * 7},\n' for i in range(1, 700)) + "}\n"
HANDLERS = "".join(f"def handler_{i}(value):\n    return value + {i * 3}\n\n" for i in range(1, 220))


@dataclass
class Task:
    name: str
    prompts: List[str]
    check: Callable[[Path, List[str]], bool]
    files: Dict[str, str] = field(default_factory=dict)  # added to or replacing BASE_FILES

    def create_project(self, root: Path) -> None:
        for name, text in {**BASE_FILES, **self.files}.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))


# ------------------------------------------------------------------ helpers for checks
def source(root: Path, name: str) -> str:
    return (root / name).read_text(encoding="utf-8")


def functions(root: Path, name: str) -> Dict[str, ast.FunctionDef]:
    """Functions and methods in a file; empty if it is missing or broken."""
    try:
        tree = ast.parse(source(root, name))
    except (OSError, SyntaxError, ValueError):
        return {}
    return {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}


def identifiers(root: Path, name: str) -> set:
    """Every identifier used in a Python file; None-like marker if it is broken."""
    try:
        tree = ast.parse(source(root, name))
    except (OSError, SyntaxError, ValueError):
        return {"<broken file>"}
    found = set()
    for node in ast.walk(tree):
        for attribute in ("id", "name", "attr", "asname"):
            value = getattr(node, attribute, None)
            if isinstance(value, str):
                found.add(value)
    return found


def last_reply(replies: List[str]) -> str:
    return replies[-1].replace(",", "") if replies else ""


def says(text: str) -> Callable[[Path, List[str]], bool]:
    return lambda root, replies: text in last_reply(replies)


# ------------------------------------------------------------------ checks
def _fixed_bug(root, replies):
    return "message.upper()" in source(root, "shop/text.py")


def _quantity_with_crlf(root, replies):
    raw = (root / "shop/cart.py").read_bytes()
    found = functions(root, "shop/cart.py")
    return ({"subtotal", "total"} <= set(found)
            and "quantity" in ast.dump(found["subtotal"])
            and raw.count(b"\r\n") == raw.count(b"\n"))


def _docstring(root, replies):
    found = functions(root, "shop/text.py")
    return "shout" in found and ast.get_docstring(found["shout"]) is not None


def _discount(root, replies):
    return "apply_discount" in functions(root, "shop/discount.py")


def _stats(root, replies):
    return str(len(list(root.rglob("*.py")))) in last_reply(replies)


def _edited_handler(root, replies):
    text = source(root, "shop/handlers.py")
    return ("def handler_150(value):\n    return value + 1000\n" in text
            and "def handler_149(value):\n    return value + 447\n" in text
            and len(functions(root, "shop/handlers.py")) == 219)


def _renamed(root, replies):
    cart = identifiers(root, "shop/cart.py")
    report = identifiers(root, "shop/report.py")
    return ("items_total" in functions(root, "shop/cart.py")
            and "items_total" in report
            and not {"subtotal", "<broken file>"} & (cart | report))


def _safe_peek(root, replies):
    found = functions(root, "shop/stack.py")
    if not {"__init__", "push", "peek"} <= set(found):
        return False
    body = ast.dump(found["peek"])
    return ("If(" in body or "IfExp(" in body or "BoolOp(" in body) and "items" in body


def _shipping(root, replies):
    found = functions(root, "shop/cart.py")
    if not {"subtotal", "total", "shipping_cost"} <= set(found):
        return False
    body = ast.dump(found["shipping_cost"])
    return ("FREE_SHIPPING_OVER" in identifiers(root, "shop/cart.py")
            and "FREE_SHIPPING_OVER" in body and "value=50" in body)


TASKS = [
    Task("find_setting",
         ["What amount do orders need to be over to get free shipping?"], says("750")),
    Task("long_file_value",
         ["In shop/codes.py, what is the number for item_640?"], says("5480"),
         {"shop/codes.py": CODES}),
    Task("long_file_function",
         ["What number does handler_187 in shop/handlers.py add to its value?"], says("561"),
         {"shop/handlers.py": HANDLERS}),
    Task("long_file_edit",
         ["In shop/handlers.py, change handler_150 so that it adds 1000 instead."], _edited_handler,
         {"shop/handlers.py": HANDLERS}),
    Task("fix_bug",
         ["shout() in shop/text.py should return the message in capitals but it doesn't. Fix it."],
         _fixed_bug, {"shop/text.py": "def shout(message):\n    return message.lower()\n"}),
    Task("edit_keeps_line_endings",
         ["In shop/cart.py, make subtotal() multiply each item's price by its quantity "
          "(item['quantity'])."], _quantity_with_crlf),
    Task("follow_up",
         ["Which function is in shop/text.py? Just name it.",
          "Add a one-line docstring to that function."], _docstring),
    Task("new_file",
         ["Create a new file shop/discount.py with a function apply_discount(amount, percent) "
          "that returns the amount after taking off that percentage."], _discount),
    Task("mcp_tool",
         ["Use the project statistics tool: how many .py files are in this project?"], _stats),
    Task("rename_across_files",
         ["Rename the function subtotal to items_total everywhere it is defined or used in this "
          "project."], _renamed),
    Task("edit_method",
         ["Make Stack.peek in shop/stack.py return None when the stack is empty."], _safe_peek),
    Task("add_feature",
         ["Add a function shipping_cost(amount) to shop/cart.py: it returns 0 when amount is over "
          "the FREE_SHIPPING_OVER setting, otherwise 50."], _shipping),
]
