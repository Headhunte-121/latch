"""edit_file also takes the argument names many models use."""
from core.agent.tools import _with_edit_names


def test_other_names_are_understood():
    given = {"path": "a.py", "old_string": "x", "new_string": "y"}
    assert _with_edit_names(given) == {"path": "a.py", "old_text": "x", "new_text": "y"}
    assert _with_edit_names({"old_str": "x", "new_str": ""}) == {"old_text": "x", "new_text": ""}


def test_the_proper_names_win():
    assert _with_edit_names({"old_text": "x", "old_string": "z"})["old_text"] == "x"
