"""State files survive another program holding them for a moment."""
import os
import time

import pytest

from core import saving


def test_a_file_that_is_busy_is_tried_again(tmp_path, monkeypatch):
    real, tries = os.replace, []

    def busy(a, b):
        tries.append(1)
        if len(tries) < 4:
            raise PermissionError("in use")
        real(a, b)

    monkeypatch.setattr(saving.os, "replace", busy)
    monkeypatch.setattr(saving.time, "sleep", lambda s: None)
    saving.write_text(tmp_path / "a" / "x.json", '{"a": 1}')
    assert (tmp_path / "a" / "x.json").read_text(encoding="utf-8") == '{"a": 1}' and len(tries) == 4
    monkeypatch.setattr(saving.os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError("in use")))
    with pytest.raises(OSError):
        saving.put_in_place(tmp_path / "gone.tmp", tmp_path / "x", sleep=lambda s: None)
    assert not list(tmp_path.rglob("*.tmp"))


def test_only_old_leftovers_are_removed(tmp_path):
    old, new = tmp_path / "old.tmp", tmp_path / "new.tmp"
    old.write_text("x"), new.write_text("x")
    os.utime(old, (time.time() - 600,) * 2)
    assert saving.sweep(tmp_path) == 1 and new.exists() and not old.exists()
