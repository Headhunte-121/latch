import os
import subprocess
import sys
from pathlib import Path
import pytest

from config import HOST, PORT

def test_default_host_and_port():
    """Verify default server binding parameters."""
    assert HOST == "127.0.0.1"
    assert PORT == 8080

def test_cli_argument_overrides():
    """Verify that app.py accepts --host and --port CLI flags."""
    app_path = Path(__file__).parent.parent / "app.py"
    res = subprocess.run(
        [sys.executable, str(app_path), "--help"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "--host HOST" in res.stdout
    assert "--port PORT" in res.stdout
    assert "default: 127.0.0.1" in res.stdout
    assert "default: 8080" in res.stdout
