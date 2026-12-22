import os
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import pytest

# Add project root to sys.path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# Tests must never touch state/agent.db. This has to run before any project import.
_TEST_DB_DIR = tempfile.mkdtemp(prefix="agent_test_db_")
os.environ["AGENT_DB_PATH"] = str(Path(_TEST_DB_DIR) / "test.db")


# Tests must never use the real API keys or provider choice of this computer.
for _name in [n for n in os.environ if n.endswith("_API_KEY") or n.startswith("LATCH_")]:
    del os.environ[_name]


def pytest_configure(config):
    config.addinivalue_line("markers", "access_code: keep the app's per-launch access code on")


@pytest.fixture(autouse=True)
def no_access_code(request):
    """
    Tests call the app inside this process, so the access code is off unless tested.
    Not done with monkeypatch: some tests call monkeypatch.undo().
    """
    import app as app_module
    kept = app_module.LAUNCH_TOKEN
    app_module.NAME_CHATS = False  # a scripted model has no line for it
    if not request.node.get_closest_marker("access_code"):
        app_module.LAUNCH_TOKEN = None
    yield
    app_module.LAUNCH_TOKEN = kept
    from core.agent.coding_loop.transport import forget_gates
    forget_gates()


@pytest.fixture(autouse=True)
def no_real_browser(monkeypatch):
    """A test browser that happens to be running is never used by tests."""
    import app as app_module
    monkeypatch.setattr(app_module, "browser_access", None)


@pytest.fixture(autouse=True)
def no_real_web(monkeypatch):
    """Web pages are never looked up or fetched from the internet."""
    from core.web import transport

    def refuse(host, port):
        raise AssertionError(f"a test tried to reach {host}")

    monkeypatch.setattr(transport, "resolve", refuse)


@pytest.fixture(autouse=True)
def no_real_providers(monkeypatch):
    """Cloud clients may only reach the fake provider on this computer."""
    from core.inference import base

    real_open = base._opener.open

    def local_only(request, *args, **kwargs):
        assert urlsplit(request.full_url).hostname in ("127.0.0.1", "localhost"), request.full_url
        return real_open(request, *args, **kwargs)

    monkeypatch.setattr(base._opener, "open", local_only)


def pytest_sessionfinish(session, exitstatus):
    db_module = sys.modules.get("core.storage.db")
    if db_module:
        db_module.engine.dispose()  # release the SQLite file handle (needed on Windows)
    shutil.rmtree(_TEST_DB_DIR, ignore_errors=True)


@pytest.fixture(autouse=True)
def no_real_loop_history(tmp_path_factory):
    """Tests never read or rewrite the saved runs of this computer."""
    import app as app_module
    kept = (app_module._loop_state_file, app_module._loop_legacy_file, app_module._loop_loaded,
            dict(app_module._loop_runs))
    folder = tmp_path_factory.mktemp("loop_state")
    app_module._loop_state_file, app_module._loop_legacy_file = folder / "loop_runs.json", folder / "last.json"
    app_module._loop_loaded = False
    app_module._loop_runs.clear()
    yield
    app_module._loop_state_file, app_module._loop_legacy_file, app_module._loop_loaded = kept[:3]
    app_module._loop_runs.clear()
    app_module._loop_runs.update(kept[3])
