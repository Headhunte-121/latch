import os
import shutil
import sys
import tempfile
from pathlib import Path

# Add project root to sys.path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# Tests must never touch state/agent.db. This has to run before any project import.
_TEST_DB_DIR = tempfile.mkdtemp(prefix="agent_test_db_")
os.environ["AGENT_DB_PATH"] = str(Path(_TEST_DB_DIR) / "test.db")


def pytest_sessionfinish(session, exitstatus):
    db_module = sys.modules.get("core.storage.db")
    if db_module:
        db_module.engine.dispose()  # release the SQLite file handle (needed on Windows)
    shutil.rmtree(_TEST_DB_DIR, ignore_errors=True)
