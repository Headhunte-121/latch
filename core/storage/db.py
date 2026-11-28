import os
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, scoped_session

# Locate the project root
BASE_DIR = Path(__file__).resolve().parent.parent.parent
STATE_DIR = BASE_DIR / "state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
# AGENT_DB_PATH lets tests (and experiments) use a throwaway database.
DB_PATH = Path(os.environ.get("AGENT_DB_PATH") or STATE_DIR / "agent.db")

engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False},
)
SessionLocal = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))


def get_db():
    """Dependency helper to get a DB session.
    Caller should close the session when done.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
