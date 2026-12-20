"""
Unified Database Models for the Local-First Agent Harness.
Implements Subsystem S: Durable State Store & System of Record.
"""

from datetime import datetime, timezone
import enum
from typing import Optional, Dict, Any

from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    JSON,
    Boolean,
    LargeBinary,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class SessionModel(Base):
    """Stores active sessions and their bound workspace directory."""
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), unique=True, nullable=False, index=True)
    name = Column(String(128), nullable=True)
    workspace = Column(Text, nullable=True)
    permission_mode = Column(String(16), nullable=True)  # "edits", "plan", or empty to ask
    task_list = Column(JSON, nullable=True)  # the agent's to-do list for this chat
    step_run = Column(JSON, nullable=True)   # a job being done step by step
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    tasks = relationship("TaskModel", back_populates="session", cascade="all, delete-orphan")
    proposals = relationship("FileProposal", back_populates="session", cascade="all, delete-orphan")
    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")


class TaskState(str, enum.Enum):
    """Finite State Machine states for task execution."""
    QUEUED = "QUEUED"
    PLANNING = "PLANNING"
    RUNNING = "RUNNING"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    VERIFYING = "VERIFYING"
    PAUSED = "PAUSED"
    FAILED = "FAILED"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


class TaskModel(Base):
    """Durable task entity representing an autonomous goal."""
    __tablename__ = "tasks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("sessions.session_id"), nullable=True, index=True)
    goal = Column(Text, nullable=False)
    state = Column(SAEnum(TaskState), default=TaskState.QUEUED, nullable=False, index=True)
    current_step = Column(Integer, default=0, nullable=False)
    max_steps = Column(Integer, default=30, nullable=False)
    workspace = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    session = relationship("SessionModel", back_populates="tasks")
    steps = relationship("TaskStepModel", back_populates="task", cascade="all, delete-orphan", order_by="TaskStepModel.step_index")
    checkpoints = relationship("CheckpointModel", back_populates="task", cascade="all, delete-orphan", order_by="CheckpointModel.step_index")
    events = relationship("ExecutionEventModel", back_populates="task", cascade="all, delete-orphan")
    approvals = relationship("Approval", back_populates="task", cascade="all, delete-orphan")


# Backward compatibility alias
Task = TaskModel


class TaskStepModel(Base):
    """Individual step executed during a task."""
    __tablename__ = "task_steps"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(Integer, ForeignKey("tasks.id"), nullable=False, index=True)
    step_index = Column(Integer, default=0, nullable=False)
    name = Column(String(128), nullable=False)
    step_type = Column(String(64), default="ACTION", nullable=False)  # PLAN, ACTION, REASON, VERIFY
    status = Column(String(32), default="PENDING", nullable=False)    # PENDING, RUNNING, SUCCESS, FAILED
    payload = Column(JSON, nullable=True)                             # Input/output data
    planned_action = Column(JSON, nullable=True)                      # Proposed tool call
    tool_result = Column(JSON, nullable=True)                         # Executed tool result
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    task = relationship("TaskModel", back_populates="steps")
    manifest = relationship("ContextManifestModel", back_populates="step", uselist=False, cascade="all, delete-orphan")


# Backward compatibility alias
TaskStep = TaskStepModel


class FileProposal(Base):
    """
    Stores approval-gated file modification proposals.
    Bound strictly to session_id, workspace, target file path, and exact content hash.
    """
    __tablename__ = "file_proposals"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("sessions.session_id"), nullable=False, index=True)
    task_step_id = Column(Integer, ForeignKey("task_steps.id"), nullable=True)
    workspace = Column(Text, nullable=False)
    file_path = Column(Text, nullable=False)
    old_content = Column(Text, nullable=False)
    new_content = Column(Text, nullable=False)
    diff = Column(Text, nullable=False)
    content_hash = Column(String(64), nullable=False)
    existed = Column(Boolean, nullable=True)  # whether the file existed before; used by undo
    action = Column(String(16), nullable=True)  # "delete" or "rename"; empty means a write
    new_path = Column(Text, nullable=True)      # where a rename takes the file
    old_bytes = Column(LargeBinary, nullable=True)  # a deleted or renamed file, exactly
    status = Column(String(32), default="PENDING", nullable=False)  # PENDING, APPROVED, REJECTED, STALE, UNDONE
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    decided_at = Column(DateTime, nullable=True)
    error_message = Column(Text, nullable=True)

    session = relationship("SessionModel", back_populates="proposals")


class McpCallModel(Base):
    """
    Every MCP tool call the model asked for: the approval queue and the audit log.
    The approved call is exactly the stored server, tool and arguments.
    """
    __tablename__ = "mcp_calls"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("sessions.session_id"), nullable=False, index=True)
    turn_id = Column(String(36), nullable=False, index=True)  # calls from one model reply
    workspace = Column(Text, nullable=True)
    tool = Column(String(192), nullable=False)               # "<server>__<tool>"
    arguments = Column(JSON, nullable=False)
    request_prompt = Column(Text, nullable=False)            # context used to resume the model
    status = Column(String(32), default="PENDING", nullable=False)  # PENDING, RUNNING, EXECUTED, FAILED, STOPPED, REJECTED
    result = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    decided_at = Column(DateTime, nullable=True)


class CheckpointModel(Base):
    """Durable state snapshot saved after each completed step for crash recovery."""
    __tablename__ = "checkpoints"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(Integer, ForeignKey("tasks.id"), nullable=False, index=True)
    step_index = Column(Integer, nullable=False)
    state_snapshot = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    task = relationship("TaskModel", back_populates="checkpoints")


# Backward compatibility alias
Checkpoint = CheckpointModel


class ContextManifestModel(Base):
    """Audit log of compiled L0-L5 context layers and token metrics per model call."""
    __tablename__ = "context_manifests"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_step_id = Column(Integer, ForeignKey("task_steps.id"), nullable=True, index=True)
    layers_summary = Column(JSON, nullable=False)
    estimated_tokens = Column(Integer, default=0, nullable=False)
    actual_tokens = Column(Integer, default=0, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    step = relationship("TaskStepModel", back_populates="manifest")


# Backward compatibility alias
ContextManifest = ContextManifestModel


class ExecutionEventModel(Base):
    """Pub/sub EventStream event journal entry."""
    __tablename__ = "execution_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(Integer, ForeignKey("tasks.id"), nullable=False, index=True)
    event_type = Column(String(64), nullable=False)
    payload = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    task = relationship("TaskModel", back_populates="events")


class ChatMessage(Base):
    """Session-isolated conversation history."""
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("sessions.session_id"), nullable=False, index=True)
    role = Column(String(32), nullable=False)
    content = Column(Text, nullable=False)
    metadata_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    session = relationship("SessionModel", back_populates="messages")


class PermissionRule(Base):
    """Something the user always allows in one project folder."""
    __tablename__ = "permission_rules"

    id = Column(Integer, primary_key=True, autoincrement=True)
    workspace = Column(Text, nullable=False, index=True)
    kind = Column(String(16), nullable=False)    # "command" or "tool"
    value = Column(Text, nullable=False)         # the exact command, or the tool's name
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class QueuedMessage(Base):
    """A message sent while the agent was working, until the agent takes it."""
    __tablename__ = "queued_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("sessions.session_id"), nullable=False, index=True)
    content = Column(Text, nullable=False)
    images = Column(JSON, nullable=True)  # references to attached images
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class ImageAttachment(Base):
    """An image attached to a chat's message."""
    __tablename__ = "image_attachments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("sessions.session_id"), nullable=False, index=True)
    name = Column(String(128), nullable=False)
    media_type = Column(String(32), nullable=False)
    data = Column(LargeBinary, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class Approval(Base):
    """Legacy approval tracking model."""
    __tablename__ = "approvals"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(Integer, ForeignKey("tasks.id"), nullable=False)
    step_id = Column(Integer, ForeignKey("task_steps.id"), nullable=False)
    approved = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    responded_at = Column(DateTime, nullable=True)

    task = relationship("TaskModel", back_populates="approvals")
    step = relationship("TaskStepModel")


def init_db(engine):
    """Create all schema tables on engine and migrate any new columns."""
    Base.metadata.create_all(bind=engine)

    # Safe SQLite column migrations for existing databases
    with engine.connect() as conn:
        # Migrate sessions
        try:
            res = conn.exec_driver_sql("PRAGMA table_info(sessions)")
            cols = {row[1] for row in res.fetchall()}
            if cols and "permission_mode" not in cols:
                conn.exec_driver_sql("ALTER TABLE sessions ADD COLUMN permission_mode VARCHAR(16)")
                conn.commit()
            if cols and "task_list" not in cols:
                conn.exec_driver_sql("ALTER TABLE sessions ADD COLUMN task_list JSON")
                conn.commit()
            if cols and "step_run" not in cols:
                conn.exec_driver_sql("ALTER TABLE sessions ADD COLUMN step_run JSON")
                conn.commit()
        except Exception:
            pass

        # Migrate queued_messages
        try:
            res = conn.exec_driver_sql("PRAGMA table_info(queued_messages)")
            cols = {row[1] for row in res.fetchall()}
            if cols and "images" not in cols:
                conn.exec_driver_sql("ALTER TABLE queued_messages ADD COLUMN images JSON")
                conn.commit()
        except Exception:
            pass

        # Migrate file_proposals
        try:
            res = conn.exec_driver_sql("PRAGMA table_info(file_proposals)")
            cols = {row[1] for row in res.fetchall()}
            if cols and "task_step_id" not in cols:
                conn.exec_driver_sql("ALTER TABLE file_proposals ADD COLUMN task_step_id INTEGER")
                conn.commit()
            if cols and "existed" not in cols:
                conn.exec_driver_sql("ALTER TABLE file_proposals ADD COLUMN existed BOOLEAN")
                conn.commit()
            for column, kind in (("action", "VARCHAR(16)"), ("new_path", "TEXT"),
                                 ("old_bytes", "BLOB")):
                if cols and column not in cols:
                    conn.exec_driver_sql(
                        f"ALTER TABLE file_proposals ADD COLUMN {column} {kind}")
                    conn.commit()
        except Exception:
            pass

        # Migrate tasks
        try:
            res = conn.exec_driver_sql("PRAGMA table_info(tasks)")
            cols = {row[1] for row in res.fetchall()}
            if cols:
                if "session_id" not in cols:
                    conn.exec_driver_sql("ALTER TABLE tasks ADD COLUMN session_id VARCHAR(64)")
                if "current_step" not in cols:
                    conn.exec_driver_sql("ALTER TABLE tasks ADD COLUMN current_step INTEGER DEFAULT 0")
                if "max_steps" not in cols:
                    conn.exec_driver_sql("ALTER TABLE tasks ADD COLUMN max_steps INTEGER DEFAULT 30")
                conn.commit()
        except Exception:
            pass

        # Migrate task_steps
        try:
            res = conn.exec_driver_sql("PRAGMA table_info(task_steps)")
            cols = {row[1] for row in res.fetchall()}
            if cols:
                if "step_index" not in cols:
                    conn.exec_driver_sql("ALTER TABLE task_steps ADD COLUMN step_index INTEGER DEFAULT 0")
                if "step_type" not in cols:
                    conn.exec_driver_sql("ALTER TABLE task_steps ADD COLUMN step_type VARCHAR(64) DEFAULT 'ACTION'")
                if "planned_action" not in cols:
                    conn.exec_driver_sql("ALTER TABLE task_steps ADD COLUMN planned_action JSON")
                if "tool_result" not in cols:
                    conn.exec_driver_sql("ALTER TABLE task_steps ADD COLUMN tool_result JSON")
                if "started_at" not in cols:
                    conn.exec_driver_sql("ALTER TABLE task_steps ADD COLUMN started_at DATETIME")
                if "completed_at" not in cols:
                    conn.exec_driver_sql("ALTER TABLE task_steps ADD COLUMN completed_at DATETIME")
                conn.commit()
        except Exception:
            pass
