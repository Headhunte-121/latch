"""
Unit tests for Subsystem S: Durable State Store & Unified Models.
"""
import uuid
import pytest
from datetime import datetime, timezone
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.storage.models import (
    Base,
    SessionModel,
    TaskModel,
    TaskState,
    TaskStepModel,
    CheckpointModel,
    ContextManifestModel,
    ExecutionEventModel,
    FileProposal,
    init_db,
)


@pytest.fixture
def in_memory_db():
    engine = create_engine("sqlite:///:memory:")
    init_db(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def test_task_lifecycle_models(in_memory_db):
    """Test full task, step, checkpoint, and context manifest persistence."""
    sid = f"test-session-{uuid.uuid4().hex[:8]}"
    sess = SessionModel(session_id=sid, name="Test Session", workspace="/tmp/test")
    in_memory_db.add(sess)
    in_memory_db.commit()

    # Create Task
    task = TaskModel(
        session_id=sid,
        goal="Implement feature X",
        state=TaskState.QUEUED,
        max_steps=20,
        workspace="/tmp/test",
    )
    in_memory_db.add(task)
    in_memory_db.commit()
    assert task.id is not None
    assert task.state == TaskState.QUEUED
    assert task.current_step == 0

    # Transition state to PLANNING -> RUNNING
    task.state = TaskState.RUNNING
    task.current_step = 1

    # Create TaskStep
    step = TaskStepModel(
        task_id=task.id,
        step_index=1,
        name="read_file",
        step_type="ACTION",
        status="SUCCESS",
        planned_action={"tool": "read_file", "args": {"path": "main.py"}},
        tool_result={"content": "print('hello')"},
    )
    in_memory_db.add(step)
    in_memory_db.commit()

    # Create ContextManifest for this step
    manifest = ContextManifestModel(
        task_step_id=step.id,
        layers_summary={"L0": 120, "L1": 340, "L2": 50, "L5": 80},
        estimated_tokens=590,
        actual_tokens=602,
    )
    in_memory_db.add(manifest)

    # Save Checkpoint
    checkpoint = CheckpointModel(
        task_id=task.id,
        step_index=1,
        state_snapshot={"task_id": task.id, "step": 1, "status": "RUNNING"},
    )
    in_memory_db.add(checkpoint)

    # Save ExecutionEvent
    event = ExecutionEventModel(
        task_id=task.id,
        event_type="StepCompletedEvent",
        payload={"step": 1, "status": "SUCCESS"},
    )
    in_memory_db.add(event)
    in_memory_db.commit()

    # Query back and verify relations
    fetched_task = in_memory_db.query(TaskModel).filter_by(id=task.id).first()
    assert len(fetched_task.steps) == 1
    assert fetched_task.steps[0].planned_action["tool"] == "read_file"
    assert fetched_task.steps[0].manifest.estimated_tokens == 590
    assert len(fetched_task.checkpoints) == 1
    assert fetched_task.checkpoints[0].state_snapshot["step"] == 1
    assert len(fetched_task.events) == 1
    assert fetched_task.events[0].event_type == "StepCompletedEvent"


def test_file_proposal_binding(in_memory_db):
    """Verify file proposal binds to session, path, and content hash."""
    sid = f"test-sess-{uuid.uuid4().hex[:8]}"
    sess = SessionModel(session_id=sid, name="Test", workspace="/tmp/test")
    in_memory_db.add(sess)
    in_memory_db.commit()

    proposal = FileProposal(
        session_id=sid,
        workspace="/tmp/test",
        file_path="config.py",
        old_content="A = 1",
        new_content="A = 2",
        diff="--- a/config.py\n+++ b/config.py\n@@ -1 +1 @@\n-A = 1\n+A = 2",
        content_hash="mock-hash-123",
        status="PENDING",
    )
    in_memory_db.add(proposal)
    in_memory_db.commit()

    assert proposal.id is not None
    assert proposal.status == "PENDING"
    assert proposal.session.session_id == sid
