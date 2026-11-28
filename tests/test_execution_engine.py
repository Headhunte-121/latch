"""
Unit tests for Subsystem E: Execution Engine & State Machine.
"""
import pytest
from core.storage.models import TaskModel, TaskState, CheckpointModel
from core.storage.db import SessionLocal
from core.execution.state_machine import TaskStateMachine, InvalidStateTransitionError
from core.execution.loop_breaker import LoopBreaker, LoopDetectedError
from core.execution.event_stream import EventStream, BaseEvent
from core.execution.worker import TaskWorker


def test_state_machine_valid_transitions():
    """Verify standard task lifecycle progression."""
    task = TaskModel(goal="Test goal", state=TaskState.QUEUED)
    assert task.state == TaskState.QUEUED

    TaskStateMachine.transition(task, TaskState.PLANNING)
    assert task.state == TaskState.PLANNING

    TaskStateMachine.transition(task, TaskState.RUNNING)
    assert task.state == TaskState.RUNNING

    TaskStateMachine.transition(task, TaskState.WAITING_FOR_APPROVAL)
    assert task.state == TaskState.WAITING_FOR_APPROVAL

    TaskStateMachine.transition(task, TaskState.RUNNING)
    assert task.state == TaskState.RUNNING

    TaskStateMachine.transition(task, TaskState.VERIFYING)
    assert task.state == TaskState.VERIFYING

    TaskStateMachine.transition(task, TaskState.COMPLETED)
    assert task.state == TaskState.COMPLETED


def test_state_machine_illegal_transition():
    """Verify illegal transitions are prevented by state machine."""
    task = TaskModel(goal="Test goal", state=TaskState.COMPLETED)
    # Terminal state cannot transition to RUNNING
    with pytest.raises(InvalidStateTransitionError):
        TaskStateMachine.transition(task, TaskState.RUNNING)


def test_loop_breaker_detects_repeating_tool():
    """Verify anti-looping guardrail fires on repetitive actions."""
    breaker = LoopBreaker(max_repeats=3, max_steps=10)

    # Calling same tool with same args 2 times is allowed
    breaker.record_action("read_file", {"path": "a.py"}, current_step=1)
    breaker.record_action("read_file", {"path": "a.py"}, current_step=2)

    # 3rd identical call must raise LoopDetectedError
    with pytest.raises(LoopDetectedError):
        breaker.record_action("read_file", {"path": "a.py"}, current_step=3)


def test_loop_breaker_max_step_budget():
    """Verify step budget ceiling enforcement."""
    breaker = LoopBreaker(max_repeats=3, max_steps=5)
    with pytest.raises(LoopDetectedError):
        breaker.record_action("read_file", {"path": "a.py"}, current_step=5)


def test_event_stream_pub_sub():
    """Verify EventStream notifies subscribers."""
    stream = EventStream()
    received = []
    stream.subscribe(lambda evt: received.append(evt.event_type))

    stream.publish(BaseEvent(event_type="TestEvent", task_id=1, payload={"msg": "hello"}), persist=False)
    assert len(received) == 1
    assert received[0] == "TestEvent"


def test_worker_crash_recovery():
    """Verify worker recovers tasks left in transient RUNNING state."""
    db = SessionLocal()
    task = TaskModel(goal="Interrupted task", state=TaskState.RUNNING)
    db.add(task)
    db.commit()
    task_id = task.id
    db.close()

    worker = TaskWorker()
    recovered = worker.recover_interrupted_tasks()
    assert recovered >= 1

    db = SessionLocal()
    t = db.query(TaskModel).filter_by(id=task_id).first()
    assert t.state == TaskState.QUEUED
    db.close()
