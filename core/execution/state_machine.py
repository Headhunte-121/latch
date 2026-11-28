"""
Finite State Machine for Task Execution.
Enforces valid state transitions and lifecycle invariants.
"""
from typing import Dict, Set
from core.storage.models import TaskState, TaskModel


class InvalidStateTransitionError(ValueError):
    """Raised when an invalid state transition is attempted."""
    pass


VALID_TRANSITIONS: Dict[TaskState, Set[TaskState]] = {
    TaskState.QUEUED: {TaskState.PLANNING, TaskState.CANCELLED},
    TaskState.PLANNING: {TaskState.RUNNING, TaskState.FAILED, TaskState.CANCELLED},
    TaskState.RUNNING: {
        TaskState.WAITING_FOR_APPROVAL,
        TaskState.VERIFYING,
        TaskState.PAUSED,
        TaskState.FAILED,
        TaskState.CANCELLED,
    },
    TaskState.WAITING_FOR_APPROVAL: {TaskState.RUNNING, TaskState.CANCELLED, TaskState.FAILED},
    TaskState.VERIFYING: {TaskState.COMPLETED, TaskState.RUNNING, TaskState.FAILED, TaskState.CANCELLED},
    TaskState.PAUSED: {TaskState.RUNNING, TaskState.CANCELLED},
    # Terminal states
    TaskState.COMPLETED: set(),
    TaskState.FAILED: set(),
    TaskState.CANCELLED: set(),
}


class TaskStateMachine:
    """
    Validates and executes task state transitions.
    """

    @staticmethod
    def can_transition(from_state: TaskState, to_state: TaskState) -> bool:
        """Check if transition from from_state to to_state is permissible."""
        return to_state in VALID_TRANSITIONS.get(from_state, set())

    @staticmethod
    def transition(task: TaskModel, to_state: TaskState) -> TaskModel:
        """
        Transition task to to_state if valid, or raise InvalidStateTransitionError.
        """
        if not TaskStateMachine.can_transition(task.state, to_state):
            raise InvalidStateTransitionError(
                f"Illegal state transition from {task.state.value} to {to_state.value}"
            )
        task.state = to_state
        return task
