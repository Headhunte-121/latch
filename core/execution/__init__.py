"""
Subsystem E: Execution Engine & EventStream.
Coordinates the finite state machine, EventStream pub/sub, loop breaking, and worker loop.
"""

from .event_stream import EventStream, BaseEvent
from .loop_breaker import LoopBreaker, LoopDetectedError
from .state_machine import TaskStateMachine, InvalidStateTransitionError
from .worker import TaskWorker

__all__ = [
    "EventStream",
    "BaseEvent",
    "LoopBreaker",
    "LoopDetectedError",
    "TaskStateMachine",
    "InvalidStateTransitionError",
    "TaskWorker",
]
