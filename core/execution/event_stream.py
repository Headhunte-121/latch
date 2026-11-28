"""
EventStream Architecture for Subsystem E.
Central nervous system connecting agent actions, observations, and UI updates.
"""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Dict, Any, Callable, List, Optional
import json

from core.storage.models import ExecutionEventModel
from core.storage.db import SessionLocal


@dataclass
class BaseEvent:
    event_type: str
    task_id: int
    payload: Dict[str, Any]
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()


class EventStream:
    """
    Pub/Sub event stream with durable SQLite persistence.
    """

    def __init__(self):
        self._subscribers: List[Callable[[BaseEvent], None]] = []

    def subscribe(self, callback: Callable[[BaseEvent], None]) -> None:
        """Register an event listener."""
        self._subscribers.append(callback)

    def publish(self, event: BaseEvent, persist: bool = True) -> None:
        """
        Publish an event to all subscribers and persist to SQLite.
        """
        # Notify in-memory listeners
        for sub in self._subscribers:
            try:
                sub(event)
            except Exception:
                pass

        # Persist to database
        if persist:
            db = SessionLocal()
            try:
                event_record = ExecutionEventModel(
                    task_id=event.task_id,
                    event_type=event.event_type,
                    payload=event.payload,
                )
                db.add(event_record)
                db.commit()
            except Exception:
                db.rollback()
            finally:
                db.close()
