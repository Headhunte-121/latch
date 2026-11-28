"""
Subsystem E Loop Breaker & Anti-Repetition Guardrails.
Prevents agents from getting stuck in infinite repeating tool calls.
"""
import json
from typing import List, Dict, Any, Optional


class LoopDetectedError(RuntimeError):
    """Raised when an execution loop is detected."""
    pass


class LoopBreaker:
    """
    Monitors recent tool invocations and detects cycles or repeated actions.
    """

    def __init__(self, max_repeats: int = 3, max_steps: int = 30):
        self.max_repeats = max_repeats
        self.max_steps = max_steps
        self.action_history: List[str] = []

    def record_action(self, tool_name: str, args: Dict[str, Any], current_step: int) -> None:
        """
        Record an action signature and verify invariants.
        Raises LoopDetectedError if repetition or step limit is violated.
        """
        if current_step >= self.max_steps:
            raise LoopDetectedError(f"Task reached maximum allowed step budget ({self.max_steps} steps).")

        # Create canonical representation of action
        signature = f"{tool_name}:{json.dumps(args, sort_keys=True)}"
        self.action_history.append(signature)

        # Check consecutive identical actions
        if len(self.action_history) >= self.max_repeats:
            last_n = self.action_history[-self.max_repeats:]
            if len(set(last_n)) == 1:
                raise LoopDetectedError(
                    f"Repetitive execution loop detected: '{tool_name}' was invoked with identical "
                    f"arguments {self.max_repeats} consecutive times."
                )

    def reset(self) -> None:
        """Clear action history."""
        self.action_history.clear()
