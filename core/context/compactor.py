"""
Observation Compactor & Masking Engine.
Prevents context window saturation by condensing historical tool outputs.
"""
from typing import List, Dict, Any


class ObservationCompactor:
    """
    Masks historical observations older than recent_window steps.
    Keeps recent observations in full fidelity while summarizing old ones.
    """

    def __init__(self, recent_window: int = 2, max_observation_chars: int = 1500):
        self.recent_window = recent_window
        self.max_observation_chars = max_observation_chars

    def compact_steps(self, steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Takes a list of step dictionaries (with 'step_index', 'tool', 'args', 'result')
        and returns a compacted version.
        """
        if not steps:
            return []

        total = len(steps)
        compacted = []

        for idx, step in enumerate(steps):
            is_recent = (total - idx) <= self.recent_window
            tool_name = step.get("tool", "unknown")
            args = step.get("args", {})
            raw_result = str(step.get("result", ""))

            if is_recent:
                # Truncate if individual observation is gigantic
                if len(raw_result) > self.max_observation_chars:
                    truncated = (
                        raw_result[: self.max_observation_chars]
                        + f"\n[... truncated {len(raw_result) - self.max_observation_chars} chars ...]"
                    )
                else:
                    truncated = raw_result

                compacted.append({
                    "step_index": step.get("step_index", idx + 1),
                    "tool": tool_name,
                    "args": args,
                    "result": truncated,
                    "masked": False,
                })
            else:
                # Mask old observation into a 1-line summary
                line_count = len(raw_result.splitlines())
                char_count = len(raw_result)
                summary = f"[Observation masked: {tool_name} returned {line_count} lines ({char_count} chars)]"
                compacted.append({
                    "step_index": step.get("step_index", idx + 1),
                    "tool": tool_name,
                    "args": args,
                    "result": summary,
                    "masked": True,
                })

        return compacted
