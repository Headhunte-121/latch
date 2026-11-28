"""
Token Budgeter and Trimming Policy for Context Assembly.
"""
from typing import Dict, Any


class TokenBudgeter:
    """
    Estimates token consumption and enforces hard ceilings via prioritized truncation.
    """

    def __init__(self, max_tokens: int = 4096, chars_per_token: float = 3.6):
        self.max_tokens = max_tokens
        self.chars_per_token = chars_per_token

    def estimate_tokens(self, text: str) -> int:
        """Heuristic token estimate based on character length."""
        if not text:
            return 0
        return max(1, int(len(text) / self.chars_per_token))

    def check_budget(self, layers: Dict[str, str]) -> Dict[str, Any]:
        """
        Evaluate token breakdown across layers L0-L5.
        Returns layer token counts, total, and whether budget was exceeded.
        """
        breakdown = {layer: self.estimate_tokens(content) for layer, content in layers.items()}
        total = sum(breakdown.values())
        return {
            "breakdown": breakdown,
            "total_tokens": total,
            "max_tokens": self.max_tokens,
            "within_budget": total <= self.max_tokens,
        }

    def trim_layers(self, layers: Dict[str, str]) -> Dict[str, str]:
        """
        Deterministic trimming policy:
        Never trim L0 (Stable Rules) or L1 (Tools).
        Trim L4 (References) first, then older parts of L5 (Evidence).
        """
        budget_info = self.check_budget(layers)
        if budget_info["within_budget"]:
            return layers

        trimmed = dict(layers)
        excess = budget_info["total_tokens"] - self.max_tokens
        excess_chars = int(excess * self.chars_per_token)

        # 1. Trim L4 (References) if present
        if "L4" in trimmed and trimmed["L4"]:
            l4_len = len(trimmed["L4"])
            if l4_len > excess_chars:
                trimmed["L4"] = trimmed["L4"][: l4_len - excess_chars] + "\n[... L4 trimmed to fit budget ...]"
                return trimmed
            else:
                excess_chars -= l4_len
                trimmed["L4"] = "[... L4 omitted to fit budget ...]"

        # 2. Trim L5 (Observations) from the beginning if still in excess
        if "L5" in trimmed and trimmed["L5"] and excess_chars > 0:
            l5_len = len(trimmed["L5"])
            if l5_len > excess_chars:
                trimmed["L5"] = "[... earlier observations trimmed ...]\n" + trimmed["L5"][excess_chars:]
            else:
                trimmed["L5"] = "[... observations heavily trimmed to fit budget ...]"

        return trimmed
