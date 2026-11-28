"""
Subsystem T Poka-Yoke Middleware:
- Mistake-proofing guards
- Output truncation and pagination
- Pre-commit syntax validation
"""
import ast
from typing import Tuple, Optional, Dict, Any, List


def check_python_syntax(code: str, filename: str = "<unknown>") -> Tuple[bool, Optional[str]]:
    """
    Validate that code is syntactically correct Python.
    Returns (is_valid, error_message).
    """
    if not filename.endswith(".py"):
        return True, None
    try:
        ast.parse(code, filename=filename)
        return True, None
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}, col {exc.offset}: {exc.msg}"


class PokaYokeLimiter:
    """
    Enforces output limits to prevent context window saturation.
    Cuts outputs cleanly and adds pagination metadata.
    """
    def __init__(self, max_lines: int = 100, max_bytes: int = 8192):
        self.max_lines = max_lines
        self.max_bytes = max_bytes

    def paginate_lines(self, lines: List[str], offset: int = 0) -> Dict[str, Any]:
        """Paginate a list of lines with next offset."""
        total = len(lines)
        slice_lines = lines[offset: offset + self.max_lines]
        has_more = (offset + len(slice_lines)) < total
        next_offset = offset + len(slice_lines) if has_more else None

        return {
            "lines": slice_lines,
            "offset": offset,
            "total_lines": total,
            "has_more": has_more,
            "next_offset": next_offset,
        }

    def limit_text(self, text: str) -> str:
        """Truncate text to max_bytes with informative indicator."""
        encoded = text.encode("utf-8")
        if len(encoded) <= self.max_bytes:
            return text
        truncated = encoded[:self.max_bytes].decode("utf-8", errors="ignore")
        return f"{truncated}\n\n[... Truncated: output exceeded {self.max_bytes} bytes. Use pagination or filters ...]"
