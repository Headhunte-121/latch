"""
Unified diff generation and cryptographic SHA-256 hash binding.
"""
import difflib
import hashlib


def compute_content_hash(content: str) -> str:
    """Compute SHA-256 hash of a string."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def generate_diff(rel_path: str, old_content: str, new_content: str) -> str:
    """Generate a clean unified diff string between old and new file content."""
    old_lines = old_content.splitlines(keepends=True)
    new_lines = new_content.splitlines(keepends=True)
    clean_path = rel_path.replace("\\", "/")

    diff_lines = list(difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=f"a/{clean_path}",
        tofile=f"b/{clean_path}",
        lineterm="\n"
    ))
    return "".join(diff_lines) if diff_lines else "No differences detected."
