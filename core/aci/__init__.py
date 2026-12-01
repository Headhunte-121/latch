"""
Subsystem T: Agent-Computer Interface (ACI).
Includes sandboxing, Poka-Yoke mistake proofing, output bounding, and diff tools.
"""

from .sandbox import (
    MAX_FILE_SIZE,
    validate_workspace,
    resolve_safe_path,
    list_workspace_files,
    read_workspace_file,
    search_workspace_files,
    find_workspace_files,
    name_filter,
    apply_approved_file_write,
)
from .diff import compute_content_hash, generate_diff
from .poka_yoke import check_python_syntax, PokaYokeLimiter

__all__ = [
    "MAX_FILE_SIZE",
    "validate_workspace",
    "resolve_safe_path",
    "list_workspace_files",
    "read_workspace_file",
    "search_workspace_files",
    "find_workspace_files",
    "name_filter",
    "apply_approved_file_write",
    "compute_content_hash",
    "generate_diff",
    "check_python_syntax",
    "PokaYokeLimiter",
]
