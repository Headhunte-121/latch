"""
Re-export workspace safe tools and diff utilities from core.aci for backward compatibility.
"""
from core.aci.sandbox import (
    MAX_FILE_SIZE,
    MAX_SEARCH_RESULTS,
    MAX_LIST_FILES,
    EXCLUDED_DIRS,
    validate_workspace,
    resolve_safe_path,
    list_workspace_files,
    read_workspace_file,
    search_workspace_files,
    apply_approved_file_write,
)
from core.aci.diff import (
    compute_content_hash,
    generate_diff,
)
from core.aci.poka_yoke import (
    check_python_syntax,
    PokaYokeLimiter,
)

__all__ = [
    "MAX_FILE_SIZE",
    "MAX_SEARCH_RESULTS",
    "MAX_LIST_FILES",
    "EXCLUDED_DIRS",
    "validate_workspace",
    "resolve_safe_path",
    "list_workspace_files",
    "read_workspace_file",
    "search_workspace_files",
    "compute_content_hash",
    "generate_diff",
    "apply_approved_file_write",
    "check_python_syntax",
    "PokaYokeLimiter",
]
