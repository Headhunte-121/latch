"""
Subsystem C: Context Engineering Engine.
Provides layered prompt compilation (L0-L5), observation compaction/masking, and token budgeting.
"""

from .compiler import ContextCompiler, CompiledPrompt
from .compactor import ObservationCompactor
from .budgeter import TokenBudgeter
from .mcp import MCPRegistry, MCPTool, MCPServerConnector
from .context_accounting import ContextAccountant

__all__ = [
    "ContextCompiler",
    "CompiledPrompt",
    "ObservationCompactor",
    "TokenBudgeter",
    "MCPRegistry",
    "MCPTool",
    "MCPServerConnector",
    "ContextAccountant",
]
