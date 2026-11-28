"""Configuration for Latch."""
import os
from pathlib import Path
from typing import Optional
import logging

# --- Server Configuration ---
HOST: str = os.environ.get("AGENT_HOST", "127.0.0.1")
PORT: int = int(os.environ.get("AGENT_PORT", "8080"))
SERVER_ADDR: str = f"{HOST}:{PORT}"

# --- Environment Configuration ---
def get_workspace_path() -> Path:
    """Get the workspace root path."""
    return Path.cwd()

def get_model_endpoint() -> Optional[str]:
    """Get LLM API endpoint if configured."""
    return os.environ.get("LLM_ENDPOINT") or None

# --- System Prompt Configuration ---
def get_system_prompt() -> str:
    """Return the central system prompt for all model calls."""
    return (
        "You are a local-first autonomous coding assistant running inside a custom "
        "agent harness. Your purpose is to help plan, execute, and verify coding tasks "
        "against a given workspace. Follow these rules:\n\n"
        "- Keep responses short and structured (JSON when asked).\n"
        "- Never execute arbitrary commands unless explicitly approved via the tool "
        "interface.\n"
        "- All file operations must stay inside the provided workspace path.\n"
        "- When you need to act, propose a tool call in the format: {\"tool\": \"name\", \"args\": {...}}.\n"
        "- If you are unsure, ask for clarification.\n"
    )

SYSTEM_PROMPT: str = get_system_prompt()

# --- Utilities ---
def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Setup basic logging configuration."""
    logger = logging.getLogger(__name__)
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, log_level))
    return logger

# --- Version info (auto-generated) ---
__version__: str = "0.1.0"
__author__: str = "latch"
