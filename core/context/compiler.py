"""
Layered Context Compiler (L0 to L5).
Assembles prompts freshly on demand, preserving KV-cache stability and token budgets.
"""
from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import json

from .budgeter import TokenBudgeter
from .compactor import ObservationCompactor
from .mcp import MCPRegistry

L0_RUNTIME_RULES = (
    "You are a local-first autonomous coding assistant running inside a custom agent harness.\n"
    "Your purpose is to plan, execute, and verify software engineering tasks in the designated workspace.\n"
    "Rules:\n"
    "1. Keep responses short and structured.\n"
    "2. Propose actions ONLY as JSON tool calls: {\"tool\": \"<name>\", \"args\": {<arguments>}}.\n"
    "3. Never guess file contents; always read them first using read_file.\n"
    "4. All file paths must be relative to the workspace root.\n"
    "5. When proposing changes, output complete new content in propose_edit.\n"
)

L1_TOOL_CATALOG = (
    "Available Tools:\n"
    "- list_files(): List regular files in the workspace.\n"
    "- read_file(path: str): Read UTF-8 text contents of a file.\n"
    "- search_code(query: str): Search for text/code across workspace files.\n"
    "- propose_edit(path: str, new_content: str): Propose modifying or creating a file (approval-gated).\n"
)


@dataclass
class CompiledPrompt:
    system_prompt: str
    user_prompt: str
    estimated_tokens: int
    layers_summary: Dict[str, int]


class ContextCompiler:
    """
    Assembles layered context for model inference.
    """

    def __init__(self, max_tokens: int = 4096, mcp_registry: Optional[MCPRegistry] = None):
        self.max_tokens = max_tokens
        self.mcp_registry = mcp_registry
        self.budgeter = TokenBudgeter(max_tokens=max_tokens)
        self.compactor = ObservationCompactor(recent_window=2)

    def compile(
        self,
        goal: str,
        current_step: int,
        steps_history: Optional[List[Dict[str, Any]]] = None,
        workspace_summary: Optional[str] = None,
        active_skill_prompt: Optional[str] = None,
    ) -> CompiledPrompt:
        """
        Assemble layers L0 through L5 into a prompt.
        """
        # L0: Stable runtime instructions (System Prompt)
        l0_content = L0_RUNTIME_RULES

        # L1: Tool catalog
        if self.mcp_registry:
            active_sys = self.mcp_registry.get_active_system_tools()
            active_mcp = self.mcp_registry.get_active_mcp_tools()
            deferred_count = len(self.mcp_registry.get_deferred_mcp_tools()) + len(self.mcp_registry.get_deferred_system_tools())

            tool_lines = ["Available Active Tools:"]
            for t in active_sys:
                tool_lines.append(f"- {t.name}: {t.description}")
            for t in active_mcp:
                tool_lines.append(f"- {t.name} [{t.server_name}]: {t.description}")
            if deferred_count > 0:
                tool_lines.append(f"({deferred_count} additional MCP and system tools deferred in registry)")
            l1_content = "\n".join(tool_lines) + "\n"
        else:
            l1_content = L1_TOOL_CATALOG

        # L2: Task Objective
        l2_content = f"Task Goal: {goal}\nCurrent Step Index: {current_step}\n"

        # L3: Active Skill (if any)
        l3_content = f"Active Skill Instructions:\n{active_skill_prompt}\n" if active_skill_prompt else ""

        # L4: Workspace References / Repo Map
        l4_content = f"Workspace Context:\n{workspace_summary}\n" if workspace_summary else ""

        # L5: Observations stream (compacted)
        compacted_steps = self.compactor.compact_steps(steps_history or [])
        if compacted_steps:
            obs_lines = ["Execution History & Observations:"]
            for s in compacted_steps:
                tool_call = f"{s['tool']}({json.dumps(s.get('args', {}))})"
                obs_lines.append(f"Step {s['step_index']}: Action: {tool_call} -> Result: {s['result']}")
            l5_content = "\n".join(obs_lines) + "\n"
        else:
            l5_content = "No prior actions executed yet. Propose initial exploratory action or plan."

        layers = {
            "L0": l0_content,
            "L1": l1_content,
            "L2": l2_content,
            "L3": l3_content,
            "L4": l4_content,
            "L5": l5_content,
        }

        # Apply token budget trimming if needed
        trimmed_layers = self.budgeter.trim_layers(layers)
        budget_info = self.budgeter.check_budget(trimmed_layers)

        # Assemble user prompt from L1-L5 (L0 is system prompt)
        user_prompt_sections = [
            trimmed_layers["L1"],
            trimmed_layers["L2"],
        ]
        if trimmed_layers["L3"]:
            user_prompt_sections.append(trimmed_layers["L3"])
        if trimmed_layers["L4"]:
            user_prompt_sections.append(trimmed_layers["L4"])
        user_prompt_sections.append(trimmed_layers["L5"])
        user_prompt_sections.append("What is your next action? Respond with a single JSON tool call.")

        user_prompt = "\n\n".join(user_prompt_sections)

        return CompiledPrompt(
            system_prompt=trimmed_layers["L0"],
            user_prompt=user_prompt,
            estimated_tokens=budget_info["total_tokens"],
            layers_summary=budget_info["breakdown"],
        )
