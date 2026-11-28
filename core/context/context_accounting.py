"""
Context Accounting & Auto-Compaction Management Engine.
Implements the exact multi-tier token accounting and configurable auto-compaction
pioneered by Anthropic Claude Code & Claude Desktop.
"""
from typing import Dict, Any, List, Optional
import math
from .mcp import MCPRegistry


class ContextAccountant:
    """
    Computes precise token allocations across all system, MCP, and conversational tiers.
    Calculates live percentages, deferred tool savings, and auto-compact triggers.
    """

    def __init__(
        self,
        mcp_registry: Optional[MCPRegistry] = None,
        max_context_budget: int = 8192,
        chars_per_token: float = 3.6,
        autocompact_setting: str = "auto",  # 'auto', '50', '70', '85', '90', 'off'
    ):
        self.mcp_registry = mcp_registry or MCPRegistry()
        self.max_context_budget = max_context_budget
        self.chars_per_token = chars_per_token
        self.autocompact_setting = autocompact_setting
        self.last_turn_tokens: int = 0

    def estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        return max(1, int(len(text) / self.chars_per_token))

    def set_autocompact_setting(self, setting: str):
        valid = {"auto", "50", "70", "85", "90", "off"}
        if str(setting).lower() in valid:
            self.autocompact_setting = str(setting).lower()
        else:
            self.autocompact_setting = "auto"

    def get_autocompact_threshold_ratio(self) -> Optional[float]:
        """Returns the float ratio (e.g. 0.75) at which compaction should trigger."""
        if self.autocompact_setting == "off":
            return None
        if self.autocompact_setting == "auto":
            # Auto defaults to 75% for 8k models, or 80% for larger contexts
            return 0.75 if self.max_context_budget <= 16384 else 0.80
        try:
            return float(self.autocompact_setting) / 100.0
        except ValueError:
            return 0.75

    def compute_accounting(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: str,
        skills_text: str = "",
        since_last_update_text: str = "",
    ) -> Dict[str, Any]:
        """
        Compute full context breakdown matching Claude Code:
        - Messages
        - System tools (active)
        - MCP tools (active)
        - System prompt
        - Skills
        - MCP server instructions
        - Since last update
        - Autocompact buffer
        - Free space
        - MCP tools (deferred)
        - System tools (deferred)
        """
        # 1. System prompt
        system_prompt_tokens = self.estimate_tokens(system_prompt)

        # 2. System tools (active)
        active_sys_tools = self.mcp_registry.get_active_system_tools()
        system_tools_tokens = sum(t.estimated_tokens for t in active_sys_tools)

        # 3. MCP tools (active)
        active_mcp_tools = self.mcp_registry.get_active_mcp_tools()
        mcp_tools_tokens = sum(t.estimated_tokens for t in active_mcp_tools)

        # 4. MCP server instructions
        mcp_instructions = self.mcp_registry.get_mcp_server_instructions()
        mcp_instructions_tokens = self.estimate_tokens(mcp_instructions)

        # 5. Skills
        skills_tokens = self.estimate_tokens(skills_text)

        # 6. Messages (Chat history)
        messages_text = ""
        for m in messages:
            messages_text += f"{m.get('role', '')}: {m.get('content', '')}\n"
        messages_tokens = self.estimate_tokens(messages_text)

        # 7. Since last update (delta of latest turn)
        since_last_update_tokens = self.estimate_tokens(since_last_update_text)
        if since_last_update_tokens == 0 and messages:
            # Fallback to last message tokens
            last_msg = messages[-1].get("content", "")
            since_last_update_tokens = self.estimate_tokens(last_msg)

        # 8. Deferred tools (outside context)
        deferred_mcp_tools = self.mcp_registry.get_deferred_mcp_tools()
        mcp_tools_deferred_tokens = sum(t.estimated_tokens for t in deferred_mcp_tools)

        deferred_sys_tools = self.mcp_registry.get_deferred_system_tools()
        system_tools_deferred_tokens = sum(t.estimated_tokens for t in deferred_sys_tools)

        # 9. Autocompact buffer (reserved headroom, e.g. 5% of max budget)
        autocompact_buffer_tokens = max(150, int(self.max_context_budget * 0.05))

        # Core active total (excluding autocompact buffer which is reserved free space)
        active_content_tokens = (
            system_prompt_tokens
            + system_tools_tokens
            + mcp_tools_tokens
            + mcp_instructions_tokens
            + skills_tokens
            + messages_tokens
            + since_last_update_tokens
        )

        free_space_tokens = max(0, self.max_context_budget - active_content_tokens - autocompact_buffer_tokens)
        used_percentage = round((active_content_tokens / self.max_context_budget) * 100, 1)

        threshold_ratio = self.get_autocompact_threshold_ratio()
        should_compact = False
        if threshold_ratio is not None:
            should_compact = (active_content_tokens / self.max_context_budget) >= threshold_ratio

        def calc_pct(tokens: int) -> float:
            return round((tokens / self.max_context_budget) * 100, 1)

        return {
            "max_context_budget": self.max_context_budget,
            "active_tokens_used": active_content_tokens,
            "used_percentage": used_percentage,
            "should_compact": should_compact,
            "autocompact_setting": self.autocompact_setting,
            "autocompact_threshold_ratio": threshold_ratio,
            "breakdown": {
                "messages": {
                    "label": "Messages",
                    "tokens": messages_tokens,
                    "percentage": calc_pct(messages_tokens),
                    "color": "#388bfd",  # Blue
                },
                "system_tools": {
                    "label": "System tools",
                    "tokens": system_tools_tokens,
                    "percentage": calc_pct(system_tools_tokens),
                    "color": "#1f6feb",  # Dark Blue
                },
                "mcp_tools": {
                    "label": "MCP tools",
                    "tokens": mcp_tools_tokens,
                    "percentage": calc_pct(mcp_tools_tokens),
                    "color": "#238636",  # Green
                },
                "system_prompt": {
                    "label": "System prompt",
                    "tokens": system_prompt_tokens,
                    "percentage": calc_pct(system_prompt_tokens),
                    "color": "#8b949e",  # Light grey
                },
                "skills": {
                    "label": "Skills",
                    "tokens": skills_tokens,
                    "percentage": calc_pct(skills_tokens),
                    "color": "#d29922",  # Gold / Amber
                },
                "mcp_server_instructions": {
                    "label": "MCP server instructions",
                    "tokens": mcp_instructions_tokens,
                    "percentage": calc_pct(mcp_instructions_tokens),
                    "color": "#a371f7",  # Purple
                },
                "since_last_update": {
                    "label": "Since last update",
                    "tokens": since_last_update_tokens,
                    "percentage": calc_pct(since_last_update_tokens),
                    "color": "#db6d28",  # Orange
                },
                "autocompact_buffer": {
                    "label": "Autocompact buffer",
                    "tokens": autocompact_buffer_tokens,
                    "percentage": calc_pct(autocompact_buffer_tokens),
                    "color": "#6e7681",  # Dark grey
                },
                "free_space": {
                    "label": "Free space",
                    "tokens": free_space_tokens,
                    "percentage": calc_pct(free_space_tokens),
                    "color": "#21262d",  # Surface grey
                },
            },
            "deferred": {
                "mcp_tools_deferred": {
                    "label": "MCP tools (deferred)",
                    "tokens": mcp_tools_deferred_tokens,
                    "count": len(deferred_mcp_tools),
                },
                "system_tools_deferred": {
                    "label": "System tools (deferred)",
                    "tokens": system_tools_deferred_tokens,
                    "count": len(deferred_sys_tools),
                },
                "total_mcp_tools_count": self.mcp_registry.get_total_mcp_tools_count(),
            },
            "connectors": [
                {
                    "name": conn.name,
                    "icon": conn.icon,
                    "status": conn.status,
                    "instructions": conn.instructions,
                    "active_tools_count": sum(1 for t in conn.tools.values() if not t.is_deferred),
                    "total_tools_count": len(conn.tools),
                }
                for conn in self.mcp_registry.connectors.values()
            ],
        }
