"""
Unit tests for Subsystem C: Context Engineering Engine.
"""
import pytest
from core.context.compiler import ContextCompiler, L0_RUNTIME_RULES
from core.context.compactor import ObservationCompactor
from core.context.budgeter import TokenBudgeter


def test_context_compiler_layers():
    """Verify L0-L5 assembly into compiled prompt."""
    compiler = ContextCompiler(max_tokens=4096)
    steps = [
        {"step_index": 1, "tool": "list_files", "args": {}, "result": "app.py\nconfig.py\nmodels.py"},
        {"step_index": 2, "tool": "read_file", "args": {"path": "config.py"}, "result": "PORT = 8080"},
    ]

    compiled = compiler.compile(
        goal="Check server port",
        current_step=3,
        steps_history=steps,
        workspace_summary="Root directory with 3 python files",
    )

    assert compiled.system_prompt == L0_RUNTIME_RULES
    assert "Task Goal: Check server port" in compiled.user_prompt
    assert "Step 1:" in compiled.user_prompt
    assert "Step 2:" in compiled.user_prompt
    assert compiled.estimated_tokens > 0
    assert "L0" in compiled.layers_summary
    assert "L5" in compiled.layers_summary


def test_observation_compactor_masking():
    """Verify older steps are masked while recent steps stay full fidelity."""
    compactor = ObservationCompactor(recent_window=2)
    steps = [
        {"step_index": 1, "tool": "search_code", "args": {"query": "test"}, "result": "match 1\nmatch 2\nmatch 3"},
        {"step_index": 2, "tool": "list_files", "args": {}, "result": "file1.txt\nfile2.txt"},
        {"step_index": 3, "tool": "read_file", "args": {"path": "file1.txt"}, "result": "hello world"},
    ]

    compacted = compactor.compact_steps(steps)
    assert len(compacted) == 3

    # Step 1 is older than recent_window=2 -> masked
    assert compacted[0]["masked"] is True
    assert "[Observation masked:" in compacted[0]["result"]

    # Step 2 and Step 3 are recent -> unmasked
    assert compacted[1]["masked"] is False
    assert compacted[2]["masked"] is False
    assert compacted[2]["result"] == "hello world"


def test_token_budgeter_trimming():
    """Verify budget trimming policy preserves L0/L1 while trimming L4/L5."""
    budgeter = TokenBudgeter(max_tokens=100)  # Intentionally very small budget
    layers = {
        "L0": "Strict Rules",
        "L1": "Available Tools",
        "L2": "Goal: Small",
        "L3": "",
        "L4": "Huge reference: " + ("x" * 2000),
        "L5": "Recent Observations: " + ("y" * 1000),
    }

    trimmed = budgeter.trim_layers(layers)
    # L0 and L1 must never be stripped
    assert trimmed["L0"] == "Strict Rules"
    assert trimmed["L1"] == "Available Tools"
    # L4 must be trimmed
    assert "[... L4" in trimmed["L4"]
