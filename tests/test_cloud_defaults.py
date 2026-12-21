"""Tests for cloud-model batching, larger read limits, and context defaults."""
from core.agent.loop import _is_cloud_model, _result_limit
from core.agent.prompt import build_system_prompt
from core.agent.tools import CLOUD_LINE_COUNT, DEFAULT_LINE_COUNT, ToolBox, result_limit_for
from core.inference.providers import PROVIDERS


class _DummyModel:
    def __init__(self, provider: str, num_ctx: int):
        self.provider = provider
        self.num_ctx = num_ctx


def test_cloud_prompt_asks_for_batched_reads_and_searches():
    local_prompt = build_system_prompt(None, cloud=False)
    cloud_prompt = build_system_prompt(None, cloud=True)
    assert "every file read and search you need in one reply" not in local_prompt
    assert "every file read and search you need in one reply" in cloud_prompt


def test_cloud_read_limit_and_result_limit():
    local_model = _DummyModel("ollama", 32768)
    cloud_model = _DummyModel("nvidia", 131072)

    assert _is_cloud_model(local_model) is False
    assert _is_cloud_model(cloud_model) is True

    # Local stays capped at 30% up to 12,000 tokens.
    assert _result_limit(local_model) == result_limit_for(32768, cloud=False)
    assert _result_limit(local_model) <= 12000

    # Cloud gets a larger limit (50%, up to 100,000 tokens).
    assert _result_limit(cloud_model) == result_limit_for(131072, cloud=True)
    assert _result_limit(cloud_model) > 50000


def test_toolbox_default_line_count_cloud_vs_local(tmp_path):
    big = tmp_path / "big.py"
    big.write_text("\n".join(f"line_{i} = {i}" for i in range(1, 501)), encoding="utf-8")

    local_tb = ToolBox(None, "s1", tmp_path, None, max_result_tokens=10000, cloud=False)
    cloud_tb = ToolBox(None, "s2", tmp_path, None, max_result_tokens=50000, cloud=True)

    assert local_tb.default_line_count == DEFAULT_LINE_COUNT == 250
    assert cloud_tb.default_line_count == CLOUD_LINE_COUNT == 2000

    local_out = local_tb._read_file("big.py").content
    cloud_out = cloud_tb._read_file("big.py").content
    assert "NOT SHOWN: lines 251-500" in local_out
    assert "NOT SHOWN" not in cloud_out
    assert "line_500 = 500" in cloud_out


def test_provider_default_contexts_match_model_limits():
    assert PROVIDERS["ollama"].context == 32768
    assert PROVIDERS["groq"].context == 8192
    assert PROVIDERS["gemini"].context >= 128000
    assert PROVIDERS["anthropic"].context >= 128000
    assert PROVIDERS["openai"].context >= 128000
    assert PROVIDERS["nvidia"].context >= 128000
