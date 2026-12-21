"""
The model services Latch can use and how to reach them.

API keys come from environment variables, or from a key file that only you edit
(state/.env). Latch never writes a key, never sends one to the page, and the model's
file tools cannot read that file.

Model names change often. The ones listed here are only starting suggestions (checked
November 2026); the app also asks each provider for its current list.
"""
import codecs
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple
from urllib.parse import urlsplit

from .anthropic_client import BASE_URL as ANTHROPIC_URL
from .anthropic_client import AnthropicClient
from .base import prefer_ipv4
from .openai_client import OpenAICompatibleClient

DEFAULT_CUSTOM_URL = "http://localhost:1234/v1"  # LM Studio's default
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    privacy: str
    base_url: str = ""
    key_env: str = ""
    models: Tuple[str, ...] = ()  # suggestions; the first is the default
    context: int = 32768          # tokens of conversation Latch sends unless you choose
    own_temperature: bool = False  # whether Latch sets its low coding temperature
    rpm: int = 0                  # max requests per minute shared across agents (0 = no limit)
    # The model suggested for each job: strong for main and reviewer, cheaper for the others.
    picks: Dict[str, str] = field(default_factory=dict)


def _picks(main: str, fallback: str, reviewer: str, helper: str) -> Dict[str, str]:
    # The worker reads a lot and answers briefly: the cheap model suits it.
    return {"main": main, "fallback": fallback, "reviewer": reviewer, "helper": helper,
            "worker": helper}


PROVIDERS: Dict[str, Provider] = {p.id: p for p in (
    Provider("ollama", "Ollama (this computer)",
             "Runs on your computer. Your code is not sent anywhere."),
    Provider("gemini", "Google Gemini",
             "On the free tier Google may use your prompts and code to improve its products, and "
             "people may review them. The paid tier does not.",
             "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY",
             ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash"),
             context=1000000,
             picks=_picks("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-4-hydrogen",
                          "gemini-3.5-flash-lite")),
    Provider("openai", "OpenAI",
             "Paid per token. OpenAI says API data is not used for training unless you opt in. "
             "Some of its newest models do not offer tools in the way Latch calls them.",
             "https://api.openai.com/v1", "OPENAI_API_KEY",
             ("gpt-6.1-terra", "gpt-6.2-sol", "gpt-6-luna"),
             context=200000,
             picks=_picks("gpt-6.1-terra", "gpt-6-luna", "gpt-6.2-sol", "gpt-6-luna")),
    Provider("anthropic", "Anthropic (Claude)",
             "Paid per token. Check Anthropic's terms for how your data is handled.",
             ANTHROPIC_URL, "ANTHROPIC_API_KEY",
             ("claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5", "claude-fable-5-2"),
             context=200000,
             picks=_picks("claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5",
                          "claude-haiku-5-5")),
    Provider("openrouter", "OpenRouter",
             "Your code passes through OpenRouter and the company serving the model, and their "
             "terms differ. Models ending in :free allow few requests a day.",
             "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", context=128000),
    Provider("groq", "Groq",
             "The free tier allows about 8,000 tokens a minute, so long chats do not fit. Groq "
             "says it does not keep API data by default.",
             "https://api.groq.com/openai/v1", "GROQ_API_KEY",
             ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"),
             context=8192, own_temperature=True,
             picks=_picks("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "qwen/qwen3.8-27b",
                          "openai/gpt-oss-20b")),
    Provider("mistral", "Mistral", "Check Mistral's terms for how your data is handled.",
             "https://api.mistral.ai/v1", "MISTRAL_API_KEY", context=128000, own_temperature=True),
    Provider("deepseek", "DeepSeek",
             "Your code is processed on DeepSeek's servers. Check its terms before sending "
             "anything private.",
             "https://api.deepseek.com", "DEEPSEEK_API_KEY",
             ("deepseek-flash", "deepseek-v4-pro"),
             context=128000,
             picks=_picks("deepseek-v4-pro", "deepseek-flash", "deepseek-v4-pro",
                          "deepseek-flash")),
    Provider("nvidia", "NVIDIA NIM",
             "Free developer tier allows about 40 requests a minute (shared across concurrent "
             "agents). Check NVIDIA's terms before sending private code.",
             "https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY",
             ("nvidia/llama-3.3-nemotron-super-49b-v1.5",
              "qwen/qwen2.5-coder-32b-instruct",
              "meta/llama-3.3-70b-instruct"),
             context=131072,
             rpm=40,
             picks=_picks("nvidia/llama-3.3-nemotron-super-49b-v1.5",
                          "meta/llama-3.3-70b-instruct",
                          "nvidia/llama-3.3-nemotron-super-49b-v1.5",
                          "qwen/qwen2.5-coder-32b-instruct")),
    Provider("custom", "Your own server",
             "Any OpenAI-compatible server, set with LATCH_CUSTOM_URL (LM Studio, llama.cpp, "
             "vLLM). Your code goes to that address.",
             key_env="LATCH_CUSTOM_KEY", own_temperature=True),
)}


def read_key_file(path: Path) -> Dict[str, str]:
    """NAME=value lines. Lines starting with # are ignored."""
    try:
        raw = path.read_bytes()
        # Windows PowerShell writes UTF-16 when text is redirected to a file.
        encoding = "utf-16" if raw[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE) else "utf-8-sig"
        text = raw.decode(encoding)
    except (OSError, UnicodeError):
        return {}
    keys: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        name, value = (part.strip() for part in line.split("=", 1))
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        keys[name.removeprefix("export ").strip()] = value
    return keys


def api_key(provider_id: str, key_file: Path) -> str:
    name = PROVIDERS[provider_id].key_env
    if not name:
        return ""
    return (os.environ.get(name) or read_key_file(key_file).get(name) or "").strip()


def custom_url() -> str:
    return os.environ.get("LATCH_CUSTOM_URL", DEFAULT_CUSTOM_URL).strip().rstrip("/")


def url_problem(url: str) -> Optional[str]:
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        host, parts = None, None
    if not host or parts.scheme not in ("http", "https"):
        return "LATCH_CUSTOM_URL must be a web address such as http://localhost:1234/v1."
    if parts.scheme == "http" and host not in LOCAL_HOSTS:
        return "Use https for a server on another machine, so your code and key are encrypted."
    return None


def is_cloud(provider_id: str) -> bool:
    """Whether using this provider sends your code off this computer."""
    if provider_id == "ollama":
        return False
    if provider_id == "custom":
        try:
            return urlsplit(custom_url()).hostname not in LOCAL_HOSTS
        except ValueError:
            return True
    return True


def needs_key(provider_id: str) -> bool:
    return provider_id not in ("ollama", "custom")


def build_client(provider_id: str, model: str, num_ctx: int, key_file: Path, temperature: float):
    """A client for a cloud provider or your own server. Ollama has its own client."""
    provider = PROVIDERS[provider_id]
    key = api_key(provider_id, key_file)
    if provider_id == "anthropic":
        return AnthropicClient(model, key, provider.key_env, num_ctx=num_ctx)
    base, problem, rpm = provider.base_url, "", provider.rpm
    if provider_id == "custom":
        base = custom_url()
        problem = url_problem(base) or ""
        base = prefer_ipv4(base)
        try:
            rpm = max(0, int(os.environ.get("LATCH_CUSTOM_RPM", "0")))
        except ValueError:
            rpm = 0
    return OpenAICompatibleClient(
        provider_id, base, model, key, provider.key_env, provider.label, num_ctx,
        temperature if provider.own_temperature else None,
        needs_key=needs_key(provider_id), problem=problem, rpm=rpm)
