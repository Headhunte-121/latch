"""
Local Ollama inference client for Qwen 3.5 4B.
Enforces timeout limits, handles balanced-brace JSON extraction, and manages health checks.
"""
import json
import urllib.request
import urllib.error
import re
from typing import Optional, Dict, Any

try:
    from config import SYSTEM_PROMPT
except ImportError:
    from ...config import SYSTEM_PROMPT

DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_API_URL = "http://localhost:11434/api/chat"


class OllamaClient:
    """HTTP client communicating with local Ollama daemon."""

    def __init__(self, api_url: str = DEFAULT_API_URL, model: str = DEFAULT_MODEL, timeout: int = 120):
        self.api_url = api_url
        self.model = model
        self.timeout = timeout

    def is_available(self) -> bool:
        """Check if local Ollama daemon is reachable."""
        try:
            req = urllib.request.Request("http://localhost:11434/api/tags", headers={"User-Agent": "Latch/0.1"})
            with urllib.request.urlopen(req, timeout=3) as resp:
                return resp.status == 200
        except Exception:
            return False

    def generate(self, user_prompt: str, system_prompt: Optional[str] = None) -> str:
        """Call Ollama chat API."""
        active_system = system_prompt if system_prompt else SYSTEM_PROMPT
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": active_system},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.api_url,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": "Latch/0.1"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
                res = json.loads(body)
                return res.get("message", {}).get("content", "")
        except urllib.error.URLError as exc:
            return f"[Error connecting to Ollama: {exc}]"
        except Exception as exc:
            return f"[Inference error: {exc}]"


# Global singleton client
_default_client = OllamaClient()


def generate_response(user_prompt: str, system_prompt: Optional[str] = None) -> str:
    """Wrapper function preserving legacy model_adapter interface."""
    return _default_client.generate(user_prompt, system_prompt)


def extract_json_payload(text: str) -> Optional[Dict[str, Any]]:
    """Extract first valid JSON object from model output with balanced braces."""
    if not text:
        return None

    # First check code blocks
    code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if code_block_match:
        try:
            return json.loads(code_block_match.group(1))
        except Exception:
            pass

    # Balanced brace scan
    start_idx = text.find("{")
    while start_idx != -1:
        depth = 0
        for i in range(start_idx, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start_idx : i + 1]
                    try:
                        return json.loads(candidate)
                    except Exception:
                        break
        start_idx = text.find("{", start_idx + 1)

    return None
