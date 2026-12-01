"""
Re-export model inference functions from core.inference for backward compatibility.
"""
from core.inference.ollama_client import (
    DEFAULT_MODEL as MODEL,
    DEFAULT_API_URL as API_URL,
    generate_response,
    OllamaClient,
    ModelError,
    extract_json_payload,
)

__all__ = ["MODEL", "API_URL", "generate_response", "OllamaClient", "ModelError", "extract_json_payload"]
