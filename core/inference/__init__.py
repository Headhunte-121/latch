"""
Model inference adapter for local Ollama instances.
Provides structured response extraction and resilient HTTP communication.
"""

from .ollama_client import generate_response, OllamaClient, extract_json_payload

__all__ = ["generate_response", "OllamaClient", "extract_json_payload"]
