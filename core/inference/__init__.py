"""
Model clients: Ollama on this computer, cloud providers, and the choice of which model
does which job.
"""

from .base import ModelError
from .ollama_client import generate_response, OllamaClient, extract_json_payload
from .roles import ModelHub, SettingsError

__all__ = ["generate_response", "OllamaClient", "extract_json_payload", "ModelError",
           "ModelHub", "SettingsError"]
