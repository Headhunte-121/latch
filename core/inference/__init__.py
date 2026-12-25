"""
Model clients: Ollama on this computer, cloud providers, and the choice of which model
does which job.
"""

from .base import ModelError
from .ollama_client import OllamaClient
from .roles import ModelHub, SettingsError

__all__ = ["OllamaClient", "ModelError",
           "ModelHub", "SettingsError"]
