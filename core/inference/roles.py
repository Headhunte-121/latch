"""
Which model does which job. The choice is saved next to the database.

  main      answers you and proposes changes
  fallback  takes over when the main model is rate limited or cannot be reached
  reviewer  gives a second opinion on a proposed change, when you ask
  helper    a small model that summarizes earlier turns which no longer fit
  worker    takes reading jobs from the main model: searching and summarizing files

A cloud model is used only after you agree to send your code to that provider.
"""
import copy
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Set

from . import providers
from .base import ModelError, key_problem

ROLES = ("main", "fallback", "reviewer", "helper", "worker")
LOCAL_CONTEXT_CHOICES = (4096, 8192, 16384, 32768, 65536, 131072)
CLOUD_CONTEXT_CHOICES = (8192, 16384, 32768, 65536, 131072, 262144, 524288, 1000000)
MODEL_LIST_SECONDS = 600
_MODEL_NAME = re.compile(r"[A-Za-z0-9~][A-Za-z0-9._:/@+~-]{0,199}")


class SettingsError(Exception):
    def __init__(self, message: str, status: int = 400, needs_consent: Optional[str] = None):
        super().__init__(message)
        self.status = status
        self.needs_consent = needs_consent


def _known(provider_id: Any) -> bool:
    return isinstance(provider_id, str) and provider_id in providers.PROVIDERS


def _consent_key(provider_id: str) -> str:
    # Agreeing to one server's address is not agreeing to another's.
    return f"custom:{providers.custom_url()}" if provider_id == "custom" else provider_id


def _env_provider() -> str:
    name = os.environ.get("LATCH_PROVIDER", "").strip().lower()
    return name if name in providers.PROVIDERS and name != "ollama" else ""


class ModelHub:
    """The saved choices, and a client for each job."""

    def __init__(self, local: Callable[[], Any], settings_path: Callable[[], Path],
                 keys_path: Callable[[], Path]):
        self._local = local  # the Ollama client; its model is the local main model
        self._settings_path = settings_path
        self._keys_path = keys_path
        self._lists: Dict[tuple, tuple] = {}

    # -- saved settings ------------------------------------------------------

    def load(self) -> Dict[str, Any]:
        try:
            saved = json.loads(self._settings_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return saved if isinstance(saved, dict) else {}

    def apply(self) -> None:
        """Put the saved local model and context size on the Ollama client."""
        saved, local = self.load(), self._local()
        model = saved.get("local_model") or saved.get("model")  # "model" was used by 0.2
        if isinstance(model, str) and model:
            local.model = model
        if saved.get("num_ctx") in LOCAL_CONTEXT_CHOICES:
            local.num_ctx = saved["num_ctx"]

    def _consented(self, saved: Dict[str, Any]) -> Set[str]:
        agreed = saved.get("consent")
        keys = {key for key in agreed if isinstance(key, str)} if isinstance(agreed, list) else set()
        if _env_provider():  # naming a provider in the environment is agreeing to it
            keys.add(_consent_key(_env_provider()))
        return keys

    def _allowed(self, provider_id: str, consented: Set[str]) -> bool:
        return not providers.is_cloud(provider_id) or _consent_key(provider_id) in consented

    def roles(self) -> Dict[str, Optional[Dict[str, str]]]:
        saved = self.load()
        chosen = saved.get("roles") if isinstance(saved.get("roles"), dict) else {}
        consented = self._consented(saved)
        result: Dict[str, Optional[Dict[str, str]]] = {}
        for role in ROLES:
            choice = chosen.get(role)
            usable = (isinstance(choice, dict) and _known(choice.get("provider"))
                      and isinstance(choice.get("model"), str) and choice["model"]
                      and self._allowed(choice["provider"], consented))
            result[role] = {"provider": choice["provider"], "model": choice["model"]} if usable else None

        if result["main"] is None and "main" not in chosen and _env_provider():
            suggested = providers.PROVIDERS[_env_provider()].models
            model = os.environ.get("LATCH_MODEL") or (suggested[0] if suggested else "")
            if model:
                result["main"] = {"provider": _env_provider(), "model": model}
        if result["main"] is None or result["main"]["provider"] == "ollama":
            result["main"] = {"provider": "ollama", "model": self._local().model}
        return result

    # -- clients -------------------------------------------------------------

    def context_for(self, provider_id: str) -> int:
        if provider_id == "ollama":
            return self._local().num_ctx
        chosen = self.load().get("cloud_ctx")
        return chosen if chosen in CLOUD_CONTEXT_CHOICES else providers.PROVIDERS[provider_id].context

    def client(self, role: str = "main"):
        """The client for a job, or None if no model is chosen for it."""
        choice = self.roles()[role]
        if choice is None:
            return None
        local = self._local()
        if choice["provider"] == "ollama":
            if choice["model"] == local.model:
                return local
            other = copy.copy(local)
            other.model = choice["model"]
            return other
        return providers.build_client(
            choice["provider"], choice["model"], self.context_for(choice["provider"]),
            self._keys_path(), getattr(local, "temperature", 0.3))

    def local_client(self):
        """The model on this computer, whichever model does the main job."""
        return self._local()

    # -- changes -------------------------------------------------------------

    def update(self, change: Dict[str, Any]) -> None:
        """Validate everything first, then save. Raises SettingsError."""
        saved = self.load()
        new = {key: saved[key] for key in
               ("roles", "consent", "num_ctx", "cloud_ctx", "local_model") if key in saved}
        if "model" in saved:
            new.setdefault("local_model", saved["model"])
        before = json.dumps(new, sort_keys=True)

        listed = new.get("consent")  # a hand-edited file may hold anything
        agreed = {key for key in listed if isinstance(key, str)} if isinstance(listed, list) else set()
        if not isinstance(new.get("roles", {}), dict):
            del new["roles"]
        if change.get("consent") is not None:
            if not _known(change["consent"]):
                raise SettingsError("Unknown provider")
            agreed.add(_consent_key(change["consent"]))
            new["consent"] = sorted(agreed)

        requested = change.get("roles")
        if change.get("model") is not None:  # shorthand for the local main model
            requested = {**(requested or {}),
                         "main": {"provider": "ollama", "model": change["model"]}}
        if requested is not None:
            if not isinstance(requested, dict):
                raise SettingsError("roles must be an object")
            roles = dict(new.get("roles") or {})
            for role, choice in requested.items():
                if role not in ROLES:
                    raise SettingsError(f"Unknown role. Use one of: {', '.join(ROLES)}")
                if choice is None:
                    if role == "main":
                        raise SettingsError("A main model is required")
                    roles.pop(role, None)
                    continue
                self._check(choice, agreed | self._consented(saved))
                roles[role] = {"provider": choice["provider"], "model": choice["model"]}
                if role == "main" and choice["provider"] == "ollama":
                    new["local_model"] = choice["model"]
            new["roles"] = roles

        if change.get("num_ctx") is not None:
            if change["num_ctx"] not in LOCAL_CONTEXT_CHOICES:
                raise SettingsError(f"Context size must be one of {list(LOCAL_CONTEXT_CHOICES)}")
            new["num_ctx"] = change["num_ctx"]
        if change.get("cloud_ctx") is not None:
            if change["cloud_ctx"] not in (0, *CLOUD_CONTEXT_CHOICES):
                raise SettingsError(
                    f"Cloud context size must be 0 (automatic) or one of {list(CLOUD_CONTEXT_CHOICES)}")
            new["cloud_ctx"] = change["cloud_ctx"]

        if json.dumps(new, sort_keys=True) != before:
            self._settings_path().write_text(json.dumps(new, indent=1), encoding="utf-8")
            self.apply()

    def _check(self, choice: Any, consented: Set[str]) -> None:
        if not isinstance(choice, dict) or not _known(choice.get("provider")):
            raise SettingsError("Choose a known provider")
        provider_id, model = choice["provider"], choice.get("model")
        if not isinstance(model, str) or not _MODEL_NAME.fullmatch(model):
            raise SettingsError("Choose a model name without spaces")
        if provider_id == "ollama":
            installed = self._local().installed_models()
            if installed is None:
                raise SettingsError("Start Ollama to change the local model", 503)
            if model not in installed:
                raise SettingsError("That model is not installed")
            return
        provider = providers.PROVIDERS[provider_id]
        if provider_id == "custom" and providers.url_problem(providers.custom_url()):
            raise SettingsError(providers.url_problem(providers.custom_url()))
        if not self._allowed(provider_id, consented):
            raise SettingsError(
                f"Agree to send your code to {provider.label} before using it. {provider.privacy}",
                409, needs_consent=provider_id)
        if providers.needs_key(provider_id):
            problem = key_problem(providers.api_key(provider_id, self._keys_path()), provider.key_env)
            if problem:
                raise SettingsError(problem)

    # -- for the settings page ------------------------------------------------

    def describe(self) -> Dict[str, Any]:
        """Everything the settings page shows. Never includes a key."""
        installed = self._local().installed_models()
        saved = self.load()
        consented = self._consented(saved)
        roles = self.roles()
        listed = []
        for provider in providers.PROVIDERS.values():
            key = providers.api_key(provider.id, self._keys_path())
            privacy = provider.privacy
            if provider.id == "custom":
                privacy = f"{privacy} Current address: {providers.custom_url()}"
            listed.append({
                "id": provider.id,
                "label": provider.label,
                "cloud": providers.is_cloud(provider.id),
                "needs_key": providers.needs_key(provider.id),
                "has_key": bool(key),
                "key_env": provider.key_env,
                "models": (installed or []) if provider.id == "ollama" else list(provider.models),
                "picks": (self._local_picks(installed or []) if provider.id == "ollama"
                          else provider.picks),
                "context": self.context_for(provider.id),
                "privacy": privacy,
                "consented": self._allowed(provider.id, consented),
            })
        chosen = saved.get("cloud_ctx")
        local = self._local()
        return {
            "roles": roles,
            "providers": listed,
            "ollama_connected": installed is not None,
            "model": roles["main"]["model"],
            "models": installed or [],
            "num_ctx": local.num_ctx,
            "context_choices": sorted({*LOCAL_CONTEXT_CHOICES, local.num_ctx}),
            "cloud_ctx": chosen if chosen in CLOUD_CONTEXT_CHOICES else 0,
            "cloud_context_choices": list(CLOUD_CONTEXT_CHOICES),
            "keys_file": str(self._keys_path()),
        }

    def _local_picks(self, installed: list) -> Dict[str, str]:
        """Installed models suited to each job; otherwise the one already in use."""
        current = self._local().model
        small = next((m for m in ("qwen3.5:0.8b", "qwen3.5:2b", "gemma4:e2b") if m in installed),
                     current)
        return {"main": current, "fallback": current, "reviewer": current, "helper": small,
                "worker": current}

    def models_of(self, provider_id: str) -> Dict[str, Any]:
        """A provider's current models. It is contacted only once you have agreed to use it."""
        if provider_id not in providers.PROVIDERS:
            raise SettingsError("Unknown provider")
        provider = providers.PROVIDERS[provider_id]
        if provider_id == "ollama":
            return {"models": self._local().installed_models() or [], "source": "live"}
        suggested = {"models": list(provider.models), "source": "suggested"}
        if not self._allowed(provider_id, self._consented(self.load())):
            return suggested
        client = providers.build_client(provider_id, "", self.context_for(provider_id),
                                        self._keys_path(), 0.3)
        if not client.ready:
            return suggested
        cached = self._lists.get((provider_id, client.base_url, client.api_key))
        if cached and time.monotonic() - cached[0] < MODEL_LIST_SECONDS:
            return {"models": cached[1], "source": "live"}
        try:
            live = client.list_models()
        except ModelError as exc:
            return {**suggested, "error": str(exc)}
        ordered = [m for m in provider.models if m in live]
        ordered += [m for m in live if m not in ordered]
        self._lists[(provider_id, client.base_url, client.api_key)] = (time.monotonic(), ordered)
        return {"models": ordered, "source": "live"}
