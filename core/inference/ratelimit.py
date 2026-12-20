"""
Shared thread-safe sliding-window rate limiter.

When multiple agents run at the same time against one API (such as NVIDIA NIM's
40 requests per minute limit), they share a single RateLimiter keyed by provider
and address so they pace themselves instead of triggering HTTP 429 storms.
"""
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict

WINDOW_SECONDS = 60.0


class RateLimiter:
    """Blocks callers once `rpm` requests have been made in the last `window` seconds."""

    def __init__(
        self,
        rpm: int,
        window: float = WINDOW_SECONDS,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.rpm = max(0, int(rpm))
        self.window = float(window)
        self._now = now
        self._sleep = sleep
        self._lock = threading.Lock()
        self._timestamps: Deque[float] = deque()

    def acquire(self) -> float:
        """Reserve one request slot. Returns total seconds waited."""
        if self.rpm <= 0:
            return 0.0
        waited = 0.0
        while True:
            with self._lock:
                current = self._now()
                cutoff = current - self.window
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.rpm:
                    self._timestamps.append(current)
                    return waited
                delay = max(0.0, self._timestamps[0] + self.window - current)
            # Release lock while sleeping so other threads can inspect/proceed cleanly.
            self._sleep(delay)
            waited += delay

    def available(self) -> int:
        """How many requests can start immediately without waiting."""
        if self.rpm <= 0:
            return -1  # unlimited
        with self._lock:
            cutoff = self._now() - self.window
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
            return max(0, self.rpm - len(self._timestamps))


_registry_lock = threading.Lock()
_limiters: Dict[str, RateLimiter] = {}


def limiter_for(key: str, rpm: int, window: float = WINDOW_SECONDS) -> RateLimiter:
    """Return the shared RateLimiter for `key` (provider + base URL)."""
    with _registry_lock:
        existing = _limiters.get(key)
        if existing is None or existing.rpm != max(0, int(rpm)) or existing.window != float(window):
            existing = RateLimiter(rpm=rpm, window=window)
            _limiters[key] = existing
        return existing


def reset_limiters() -> None:
    """Clear the shared registry (useful for tests)."""
    with _registry_lock:
        _limiters.clear()
