"""Unit tests for the shared thread-safe RPM rate limiter and NVIDIA provider."""
import threading
import time

from core.inference import providers
from core.inference.ratelimit import RateLimiter, limiter_for, reset_limiters


def test_rate_limiter_enforces_sliding_window():
    clock = [0.0]
    slept = []

    def fake_now():
        return clock[0]

    def fake_sleep(seconds):
        slept.append(seconds)
        clock[0] += seconds

    limiter = RateLimiter(rpm=2, window=60.0, now=fake_now, sleep=fake_sleep)
    assert limiter.acquire() == 0.0
    clock[0] = 10.0
    assert limiter.acquire() == 0.0
    assert limiter.available() == 0

    # Third call must wait until the first call (at t=0) leaves the 60s window.
    waited = limiter.acquire()
    assert waited == 50.0
    assert slept == [50.0]


def test_rate_limiter_zero_is_unlimited():
    limiter = RateLimiter(rpm=0)
    assert limiter.available() == -1
    for _ in range(100):
        assert limiter.acquire() == 0.0


def test_limiter_for_shares_instance_by_key():
    reset_limiters()
    a = limiter_for("nvidia:https://integrate.api.nvidia.com/v1", rpm=40)
    b = limiter_for("nvidia:https://integrate.api.nvidia.com/v1", rpm=40)
    c = limiter_for("groq:https://api.groq.com/openai/v1", rpm=30)
    assert a is b
    assert a is not c
    assert a.rpm == 40
    assert c.rpm == 30


def test_rate_limiter_thread_safety():
    limiter = RateLimiter(rpm=40, window=60.0)
    acquired = []
    lock = threading.Lock()

    def worker():
        limiter.acquire()
        with lock:
            acquired.append(time.monotonic())

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(acquired) == 20
    assert limiter.available() == 20


def test_nvidia_provider_configured_with_40_rpm():
    assert "nvidia" in providers.PROVIDERS
    nvidia = providers.PROVIDERS["nvidia"]
    assert nvidia.rpm == 40
    assert nvidia.key_env == "NVIDIA_API_KEY"
    assert "integrate.api.nvidia.com" in nvidia.base_url
