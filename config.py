"""Where Latch listens."""
import os

HOST: str = os.environ.get("AGENT_HOST", "127.0.0.1")
PORT: int = int(os.environ.get("AGENT_PORT", "8080"))
