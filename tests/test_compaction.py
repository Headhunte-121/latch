from app import app
from core.storage.db import SessionLocal
from core.storage.models import ChatMessage


def test_removal_note_comes_before_the_kept_messages():
    client = app.test_client()
    headers = {"X-Session-ID": "compaction-order"}
    client.get("/api/session/info", headers=headers)
    db = SessionLocal()
    for number in range(5):
        db.add(ChatMessage(session_id="compaction-order", role="user", content=f"message {number}"))
        db.commit()
    db.close()

    result = client.post("/api/context/autocompact", headers=headers, json={"action": "compact_now"})
    assert result.get_json()["compacted"] is True

    history = client.get("/history", headers=headers).get_json()["history"]
    assert "3 earlier messages were deleted" in history[0]["content"]
    assert [m["content"] for m in history[1:]] == ["message 3", "message 4"]
