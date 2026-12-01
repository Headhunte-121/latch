"""
Images attached to messages. They are kept in the database with their chat, referred to
from messages by id, and loaded only when a message is sent to a model.
"""
import base64
from typing import Any, Dict, List, Optional

from core.storage.models import ChatMessage, ImageAttachment, QueuedMessage

MAX_IMAGE_BYTES = 5_000_000  # the page shrinks pictures before this matters
MAX_PER_MESSAGE = 4
MAX_PER_CHAT = 100
_SIGNATURES = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
               (b"GIF87a", "image/gif"), (b"GIF89a", "image/gif"))


def image_type(data: bytes) -> Optional[str]:
    """What the bytes really are, whatever the file was called."""
    for start, kind in _SIGNATURES:
        if data.startswith(start):
            return kind
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _reference(row: ImageAttachment) -> Dict[str, Any]:
    return {"id": row.id, "name": row.name, "media_type": row.media_type}


def save_image(db, session_id: str, name: str, data: bytes) -> Dict[str, Any]:
    """Keep an image for a chat. Raises ValueError saying why it cannot."""
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"An image must be under {MAX_IMAGE_BYTES // 1_000_000} MB.")
    kind = image_type(data)
    if not kind:
        raise ValueError("Only PNG, JPEG, GIF and WebP images can be attached.")
    kept = db.query(ImageAttachment.id).filter(ImageAttachment.session_id == session_id).count()
    if kept >= MAX_PER_CHAT:
        raise ValueError("This chat holds too many images. Start a new chat.")
    row = ImageAttachment(session_id=session_id, name=" ".join(name.split())[:100] or "image",
                          media_type=kind, data=data)
    db.add(row)
    db.commit()
    db.refresh(row)
    return _reference(row)


def load_image(db, session_id: str, image_id: int) -> Optional[ImageAttachment]:
    return db.query(ImageAttachment).filter(
        ImageAttachment.id == image_id, ImageAttachment.session_id == session_id).first()


def image_refs(db, session_id: str, ids: Any) -> List[Dict[str, Any]]:
    """The references a message stores for these images of this chat. Raises ValueError."""
    if ids in (None, []):
        return []
    if not isinstance(ids, list) or not all(type(item) is int for item in ids):
        raise ValueError("images must be a list of image numbers.")
    if len(ids) > MAX_PER_MESSAGE:
        raise ValueError(f"Attach at most {MAX_PER_MESSAGE} images to a message.")
    rows = [load_image(db, session_id, item) for item in ids]
    if not all(rows):
        raise ValueError("An attached image was not found in this chat. Attach it again.")
    return [_reference(row) for row in rows]


def delete_unused_image(db, session_id: str, image_id: int) -> bool:
    """Remove an image that no message uses. Returns False if it is used or unknown."""
    used = [row.metadata_json for row in db.query(ChatMessage).filter(
        ChatMessage.session_id == session_id, ChatMessage.role == "user")]
    used += [{"images": row.images} for row in db.query(QueuedMessage).filter(
        QueuedMessage.session_id == session_id)]
    if any(image.get("id") == image_id
           for meta in used for image in (meta or {}).get("images") or []):
        return False
    removed = db.query(ImageAttachment).filter(
        ImageAttachment.id == image_id, ImageAttachment.session_id == session_id).delete()
    db.commit()
    return bool(removed)


def has_images(messages: List[Dict[str, Any]]) -> bool:
    return any(message.get("images") for message in messages)


def without_images(messages: List[Dict[str, Any]], note: str) -> List[Dict[str, Any]]:
    """The messages with each one's images replaced by a note."""
    result = []
    for message in messages:
        if message.get("images"):
            message = {key: value for key, value in message.items() if key != "images"}
            message["content"] = f"{message['content']}\n\n{note}".strip()
        result.append(message)
    return result


def with_image_data(db, session_id: str,
                    messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The messages with each image's data, ready for a model."""
    result = []
    for message in messages:
        if message.get("images"):
            loaded = []
            for reference in message["images"]:
                row = load_image(db, session_id, reference["id"])
                if row:
                    loaded.append({**reference,
                                   "data": base64.b64encode(row.data).decode("ascii")})
            message = {**message, "images": loaded}
        result.append(message)
    return result
