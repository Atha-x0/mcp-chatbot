import hashlib
import uuid


def hash_user_id(email_or_sub: str) -> str:
    """Return a short deterministic hash for a user identifier."""
    return hashlib.sha256(email_or_sub.strip().lower().encode("utf-8")).hexdigest()[:16]


def make_thread_id(user_hash: str) -> str:
    """Create a thread ID scoped to a user hash."""
    return f"{user_hash}:{uuid.uuid4()}"


def is_thread_owned_by(thread_id: str, user_hash: str) -> bool:
    """Return True if thread_id belongs to user_hash."""
    return bool(thread_id) and thread_id.startswith(f"{user_hash}:")
