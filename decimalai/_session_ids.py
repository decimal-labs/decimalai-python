"""The conversation a run belongs to, as the ``session_id`` its trace is filed under."""

from __future__ import annotations

import hashlib
from typing import Any, Optional
from uuid import UUID

#: The platform keeps this many characters of a session id. A longer one would cost the run.
_MAX_CHARS = 255


def session_id_of(*candidates: Any) -> Optional[str]:
    """The first of ``candidates`` that names a conversation, as text, or None.

    An id is text, a number or a UUID (a LangGraph ``thread_id`` can be any of them). One the
    platform has no room for keeps its start and ends in a hash of the whole, so two long ids
    that start alike stay two conversations.
    """
    for value in candidates:
        if isinstance(value, bool) or not isinstance(value, (str, int, UUID)):
            continue
        text = str(value).replace("\x00", "").encode("utf-8", "replace").decode("utf-8")
        if not text.strip():
            continue
        if len(text) > _MAX_CHARS:
            text = f"{text[:_MAX_CHARS - 17]}-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}"
        return text
    return None


def enclosing_session_id() -> Optional[str]:
    """The ``session_id`` the program gave the ``decimalai.start_trace()`` this run is in, or None."""
    try:
        from .generic import _get_current_trace

        return session_id_of(getattr(_get_current_trace(), "session_id", None))
    except Exception:
        return None
