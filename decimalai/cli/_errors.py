"""What a call to DecimalAI that failed says in the terminal: a sentence, never a traceback."""

from __future__ import annotations

import httpx

from .._client import DecimalAPIError, DecimalQuotaExceededError, DecimalRateLimitError

#: What a call can fail with. Anything else is a mistake in this program, and keeps its traceback.
CALL_FAILED = (httpx.HTTPStatusError, httpx.TransportError, DecimalQuotaExceededError, DecimalRateLimitError)


def in_words(exc: BaseException) -> str:
    """The server's own words when it answered. httpx's end in a link to Mozilla's page about the status code."""
    if isinstance(exc, httpx.HTTPStatusError) and not isinstance(exc, DecimalAPIError):
        return str(DecimalAPIError(exc.response))
    return str(exc) or type(exc).__name__
