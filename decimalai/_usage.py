"""Prompt-cache token counts in the convention LlmCallRecord keeps for a Claude call."""

from __future__ import annotations

import re
from typing import Any, Optional, Tuple

# DecimalAI adds the cache back for a Claude call, and tells one by the model's name alone: `claude-`
# at the start or after a `/`, `.` or `:`, as Bedrock, Vertex and the routers write it. Its server and
# its dashboard hold the same rule (pricing.py, callTokens.ts in the platform repo): change them
# together, or cached tokens are counted twice, or not at all.
_CLAUDE_NAME = re.compile(r"(?:.*[/.:])?claude-")


def counts_as_claude(model_name: Any) -> bool:
    """Whether DecimalAI adds a call's cache counts to its input: Claude's, by the model's name.

    The provider doesn't decide. A router's OpenAI-compatible API says ``openai`` for Claude, and
    other makers' models are served behind Anthropic's API.
    """
    return isinstance(model_name, str) and _CLAUDE_NAME.match(model_name.strip().lower()) is not None


def split_cached_input(
    model_name: Any,
    total_input: Optional[int],
    cache_read: Optional[int],
    cache_creation: Optional[int],
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """The three counts as LlmCallRecord keeps them, from an input count that includes the cache:
    taken apart for a Claude call (``anthropic_cache_split``), as they came for any other."""
    if counts_as_claude(model_name):
        return anthropic_cache_split(total_input, cache_read, cache_creation)
    return total_input, cache_read, cache_creation


def anthropic_cache_split(
    total_input: Optional[int],
    cache_read: Optional[int],
    cache_creation: Optional[int],
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """``(input_tokens, cache_read_tokens, cache_creation_tokens)`` for a Claude call whose
    input count already includes the cache.

    Anthropic bills a cached prompt in three parts, and LlmCallRecord keeps them the same way:
    ``input_tokens`` is the uncached remainder, and the cache read and the cache write sit
    apart from it, each at its own price. Most frameworks hand over one input count with the
    cache already in it: LangChain's ``usage_metadata``, OpenInference's spans and the OTel
    GenAI ones (Pydantic AI's among them), ADK's ``prompt_token_count``, and LiteLLM's and
    OpenRouter's ``prompt_tokens``. Recorded as it comes,
    that count bills every cached token at the full input price a second time.

    A total smaller than its own cache parts cannot include them, so it comes back as it was.
    """
    if total_input is None:
        return total_input, cache_read, cache_creation
    cached = (cache_read or 0) + (cache_creation or 0)
    if cached and total_input >= cached:
        return total_input - cached, cache_read, cache_creation
    return total_input, cache_read, cache_creation
