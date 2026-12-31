"""HTTP client for communicating with the Decimal platform."""

from __future__ import annotations

import json
import logging
import math
import random
import threading
import time
import urllib.parse
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional, cast
from uuid import UUID

import httpx

from ._config import checked_key, sdk_headers
from ._responses import (
    AgentListResponse,
    CreateAgentResponse,
    IngestionResult,
    IngestionSkipped,
    ManifestDiffResponse,
    ManifestListResponse,
    ManifestRegistrationResponse,
    RegressionCheckListResponse,
    RegressionCheckResponse,
    TraceDetailResponse,
    TraceListResponse,
    VerifyAuthResponse,
)
from .schema.trace import RunTrace

logger = logging.getLogger("decimalai")


def _q(value: Any) -> str:
    """Percent-encode a single dynamic URL path segment (including slashes)."""
    return urllib.parse.quote(str(value), safe="")

_MAX_RETRIES = 3
_DEFAULT_RETRY_DELAY = 1.0  # seconds; the first retry's ceiling, doubled per retry
_MAX_RETRY_DELAY = 8.0  # cap on any one retry's ceiling, before a Retry-After is added
_MAX_RETRY_WAIT = 30.0  # total sleep per request; never retry before Retry-After

# How many traces `buffer_trace` accumulates before auto-flushing — and, because
# `flush()` now hangs on to a batch the backend was merely too sick to accept,
# the ceiling on how many traces may be carried across failed flushes. One
# number on purpose: the buffer's steady state is a single batch, so "keep one
# batch" is the whole retention policy and there is nothing to tune.
_AUTO_FLUSH_THRESHOLD = 50

# Statuses that say "the request never reached the application, or the
# application is transiently unhealthy" — the payload is not implicated, so the
# same bytes can succeed a second later. These are what a Google Frontend / load
# balancer returns while a Cloud Run revision is restarting or has no healthy
# instance.
#
# 500 is deliberately NOT in this set. It means the application DID run and blew
# up part-way, so replaying a non-idempotent POST can double-write. Call sites
# that are safe to replay opt in with `idempotent=True`.
_RETRYABLE_STATUSES = frozenset({502, 503, 504})

# Cloudflare's own answers when it got nothing usable from the backend in time:
# 520 (an empty or unreadable reply), 522 (no connection) and 524 (no reply within
# 100 s). On 2026-12-03 api.decimal.ai gave 520s and 30-60 s waits from outside
# while Cloud Run's own clock showed every request answered in under 6 s. The
# requests mostly never reached the backend, and the same read sent again a moment
# later came back in 0.5 s.
#
# Unlike 502/503/504 these are retried only when the request is safe to send twice
# (`_SAFE_METHODS`, or `idempotent=True`): a 520 or 524 can follow a write the
# backend did apply, so replaying a POST could double-write.
_EDGE_RETRYABLE_STATUSES = frozenset({520, 522, 524})

# Reads: sending one again cannot change anything on the server.
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# The longest one try of a read waits for its answer. Cloud Run answers the SDK's
# reads in well under a second. On the morning above no request took 6 s inside
# Google, and in a sample of that week's request logs (Cloud Run keeps 5% of the
# successful ones) none of the reads sent through `_request_with_retry` took 10 s.
# A read still waiting at 15 s is stuck on the way, and a fresh try beats waiting
# out the client's whole 30 s. A smaller timeout given to the client, or a
# `timeout=` given to the call, is kept.
_SAFE_TRY_TIMEOUT_S = 15.0

# How many times a read that got no answer at all (a timeout, or the connection
# dropped before the reply) is sent again. With `_SAFE_TRY_TIMEOUT_S` a read that
# never gets an answer gives up after about 45 s, plus the backoff waits.
_MAX_NO_ANSWER_RETRIES = 2

# The longest a program waits for DecimalAI when it can go on without the answer:
# its agent's prompt while it holds a copy or a fallback, and storing the agent's
# version at the end of a run. In total, tries and waits together. An agent on
# 0.32 whose DecimalAI took its connections and never replied read its prompt for
# 47 s, and each run then held its answer 35 s more (95 s in LangChain, which asks
# three times), although the version is stored in the background either way.
_PROGRAM_WAIT_S = 5.0
# Of which for opening the connection: enough for one lost packet to be sent again
# (see `skill_router._HOT_PATH_CONNECT_S`).
_PROGRAM_CONNECT_S = 2.0
# How long after a registration that got no answer the next runs leave theirs to
# the background sender at once.
_REGISTER_LATER_S = 30.0
# With less than this left, another try isn't worth making.
_LEAST_TRY_S = 1.0

# How long `buffer_trace` stops triggering an AUTOMATIC flush after one failed
# retryably. Without it, a preserved buffer sits exactly AT
# `_AUTO_FLUSH_THRESHOLD`, so every single trace the caller records afterwards
# kicks off another full retry ladder (up to 1+2+4s of sleeping) on the caller's
# own thread — a backend outage would stall the user's agent instead of just
# delaying its traces. This is not a new backoff scheme: it is one more step of
# the existing one, i.e. the wait the next attempt would have started from.
_FLUSH_RETRY_COOLDOWN = _DEFAULT_RETRY_DELAY * (2 ** _MAX_RETRIES)  # 8.0s


def _parse_retry_after(value: Optional[str]) -> float:
    """Parse a ``Retry-After`` header into delta-seconds.

    Per RFC 7231 the value may be delta-seconds ("5")
    OR an HTTP-date ("Wed, 21 Oct 2025 07:28:00 GMT") — many proxies/CDNs/LBs
    (Cloudflare, nginx, GCP LB) emit the date form on 429. The old ``float(value)``
    raised an uncaught ValueError on the date form, defeating retry/backoff on
    every write path. Returns 0.0 on absent/unparseable (caller falls back to
    exponential backoff).
    """
    if not value:
        return 0.0
    try:
        seconds = float(value)
        return max(0.0, seconds) if math.isfinite(seconds) else 0.0
    except (TypeError, ValueError):
        pass
    try:
        from datetime import datetime, timezone
        from email.utils import parsedate_to_datetime
        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except Exception:
        return 0.0


def _backoff_delay(attempt: int, retry_after: float = 0.0) -> float:
    """How long to wait after failed attempt ``attempt`` (0-based) before the next.

    Capped exponential backoff with full jitter: the ceiling doubles per attempt
    (1 s, 2 s, 4 s, ... never above ``_MAX_RETRY_DELAY``) and the wait is drawn
    uniformly between zero and that ceiling. A ``Retry-After`` is a floor and the
    jitter goes on top of it, so the server's instruction is never cut short and
    a crowd told "come back in 2 s" does not come back in the same instant.

    The jitter is the point. The wait used to be exactly 1, 2 and 4 s, so every
    process refused in the same instant retried in the same instant. Cloud Run's
    "no available instance" 429 carries no Retry-After, and on 2026-10-19 a
    restart of the DecimalAI fleet sent 574 manifest registrations in ~30 minutes,
    most of them retries, while the backend's single instance stayed saturated.
    """
    ceiling = min(_MAX_RETRY_DELAY, _DEFAULT_RETRY_DELAY * (2 ** attempt))
    return retry_after + random.uniform(0.0, ceiling)


class _OuterLadder:
    """What `_request_with_retry` reports to a caller that runs its own ladder."""

    __slots__ = ("retry_after",)

    def __init__(self) -> None:
        # The longest Retry-After the platform sent while the ladder was open, so
        # the caller's next wait can honour it.
        self.retry_after = 0.0


# Set while a caller runs its OWN retry ladder around client calls (today the
# sender's refused-manifest ladder, `_config._ingest_when_manifest_lands`). Inside
# it `_request_with_retry` makes ONE attempt and leaves the waiting to that
# caller. Before this, every outer step re-ran the whole inner ladder: 5 steps x
# 4 attempts = 20 `POST /api/v1/manifests` for one held trace, and 60 through the
# LangChain adapter, whose re-registration wraps a ladder of its own in between.
# A ContextVar, so it covers only the thread that set it.
_outer_ladder: "ContextVar[Optional[_OuterLadder]]" = ContextVar(
    "decimalai_outer_ladder", default=None
)


@contextmanager
def _one_attempt_per_request() -> Iterator[_OuterLadder]:
    """Make each client request in this block a single attempt (see `_outer_ladder`)."""
    ladder = _OuterLadder()
    token = _outer_ladder.set(ladder)
    try:
        yield ladder
    finally:
        _outer_ladder.reset(token)


# The most time each request may take in all, tries and waits together, or None for the
# usual limits. Read here and by `SkillRouter._request`.
_time_limit: "ContextVar[Optional[float]]" = ContextVar("decimalai_time_limit", default=None)


@contextmanager
def _answer_within(seconds: float) -> Iterator[None]:
    """Give each request in this block ``seconds`` in all: somebody's program waits for it."""
    token = _time_limit.set(seconds)
    try:
        yield
    finally:
        _time_limit.reset(token)


# Set while a caller that has no use for a quick failure registers a version (see
# `DecimalAIClient.register_manifest`).
_patient: "ContextVar[bool]" = ContextVar("decimalai_patient", default=False)


@contextmanager
def _patiently() -> Iterator[None]:
    """Let `register_manifest` in this block take the time it needs: its caller wants the answer."""
    token = _patient.set(True)
    try:
        yield
    finally:
        _patient.reset(token)


# Warn-once latch. ``init(verify=True)`` caches the backend's
# ``require_manifest_on_ingest`` flag onto the global config; honoring the
# init() docstring, we surface an actionable warning at the source when a
# manual ingest omits ``manifest_id`` against a strict backend — instead of
# letting the caller hit a bare 400. Latched to once-per-process so a stream
# of mis-shaped traces can't spam the log.
_STRICT_MANIFEST_WARNED = False


def _warn_if_strict_manifest_missing(payload_has_manifest: bool) -> None:
    """Emit a one-time warning when the backend requires manifest_id and it's absent.

    No-op unless ``init(verify=True)`` cached ``require_manifest_on_ingest=True``
    (the default for prod backends is unset/False, so this stays silent there).
    """
    global _STRICT_MANIFEST_WARNED
    if payload_has_manifest or _STRICT_MANIFEST_WARNED:
        return
    from ._config import _config as _global_config

    if _global_config is None or not _global_config.backend_require_manifest_on_ingest:
        return
    _STRICT_MANIFEST_WARNED = True
    logger.warning(
        "Ingesting a trace without a manifest_id, but this backend requires one "
        "(require_manifest_on_ingest=True) — the server will reject it with a 400 "
        "'manifest_id is required'. Register a manifest first "
        "(decimalai.register_manifest(...)) and attach its id to the trace, or use "
        "a framework integration / the generic tracer, which register one "
        "automatically."
    )


def _outgoing_trace(payload: Any, trace: Any = None) -> Any:
    """A trace payload as it is sent: without its text under ``init(send_text=False)``, or when
    the run's own settings keep it out of traces."""
    from ._config import _sends_text

    if _sends_text() and not getattr(trace, "_keeps_text_out", False):
        return payload
    from ._session_ids import hashed_session_id
    from ._text_free import trace_without_text

    sent = trace_without_text(payload)
    if getattr(trace, "_framework_session_id", False) and sent.get("session_id"):
        sent["session_id"] = hashed_session_id(sent["session_id"])
    return sent


#: The platform refuses a request over 25 MB, and with it the whole run.
_LARGEST_TRACE_BYTES = 20 * 1024 * 1024


def _that_fits(payload: Any) -> Any:
    """A trace payload without its oldest model calls' inputs, when it is too large to be taken.

    Every call carries the conversation so far, so a long tool loop's run grows with the square of its
    length. The first call's input (what was asked) and the last one's (all that was said) stay.
    """
    calls = payload.get("llm_calls") if isinstance(payload, dict) else None
    if not isinstance(calls, list) or len(calls) < 3:
        return payload

    def size(value: Any) -> int:
        return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8", "replace"))

    over = size(payload) - _LARGEST_TRACE_BYTES
    if over <= 0:
        return payload
    kept, left_out = list(calls), 0
    for i in range(1, len(calls) - 1):
        if over <= 0:
            break
        if isinstance(calls[i], dict) and calls[i].get("rendered_input"):
            over -= size(calls[i]["rendered_input"])
            kept[i] = {**calls[i], "rendered_input": None}
            left_out += 1
    if left_out:
        logger.warning(
            "decimalai: the run of %r is too large to send whole, so it is stored without the input of "
            "%d of its %d model calls. The first and the last are whole.",
            payload.get("agent_name"), left_out, len(calls))
    return {**payload, "llm_calls": kept}


def _outgoing_manifest(payload: Any) -> Any:
    """A manifest payload as it is sent: prompts keep their hash, not their text, under
    ``init(send_text=False)``."""
    from ._config import _sends_text

    if _sends_text():
        return payload
    from ._text_free import manifest_without_text

    return manifest_without_text(payload)


def _scrub_text(value: Any) -> Any:
    """Make a serialized payload's text safe to send and to store.

    Two characters a Python ``str`` can hold would each cost the whole upload:

    - A lone UTF-16 surrogate (e.g. ``"\\ud800"``) cannot be encoded to UTF-8, so
      httpx's ``json=`` encoder (``ensure_ascii=False``) raises
      ``UnicodeEncodeError`` in the caller's process *before any request is sent*.
      It becomes the UTF-8 ``replace`` substitute.
    - A NUL (``"\\x00"``) is one Postgres can't store in text, so the platform refuses
      the run, or leaves it out of a batch. It is dropped, as the platform does
      with one in an imported skill.

    Operates on the serialized dict/list (never the caller's model), recurses into
    nested containers, and is a no-op for clean strings. Pairs with the
    server-side global backstop.
    """
    if isinstance(value, str):
        if "\x00" in value:
            value = value.replace("\x00", "")
        try:
            value.encode("utf-8")
            return value
        except UnicodeEncodeError:
            return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {_scrub_text(k): _scrub_text(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_text(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_scrub_text(v) for v in value)
    return value


def _skill_index() -> Any:
    """The working directory's index of installed skills, or None. Never raises."""
    try:
        from .skillpkg.identity import current_index

        return current_index()
    except Exception:  # noqa: BLE001 - identity enrichment must never cost a trace
        logger.debug("Could not read the project's skills lock; skill names are sent "
                     "as reported", exc_info=True)
        return None


def _with_skill_identity(payload: Dict[str, Any], index: Any) -> Dict[str, Any]:
    """``payload`` with the skills a native loader reported given their registry identity.

    A skill installed by ``decimalai skills`` is reported by its folder's name
    (``acme-refund-policy``), by Claude Code's plugin skill name
    (``decimalai-skills:acme-refund-policy``) or by its path, none of which the platform
    knows; ``decimalai.skillpkg.identity.translate_payload`` turns those into the registry
    name, skill id and version id the lock recorded. It is called here, on the traces the
    SDK built (``ingest_trace``, ``ingest_traces_batch``), and nowhere else: a payload the
    caller built (``ingest_raw_trace``) is sent as given.

    Never raises: on any failure the payload goes as it was.
    """
    if not index:
        return payload
    try:
        from .skillpkg.identity import translate_payload

        return translate_payload(payload, index=index)
    except Exception:  # noqa: BLE001 - identity enrichment must never cost a trace
        logger.debug("Skill identity translation failed; skill names are sent as "
                     "reported", exc_info=True)
        return payload


class DecimalRateLimitError(Exception):
    """Raised when the Decimal platform returns 429 after all retries are exhausted."""

    def __init__(self, retry_after: float = 0, message: str = ""):
        self.retry_after = retry_after
        super().__init__(message or f"Rate limit exceeded. Retry after {retry_after}s")


class DecimalQuotaExceededError(Exception):
    """Raised immediately when a plan quota is exhausted — never retried.

    A quota 429 and a rate-limit 429 share a status code but nothing else: a rate limit
    clears in seconds, a quota does not clear until the billing period rolls over. Retrying
    it cannot succeed, so the old behaviour (3 attempts with backoff, then a rate-limit
    error) burned wall-clock and then DROPPED the payload with a misleading message.

    The server marks the difference with an ``X-Quota-Exceeded`` header naming the
    dimension; ``resets_in_seconds`` on the body says when capacity returns. Deliberately
    NOT a subclass of DecimalRateLimitError — code that catches a rate limit to sleep and
    retry must not swallow this one.
    """

    def __init__(self, dimension: str = "", resets_in_seconds: int = 0,
                 plan: str = "", message: str = ""):
        self.dimension = dimension
        self.resets_in_seconds = resets_in_seconds
        self.plan = plan
        super().__init__(message or (
            f"Plan quota exhausted for {dimension!r}"
            + (f" on the {plan!r} plan" if plan else "")
            + (f"; resets in {resets_in_seconds}s" if resets_in_seconds else "")
            + ". Retrying will not help — upgrade the plan or wait for the period to roll over."
        ))


def refused_fields(body: Any) -> List[str]:
    """What a refused request had wrong, as "limit: Input should be …": the platform's
    ``detail`` only says "Request validation failed" and lists the fields beside it."""
    details = body.get("details") if isinstance(body, dict) else None
    errors = details.get("errors") if isinstance(details, dict) else None
    said = []
    for error in errors if isinstance(errors, list) else []:
        message = error.get("message") if isinstance(error, dict) else None
        if not isinstance(message, str) or not message:
            continue
        field = str(error.get("field") or "")
        for where in ("query.", "body.", "path."):
            field = field[len(where):] if field.startswith(where) else field
        message = message[len("Value error, "):] if message.startswith("Value error, ") else message
        said.append(f"{field}: {message}"[:300] if field else message[:300])
    return said[:5]


class DecimalAPIError(httpx.HTTPStatusError):
    """An HTTP error from the Decimal platform, enriched with the server's message.

    ``httpx.Response.raise_for_status()`` produces a generic message
    like ``"Client error '400 Bad Request' for url ..."`` and throws away the
    JSON body the server sent — so callers never see *why* a request failed
    (e.g. ``"manifest_id is required"``). This subclass extracts the server's
    ``detail`` / ``message`` and ``request_id`` and folds them into the error
    text, while remaining a :class:`httpx.HTTPStatusError` so existing
    ``except httpx.HTTPStatusError`` handlers keep working unchanged.
    """

    def __init__(self, response: "httpx.Response") -> None:
        self.status_code: int = response.status_code
        self.server_detail: Optional[str] = None
        self.server_code: Optional[str] = None
        self.request_id: Optional[str] = None

        # Pull a human message out of the JSON body, tolerating non-JSON
        # bodies (HTML error pages, plain text, empty) without masking the
        # original failure.
        try:
            body = response.json()
        except Exception:
            body = None

        if isinstance(body, dict):
            detail = body.get("detail")
            # FastAPI 422 detail is a list of validation errors — keep it readable.
            if isinstance(detail, (list, dict)):
                detail = json.dumps(detail)
            self.server_detail = (
                detail
                or body.get("message")
                or body.get("error")
            )
            # Server error envelope is {detail, code, request_id}: `code` is a
            # machine-readable error code (e.g. "validation_error"), NOT a
            # request id. Keep them in separate fields — folding `code` into
            # `request_id` (the old bug) mislabels the error code as a trace.
            self.server_code = body.get("code")
            self.request_id = body.get("request_id")

        # request_id is also exposed as a response header on this backend.
        if not self.request_id:
            self.request_id = response.headers.get("x-request-id")

        reason = (response.reason_phrase or "").strip()
        parts = [f"HTTP {self.status_code}"]
        if reason:
            parts[0] += f" {reason}"
        if self.server_detail:
            wrong = refused_fields(body)
            parts.append(str(self.server_detail) + (f": {'; '.join(wrong)}" if wrong else ""))
        else:
            # Fall back to the response text so something is always surfaced.
            text = (response.text or "").strip()
            if text:
                parts.append(text[:500])
        message = ": ".join(parts)
        suffix = []
        if self.server_code:
            suffix.append(f"code={self.server_code}")
        if self.request_id:
            suffix.append(f"request_id={self.request_id}")
        if suffix:
            message += f" ({', '.join(suffix)})"
        if self.status_code == 401:
            # The program usually holds two keys, and "Invalid API key" fits both.
            message += (
                "\nThis is your DecimalAI key (DECIMAL_API_KEY), not your model provider's. Copy it again, or make a "
                "new one, at https://app.decimal.ai/settings (Settings → API keys)."
            )

        super().__init__(message, request=response.request, response=response)


class AgentNotFoundError(DecimalAPIError):
    """A 404 from an agent-scoped route: this workspace has no such agent.

    Its own class because it is the ONE failure of ``agent_config()`` the caller
    can fix without leaving their editor — a typo, or a name that belongs to a
    different workspace than the key. Everything else (network, key, 5xx) is
    environmental, and a caller who wants to special-case the fixable one
    should not have to string-match a message. Still a
    :class:`DecimalAPIError`, so ``except httpx.HTTPStatusError`` keeps working.

    NOT raised for "the agent exists but has no prompt". That is a real state
    and comes back as ``system_prompt=None``; conflating the two is exactly the
    confusion the null contract on the read route exists to prevent.
    """

    def __init__(self, response: "httpx.Response", *, agent_name: str = "") -> None:
        super().__init__(response)
        self.agent_name = agent_name

        # An unmatched ROUTE and a missing AGENT are both 404, and they have
        # opposite fixes. FastAPI's unmatched-route body is exactly
        # `{"detail": "Not Found"}`, while every agent 404 on this router names
        # the agent — so the two are distinguishable, and guessing wrong sends
        # someone to rename an agent that was never the problem.
        detail = (self.server_detail or "").strip()
        if detail in ("", "Not Found"):
            hint = (
                "The server matched no route. This backend may predate agent "
                "prompts (it needs GET /api/v1/agents/{name}/prompt) — check "
                "the base URL, then the backend version. If both are current, "
                f"check that {agent_name!r} is the name in the dashboard."
            )
        else:
            hint = (
                f"Check the spelling of {agent_name!r} in the dashboard, and "
                "that your API key belongs to the same workspace. "
                "`decimalai init <name>` lists this workspace's agents."
            )
        self.args = (f"{self.args[0]}\n{hint}",)


def _raise_for_status(resp: "httpx.Response") -> None:
    """Like ``resp.raise_for_status()`` but surfaces the server's message.

    On a 4xx/5xx, re-raises a :class:`DecimalAPIError` (a subclass of
    ``httpx.HTTPStatusError``) carrying the server's ``detail``/``message`` and
    ``request_id``. Success responses pass through untouched.
    """
    if resp.is_success:
        return
    raise DecimalAPIError(resp)


def _retry_is_futile(exc: BaseException) -> bool:
    """True when calling the client again cannot help.

    For a caller that wraps a client call in an attempt loop of its own. A rate
    limit, a plan quota and any HTTP status but 500 leave `_request_with_retry`
    either after its own retries (429, 502, 503, 504; and Cloudflare's 520, 522,
    524 on a request safe to send twice) or as the server's verdict on the
    payload (4xx). A 520/522/524 on a write is not retried anywhere: it may have
    been applied. Calling again re-runs that whole ladder, so each outer
    attempt multiplied what a refusing platform received. A request that ran out of
    time has cost its caller the whole wait, and the next one would cost it again.
    What is left — a refused or dropped connection, a 500, anything unrecognised — is
    what the inner ladder does not retry, and an outer attempt is still worth
    something there.
    """
    if isinstance(exc, (DecimalRateLimitError, DecimalQuotaExceededError, httpx.TimeoutException)):
        return True
    return isinstance(exc, DecimalAPIError) and exc.status_code != 500


class DecimalAIClient:
    """Client for the Decimal platform API.

    Handles authentication, trace ingestion, and manifest registration.
    Can be used standalone or created automatically via ``decimalai.init()``.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.decimal.ai",
        timeout: float = 30.0,
    ):
        if isinstance(api_key, str):
            api_key = checked_key(api_key)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

        # Built by the shared builder so trace ingest identifies the SDK. Before
        # this change the dict set no User-Agent, so httpx supplied its own default
        # and every ingested trace arrived stamped `python-httpx/<x.y.z>` — the
        # transport's version, not the SDK's. That is why 285,660 production
        # traces could not be attributed to an SDK version.
        headers = sdk_headers(api_key)

        self._http = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
        )
        # The cap on one try of a read (see `_SAFE_TRY_TIMEOUT_S`). None keeps the
        # client's own timeout: an httpx.Timeout object or None was chosen on purpose.
        self._safe_try_timeout: Optional[float] = (
            min(float(timeout), _SAFE_TRY_TIMEOUT_S)
            if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and timeout > 0
            else None
        )
        self._trace_buffer: List[RunTrace] = []
        # Guards EVERY read and write of `_trace_buffer`, `_flush_cooldown_until`
        # and `_dropped_while_buffer_full`. Never held across the HTTP send:
        # `flush` SWAPS the buffer out under the lock and posts the detached
        # list, so a `buffer_trace` racing the in-flight request appends to a
        # fresh list instead of one that is about to be cleared.
        #
        # Both halves are load-bearing, and both were measured broken over 8
        # threads x 20 traces before this existed: without the lock two threads
        # crossing the auto-flush threshold together each called `flush()` on
        # the SAME list and the batch went twice (~5x write amplification);
        # without the swap, `flush` cleared the buffer AFTER the post, so every
        # trace appended during the request was destroyed unsent (~15% lost).
        # No shipped adapter reaches this path — they all use `_sender.submit` —
        # but this class documents `buffer_trace` as usable standalone, and a
        # documented API that loses data under concurrency is a defect whether
        # or not our own code is the caller.
        self._buffer_lock = threading.Lock()
        # Monotonic deadline before which `buffer_trace` will not auto-flush.
        # Set only when a flush fails in a way a later flush could still fix;
        # an explicit flush()/close()/atexit ignores it. See
        # `_preserve_buffer_after_failed_flush`.
        self._flush_cooldown_until: float = 0.0
        # Traces destroyed by the buffer cap since the last successful flush.
        # Counted rather than logged per trace, and reported once per flush.
        self._dropped_while_buffer_full: int = 0

    # ── Auth ────────────────────────────────────────────────────

    def verify_auth(self) -> VerifyAuthResponse:
        """Verify the API key and return project configuration."""
        resp = self._request_with_retry("GET", "/api/v1/auth/verify")
        _raise_for_status(resp)
        return cast(VerifyAuthResponse, resp.json())

    # ── Retry logic ────────────────────────────────────────────

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        idempotent: bool = False,
        no_raise_statuses: Optional[frozenset] = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Make an HTTP request, retrying the failures a retry can actually fix.

        Retries up to ``_MAX_RETRIES`` times on HTTP 429 and on the transient
        server-side statuses in ``_RETRYABLE_STATUSES`` (502/504 from a proxy,
        503 from a load balancer with no healthy instance). Each wait is
        `_backoff_delay`: a random draw under a ceiling of 1 s, 2 s, 4 s, on top
        of the ``Retry-After`` header when there is one — one ladder, shared by
        both. Total retry sleep is capped at 30 seconds. If the next
        server-directed wait exceeds that budget, raise instead of retrying too
        early. Inside `_one_attempt_per_request` there is one attempt and no
        sleep: the caller runs the ladder.

        ``idempotent=True`` adds 500 to that set. It is opt-in per call site
        because a 500 means the application ran and failed part-way, so blindly
        replaying a POST that writes can double-write. Trace ingest opts in:
        every trace carries a client-generated ``id``, so a replay either stores
        a trace that was never stored or is rejected as a duplicate (409
        ``trace_id_conflict`` on ``POST /traces``, a per-trace ``errors`` entry
        on ``POST /traces/batch``) — never a second copy.

        Until this change the loop returned or raised on EVERY non-429 status,
        so a 503 got zero retries and ``flush()`` then cleared the buffer: a
        single blip destroyed up to a full batch of traces. The DecimalAI
        fleet's own HTTP client had been retrying 5xx for months, which is why
        the internal numbers never showed the loss the SDK was taking.

        Requests that are safe to send twice also ride out Cloudflare failing to
        reach the backend (`_EDGE_RETRYABLE_STATUSES`):
        - Cloudflare's 520/522/524 join the retried statuses for reads (GET, HEAD,
          OPTIONS) and for calls marked ``idempotent=True``. They use the same
          ladder and budget as 502/503/504. A write gets the error as before.
        - Reads also get a timeout, or a connection dropped before the reply, sent
          again up to ``_MAX_NO_ANSWER_RETRIES`` times, and each try waits at most
          ``_SAFE_TRY_TIMEOUT_S``. The last failure raises the same httpx error as
          before. Writes still make one attempt at a timeout, because a write that
          timed out may have been applied.

        Inside `_answer_within` the whole call has a limit: a try gets what is left of it,
        and another is made only while enough is left. One that gets no answer is therefore
        the only one.
        """
        last_exc: Optional[httpx.HTTPStatusError] = None
        waited = 0.0
        ladder = _outer_ladder.get()
        max_retries = 0 if ladder is not None else _MAX_RETRIES
        safe = method.upper() in _SAFE_METHODS
        replayable = safe or idempotent
        safe_try_timeout = getattr(self, "_safe_try_timeout", None)
        if safe and "timeout" not in kwargs and safe_try_timeout is not None:
            kwargs["timeout"] = safe_try_timeout
        no_answer_retries = 0
        within_s = _time_limit.get()
        started = time.monotonic()

        def time_left() -> float:
            # The waits are counted too, for a test that doesn't really sleep.
            return math.inf if within_s is None else within_s - max(time.monotonic() - started, waited)

        def may_wait(delay: float) -> bool:
            return waited + delay <= _MAX_RETRY_WAIT and delay + _LEAST_TRY_S <= time_left()

        for attempt in range(max_retries + 1):  # 0, 1, 2, 3
            if within_s is not None:
                left = min(max(_LEAST_TRY_S, time_left()), safe_try_timeout or _SAFE_TRY_TIMEOUT_S)
                kwargs["timeout"] = httpx.Timeout(left, connect=min(left, _PROGRAM_CONNECT_S))
            try:
                resp = self._http.request(method, url, **kwargs)
            except (httpx.TimeoutException, httpx.RemoteProtocolError) as exc:
                # No answer at all. Only a read is sent again: the write may have landed.
                if (not safe or attempt >= max_retries
                        or no_answer_retries >= _MAX_NO_ANSWER_RETRIES):
                    raise
                delay = _backoff_delay(attempt)
                if not may_wait(delay):
                    raise
                no_answer_retries += 1
                logger.warning(
                    "No answer to %s %s (%s). Retrying in %.1fs (attempt %d/%d)",
                    method, url, type(exc).__name__, delay, attempt + 1, max_retries,
                )
                time.sleep(delay)
                waited += delay
                continue

            if resp.status_code == 429:
                # A plan quota is TERMINAL — it does not clear until the billing period rolls
                # over, so the retry loop below can only burn wall-clock: each 429 costs 3
                # attempts before the payload is dropped. Fail fast with an error that names
                # the exhausted dimension.
                quota_dimension = resp.headers.get("X-Quota-Exceeded")
                if quota_dimension:
                    body = {}
                    try:
                        parsed = resp.json()
                        detail = parsed.get("detail") if isinstance(parsed, dict) else None
                        body = detail if isinstance(detail, dict) else {}
                    except Exception:  # noqa: BLE001 — a malformed body must not mask the quota
                        body = {}
                    raise DecimalQuotaExceededError(
                        dimension=quota_dimension,
                        resets_in_seconds=int(body.get("resets_in_seconds") or 0),
                        plan=str(body.get("plan") or resp.headers.get("X-RateLimit-Plan") or ""),
                    )

                # 429 — parse Retry-After (delta-seconds OR HTTP-date) and maybe retry
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                if ladder is not None:
                    ladder.retry_after = max(ladder.retry_after, retry_after)
                delay = _backoff_delay(attempt, retry_after)

                last_exc = httpx.HTTPStatusError(
                    "429 Too Many Requests",
                    request=resp.request,
                    response=resp,
                )

                if attempt < max_retries and may_wait(delay):
                    logger.warning(
                        "Rate limited (429). Retrying in %.1fs (attempt %d/%d)",
                        delay, attempt + 1, max_retries,
                    )
                    time.sleep(delay)
                    waited += delay
                    continue

                raise DecimalRateLimitError(
                    retry_after=retry_after,
                    message=(
                        # Its own reason: "Too many failed authentication attempts" is a mistyped key, not a busy agent.
                        f"{DecimalAPIError(resp).server_detail or 'Rate limit exceeded'} "
                        f"(after {attempt} retries; the server says to wait {retry_after:g} s)"
                    ),
                )

            retryable = resp.status_code in _RETRYABLE_STATUSES or (
                idempotent and resp.status_code == 500
            ) or (replayable and resp.status_code in _EDGE_RETRYABLE_STATUSES)
            if retryable:
                # A load-balancer 503 rarely carries Retry-After, but honour it
                # when it does — same precedence and same ladder as the 429 path
                # above, so there is only ever one backoff scheme to reason about.
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                if ladder is not None:
                    ladder.retry_after = max(ladder.retry_after, retry_after)
                if attempt < max_retries:
                    delay = _backoff_delay(attempt, retry_after)
                    if not may_wait(delay):
                        _raise_for_status(resp)
                    logger.warning(
                        "Server error (HTTP %d) on %s %s. Retrying in %.1fs (attempt %d/%d)",
                        resp.status_code, method, url, delay, attempt + 1, max_retries,
                    )
                    time.sleep(delay)
                    waited += delay
                    continue

            # A caller that gives a status its own meaning (a conditional GET's
            # 304, a lookup's 404) gets the response back unraised, so it can
            # answer that status itself. Everything else keeps the old behaviour.
            if no_raise_statuses and resp.status_code in no_raise_statuses:
                return resp

            # Success, a 4xx, or a retryable 5xx whose attempts are spent. In the
            # failure cases _raise_for_status raises a DecimalAPIError carrying
            # the real status code — which is what lets flush() below tell a
            # transient 5xx apart from a payload the server will never accept.
            _raise_for_status(resp)
            return resp

        # Should never reach here, but satisfy type checker
        raise last_exc  # type: ignore[misc]

    # ── Trace ingestion ────────────────────────────────────────
    #
    # All trace ingestion methods consult `_should_send_traces()` first.
    # When the SDK is in `manifest_only` mode (DECIMALAI_MODE=manifest_only),
    # they no-op. This is the bouncer that makes the mode actually mean
    # something — framework integrations (LangChain/OpenAI Agents/etc.) can
    # fire callbacks freely without polluting the production trace store
    # with CI/test data.
    #
    # In short: manifest_only mode registers manifests but sends no traces.

    def _should_send_traces(self, method_name: str) -> bool:
        """Return False (and log once) when the SDK is in manifest_only mode."""
        from ._config import _is_manifest_only

        if _is_manifest_only():
            logger.debug(
                "Skipping %s — SDK is in manifest_only mode (DECIMALAI_MODE=manifest_only). "
                "Traces are deliberately not sent during CI manifest extraction.",
                method_name,
            )
            return False
        return True

    def ingest_trace(self, trace: RunTrace) -> IngestionResult:
        """Send a single trace to the platform.

        No-op when the SDK is in manifest_only mode (returns
        ``{"status": "skipped", ...}`` — see :class:`IngestionSkipped`).

        Skills reported by an installed folder's name, plugin skill name or path
        are sent with the registry identity the project's lock recorded (see
        ``_with_skill_identity``).
        """
        if not self._should_send_traces("ingest_trace"):
            skipped: IngestionSkipped = {"status": "skipped", "reason": "manifest_only_mode"}
            return skipped
        payload = _outgoing_trace(_with_skill_identity(
            _scrub_text(trace.model_dump(mode="json")), _skill_index()), trace)
        payload = _that_fits(payload)
        try:
            from .evidence import observe_trace
            observe_trace(self, trace)
        except Exception:
            pass  # Metadata collection never retries or changes the customer operation.
        _warn_if_strict_manifest_missing(bool(payload.get("manifest_id")))
        resp = self._request_with_retry(
            "POST", "/api/v1/traces", json=payload, idempotent=True
        )
        logger.debug("Ingested trace %s", trace.id)
        from . import _config, _run_line
        _config.delivered_runs[trace.agent_name] = str(trace.id)
        _run_line.run_stored(self, payload)
        return cast(IngestionResult, resp.json())

    def ingest_traces_batch(self, traces: List[RunTrace]) -> IngestionResult:
        """Send a batch of traces to the platform.

        No-op when the SDK is in manifest_only mode. Skill names are translated
        as in :meth:`ingest_trace`.
        """
        if not self._should_send_traces("ingest_traces_batch"):
            skipped: IngestionSkipped = {
                "status": "skipped",
                "reason": "manifest_only_mode",
                "skipped_count": len(traces),
            }
            return skipped
        index = _skill_index()
        payload = [
            _outgoing_trace(_with_skill_identity(_scrub_text(t.model_dump(mode="json")), index), t)
            for t in traces
        ]
        try:
            from .evidence import observe_trace
            for trace in traces:
                observe_trace(self, trace)
        except Exception:
            pass
        _warn_if_strict_manifest_missing(
            all(p.get("manifest_id") for p in payload) if payload else True
        )
        resp = self._request_with_retry(
            "POST", "/api/v1/traces/batch", json=payload, idempotent=True
        )
        logger.debug("Ingested %d traces", len(traces))
        return cast(IngestionResult, resp.json())

    def ingest_raw_trace(self, payload: Dict[str, Any]) -> IngestionResult:
        """Send a raw trace dict directly to the platform.

        No-op when the SDK is in manifest_only mode.

        No Pydantic validation — the backend validates the payload.
        Useful for custom pipelines, batch imports, and non-Python sources.
        The payload is sent as given: its skill names are not translated.
        """
        if not self._should_send_traces("ingest_raw_trace"):
            skipped: IngestionSkipped = {"status": "skipped", "reason": "manifest_only_mode"}
            return skipped
        # Raw payloads come from custom pipelines / non-Python sources, exactly
        # where lone UTF-16 surrogates are most likely — scrub them or httpx's
        # JSON encoder raises UnicodeEncodeError before the request is built.
        payload = _outgoing_trace(_scrub_text(payload))
        _warn_if_strict_manifest_missing(bool(payload.get("manifest_id")))
        resp = self._request_with_retry(
            "POST", "/api/v1/traces", json=payload, idempotent=True
        )
        logger.debug("Ingested raw trace")
        return cast(IngestionResult, resp.json())

    def ingest_raw_traces_batch(
        self, payloads: List[Dict[str, Any]]
    ) -> IngestionResult:
        """Send a batch of raw trace dicts to the platform.

        No-op when the SDK is in manifest_only mode.
        """
        if not self._should_send_traces("ingest_raw_traces_batch"):
            skipped: IngestionSkipped = {
                "status": "skipped",
                "reason": "manifest_only_mode",
                "skipped_count": len(payloads),
            }
            return skipped
        payloads = [_outgoing_trace(_scrub_text(p)) for p in payloads]
        _warn_if_strict_manifest_missing(
            all(p.get("manifest_id") for p in payloads) if payloads else True
        )
        resp = self._request_with_retry(
            "POST", "/api/v1/traces/batch", json=payloads, idempotent=True
        )
        logger.debug("Ingested %d raw traces", len(payloads))
        return cast(IngestionResult, resp.json())

    def buffer_trace(self, trace: RunTrace) -> None:
        """Buffer a trace for batched sending.

        No-op when the SDK is in manifest_only mode. Buffered traces would
        eventually be flushed, but in manifest_only mode we never want to
        send — short-circuiting here also avoids unbounded buffer growth
        from framework integrations that fire repeatedly during CI runs.

        The auto-flush is also suppressed for ``_FLUSH_RETRY_COOLDOWN`` after a
        flush failed retryably: a preserved buffer sits AT the threshold, so
        without the cooldown every subsequent trace would drag the caller's
        thread through another full retry ladder. An explicit ``flush()`` (or
        ``close()``, or the atexit hook) still tries immediately.

        That cooldown is the ONLY window in which the buffer can exceed
        ``_AUTO_FLUSH_THRESHOLD``, so the cap is enforced here too — a busy agent
        would otherwise grow it without limit for the length of an outage, and
        an unbounded buffer is its own bug.
        """
        if not self._should_send_traces("buffer_trace"):
            return
        with self._buffer_lock:
            self._trace_buffer.append(trace)
            if len(self._trace_buffer) < _AUTO_FLUSH_THRESHOLD:
                return
            if time.monotonic() < self._flush_cooldown_until:
                # The cooldown suppressed the flush, which is the ONLY way the
                # buffer exceeds the cap. Drop the OLDEST to hold the bound and
                # COUNT it rather than logging once per trace: a per-trace
                # warning through an outage is its own kind of damage. The
                # running total is reported on the next flush, either way.
                #
                # Trimmed under the lock, with the append: two threads that both
                # got here would otherwise each drop one for a single overflow.
                if len(self._trace_buffer) > _AUTO_FLUSH_THRESHOLD:
                    del self._trace_buffer[0]
                    self._dropped_while_buffer_full += 1
                return
        # OUTSIDE the lock — flush does network I/O, and it takes the lock
        # itself for the swap. Two threads arriving here together is fine and
        # is the point of the swap: the first takes the whole buffer, the
        # second finds it empty and returns without sending anything twice.
        self.flush()

    def _preserve_buffer_after_failed_flush(
        self, reason: str, batch: List[RunTrace],
    ) -> None:
        """Put an undelivered batch BACK for a later flush — bounded, and logged.

        For the failures a later flush could still fix. The bound is the other
        half of that promise: ``buffer_trace`` auto-flushes at
        ``_AUTO_FLUSH_THRESHOLD``, so a preserved buffer would otherwise grow
        without limit while a backend stayed down. Keep the
        ``_AUTO_FLUSH_THRESHOLD`` most RECENT traces — during an outage the ones
        someone is about to go looking for sit next to the symptom, not at the
        start of the incident — and say plainly how many were lost, because a
        dropped trace never comes back.

        ``batch`` is the list ``flush`` swapped out, so it goes back in FRONT of
        whatever arrived during the request: it is older, and "most recent" has
        to mean the same thing here as it does everywhere else.
        """
        with self._buffer_lock:
            merged = list(batch) + self._trace_buffer
            overflow = max(0, len(merged) - _AUTO_FLUSH_THRESHOLD)
            if overflow:
                del merged[:overflow]
                self._dropped_while_buffer_full += overflow
            self._trace_buffer = merged
            self._flush_cooldown_until = time.monotonic() + _FLUSH_RETRY_COOLDOWN
            kept, dropped = len(merged), self._dropped_while_buffer_full
        if dropped:
            logger.warning(
                "%s — preserving the %d most recent trace(s) for the next flush. "
                "The buffer is at its %d-trace cap, so %d trace(s) have been "
                "DROPPED since the last successful flush. They are gone.",
                reason, kept, _AUTO_FLUSH_THRESHOLD, dropped,
            )
        else:
            logger.warning(
                "%s — preserving %d buffered trace(s) for the next flush",
                reason, kept,
            )

    def _drop_buffer_after_failed_flush(self, exc: BaseException) -> None:
        """Give up on the in-flight batch for a failure no retry can fix.

        The batch itself is already detached — ``flush`` swapped it out before
        sending — so dropping it means simply not putting it back. Traces that
        arrived DURING the failed request stay: the server judged the bytes it
        was shown, and these are not those bytes. Before the swap this method
        cleared the whole buffer, which destroyed them too.

        A permanent trace loss, so it is also recorded on the background sender:
        ``export_status().last_error`` / ``last_send_error()`` is where a
        production health check looks, and the batch path used to drop traces
        without ever touching either — the same silence that made the original
        bug take weeks to notice. Mirrors ``otel._submit_or_send_inline``, which
        already records failures from a foreground send.
        """
        with self._buffer_lock:
            self._flush_cooldown_until = 0.0
            self._dropped_while_buffer_full = 0
        try:
            from . import _config

            _config._sender._record_failure(exc)
        except Exception:  # noqa: BLE001 — observability must never break flush
            logger.debug("Could not record the flush failure on the sender", exc_info=True)

    def flush(self) -> None:
        """Flush all buffered traces to the platform.

        The buffer is **preserved** for every failure a later flush could still
        fix: a rate limit (429, once ``_request_with_retry`` has exhausted its
        backoff), a server-side 5xx, and a transport error (DNS, connect, read
        timeout). None of those are a verdict on the payload. Clearing on them
        is what made a single 503 destroy traces permanently — and because
        ``buffer_trace`` auto-flushes at ``_AUTO_FLUSH_THRESHOLD``, the batch in
        hand when a blip arrived was usually a full one.

        The buffer is cleared when the failure is terminal: a 4xx (the server
        has judged these bytes and will judge them the same way forever), a plan
        quota (it does not clear until the billing period rolls over), and a
        local serialization failure. Holding a permanently-rejected batch would
        wedge every later trace behind it — an unbounded buffer is its own bug.

        SWAP, then send. The buffer is detached under the lock and the detached
        list is what goes over the wire, so a trace buffered during the request
        lands on a fresh list rather than one about to be cleared. Clearing
        AFTER the post is what destroyed ~15% of traces under 8 concurrent
        writers; two threads posting the same list is what sent the rest ~5x.

        Never raises: a failed flush must not take down the caller's agent.
        """
        with self._buffer_lock:
            batch = self._trace_buffer
            if not batch:
                return
            # A concurrent flush now finds an empty buffer and returns — one
            # batch, one POST, no matter how many callers arrive together.
            self._trace_buffer = []
        try:
            self.ingest_traces_batch(batch)
            with self._buffer_lock:
                self._flush_cooldown_until = 0.0
                dropped, self._dropped_while_buffer_full = (
                    self._dropped_while_buffer_full, 0,
                )
            if dropped:
                # Close the loop on the outage: the recovery log is the last
                # chance to say how much never made it, and it is the line
                # someone reads when the trace count looks short.
                logger.warning(
                    "Flush recovered, but %d trace(s) were dropped while the "
                    "buffer sat at its %d-trace cap during the failure.",
                    dropped, _AUTO_FLUSH_THRESHOLD,
                )
        except DecimalRateLimitError:
            self._preserve_buffer_after_failed_flush("Rate limited", batch)
        except DecimalAPIError as exc:
            # The one branch this whole change exists for. `status_code` is the
            # server's, not a guess: 5xx means "try again", 4xx means "these
            # bytes are the problem".
            if exc.status_code >= 500:
                self._preserve_buffer_after_failed_flush(
                    f"Server error (HTTP {exc.status_code}) after "
                    f"{_MAX_RETRIES} retries — {exc}",
                    batch,
                )
            else:
                # `len(batch)`, not `len(self._trace_buffer)`: the buffer is
                # already empty here (swapped out above), so reading it would
                # report "Failed to flush 0 traces" for a real loss.
                logger.exception(
                    "Failed to flush %d traces — the server rejected them with "
                    "HTTP %d, which a retry cannot fix. Dropping the batch.",
                    len(batch), exc.status_code,
                )
                self._drop_buffer_after_failed_flush(exc)
        except httpx.RequestError as exc:
            # Never reached the server at all (DNS, refused connection, read
            # timeout). Same reasoning as a 5xx: the payload is not implicated.
            self._preserve_buffer_after_failed_flush(
                f"Transport error ({type(exc).__name__}: {exc})",
                batch,
            )
        except Exception as exc:
            # Everything else — a quota (terminal until the billing period rolls
            # over), a serialization failure, a bug. Dropping is the honest
            # outcome; the log and export_status() carry the cause.
            logger.exception("Failed to flush %d traces", len(batch))
            self._drop_buffer_after_failed_flush(exc)

    # ── Trace queries ──────────────────────────────────────────

    def list_traces(
        self,
        limit: int = 20,
        offset: int = 0,
        status: Optional[str] = None,
        agent_name: Optional[str] = None,
    ) -> TraceListResponse:
        """List traces for the current project."""
        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status
        if agent_name:
            params["agent_name"] = agent_name
        resp = self._request_with_retry("GET", "/api/v1/traces", params=params)
        return cast(TraceListResponse, resp.json())

    def get_trace(self, trace_id: str | UUID) -> TraceDetailResponse:
        """Get a single trace with its full span tree."""
        resp = self._request_with_retry("GET", f"/api/v1/traces/{_q(trace_id)}")
        return cast(TraceDetailResponse, resp.json())

    # ── Agents ──────────────────────────────────────────────────

    def list_agents(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> AgentListResponse:
        """List all agents in the workspace."""
        resp = self._request_with_retry(
            "GET", "/api/v1/agents", params={"limit": limit, "offset": offset}
        )
        return cast(AgentListResponse, resp.json())

    def create_agent(
        self,
        agent_name: str,
        *,
        description: Optional[str] = None,
        system_prompt: Optional[str] = None,
        pack: Optional[str] = None,
        skill_ids: Optional[List[str]] = None,
    ) -> CreateAgentResponse:
        """Create an agent — the same call the dashboard's create form makes.

        ``pack`` with no ``system_prompt`` starts the agent on that pack's
        starter prompt as-is. ``skill_ids`` takes your own skills or public
        registry skills. One the server can't attach comes back in
        ``skills_failed`` (with the reason in ``skills_failed_detail``) instead
        of failing the create, so check it.

        Raises:
            DecimalAPIError: 400 for an invalid name or an unknown pack, 409
                when an agent with this name already exists.
        """
        body: Dict[str, Any] = {"agent_name": agent_name, "skill_ids": list(skill_ids or [])}
        if description is not None:
            body["description"] = description
        if system_prompt is not None:
            body["system_prompt"] = system_prompt
        if pack is not None:
            body["pack"] = pack
        # Not `idempotent=True`: a 500 means the create ran part-way. A replay
        # after a 502/504 that did land answers 409, which says the name is taken.
        resp = self._request_with_retry("POST", "/api/v1/agents", json=body)
        return cast(CreateAgentResponse, resp.json())

    def preview_agent_setup(self, agent_name: str, changes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """What applying ``changes`` to an agent would do — the dashboard's Review, writing nothing.

        ``changes`` are Review & apply ops, e.g. ``{"op": "add_skill", "skill_id": ...}`` or
        ``{"op": "set_prompt_text", "pack": "support"}``. A change that can't be made comes back
        as its ``problem`` (and in ``problems``), not as an error. Pass the result's
        ``base_fingerprint`` to :meth:`apply_agent_setup` so a change made meanwhile is refused.

        Raises:
            DecimalAPIError: 404 when there is no such agent, 422 for a malformed change.
        """
        quoted = urllib.parse.quote(str(agent_name), safe="")
        resp = self._request_with_retry(
            "POST", f"/api/v1/agents/{quoted}/setup/preview", json={"changes": changes}, idempotent=True,
        )
        return cast(Dict[str, Any], resp.json())

    def apply_agent_setup(
        self,
        agent_name: str,
        changes: List[Dict[str, Any]],
        *,
        base_fingerprint: Optional[str] = None,
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Apply ``changes`` to an agent in one transaction, recorded as one config version.

        Raises:
            DecimalAPIError: 409 when the agent changed since ``base_fingerprint`` was read,
                422 when a change can't be made (nothing is applied), 403 without the editor role.
        """
        quoted = urllib.parse.quote(str(agent_name), safe="")
        body: Dict[str, Any] = {"changes": changes}
        if base_fingerprint is not None:
            body["base_fingerprint"] = base_fingerprint
        if note is not None:
            body["note"] = note
        # Not `idempotent=True`: a 500 may have applied. With a base_fingerprint, a replay after a
        # 502/504 that did land answers 409 (the fingerprint moved) instead of applying twice.
        resp = self._request_with_retry("POST", f"/api/v1/agents/{quoted}/setup/apply", json=body)
        return cast(Dict[str, Any], resp.json())

    def get_agent_prompt(
        self,
        agent_name: str,
        *,
        version: Optional[int] = None,
        if_none_match: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """The agent's configured system prompt. Backs :func:`decimalai.agent_config`.

        Deliberately its OWN endpoint rather than a scan of ``list_agents()``:
        passing a ``limit`` there activates a truncating pagination path whose
        ordering puts manifest-only agents LAST, so the never-traced,
        UI-created agent this feature exists to serve is the first one dropped —
        and reported as "no such agent".

        Args:
            agent_name: URL-quoted here, so a name needing escaping still
                addresses the right agent instead of a mangled path.
            version: Read one historical version instead of the effective one.
            if_none_match: A previously seen ``content_hash``. The route
                answers 304 when it still matches; this method then returns
                ``None`` — "unchanged", distinct from a payload whose
                ``system_prompt`` is ``None`` ("no prompt set"). Only useful to
                a caller polling for edits; ``agent_config()`` never sends it,
                because a cache is what would break the no-redeploy property it
                is sold on.

        Raises:
            AgentNotFoundError: 404 — no such agent in this workspace (or a
                backend with no prompt route at all; the message says which).
            DecimalAPIError: any other 4xx/5xx, including the 409 an
                unresolvable pin produces.
        """
        quoted = urllib.parse.quote(str(agent_name), safe="")
        params: Dict[str, Any] = {}
        if version is not None:
            params["version"] = version
        headers = {"If-None-Match": if_none_match} if if_none_match else None

        # `_request_with_retry`, not a bare `_http.get`. This is the most
        # availability-critical read in the SDK — a generated agent makes it at
        # import, in a worker's boot path — and it was the one call that skipped
        # the retry ladder, so a single 503 from a load balancer with no healthy
        # instance (exactly what `_RETRYABLE_STATUSES` exists for) crashed the
        # process. In a container that is a crash loop, not a blip.
        # 304 and 404 are answered below, so they are handed back unraised.
        resp = self._request_with_retry(
            "GET",
            f"/api/v1/agents/{quoted}/prompt",
            params=params,
            headers=headers,
            no_raise_statuses=frozenset({304, 404}),
        )
        # 304 is not `is_success`, so it has to be answered before
        # `_raise_for_status` turns a correct conditional response into an error.
        if resp.status_code == 304:
            return None
        if resp.status_code == 404:
            raise AgentNotFoundError(resp, agent_name=str(agent_name))
        _raise_for_status(resp)
        return cast(Dict[str, Any], resp.json())

    def set_always_include(
        self, agent_name: str, skill: str, always_include: bool = True,
    ) -> Dict[str, Any]:
        """Put a skill's full text into every run of one agent, or stop (D-C).

        ``skill`` is the skill's name or id; it must be assigned to the agent. Idempotent:
        a repeat answers ``changed: False``. See :meth:`SkillRouter.set_always_include`.

        Raises:
            DecimalAPIError: a 4xx/5xx, including the 404 for a skill not assigned to
                the agent, or a backend without the route.
        """
        path = (f"/api/v1/agents/{urllib.parse.quote(str(agent_name), safe='')}"
                f"/skills/{urllib.parse.quote(str(skill), safe='')}/always-include")
        resp = self._request_with_retry(
            "PUT", path, json={"always_include": bool(always_include)}, idempotent=True,
        )
        _raise_for_status(resp)
        return cast(Dict[str, Any], resp.json())

    # ── Manifest registration ─────────────────────────────────

    def register_manifest(self, manifest: Any) -> ManifestRegistrationResponse:
        """Register a manifest snapshot with the platform.

        Args:
            manifest: A ManifestSnapshot (from decimalai.schema.manifest).

        Returns:
            Registration response with manifest_id and compatibility info.

        Every adapter calls this on the program's own thread before it hands the run's
        answer back, and has the background sender store the version when this fails. So
        there it waits ``_PROGRAM_WAIT_S`` at most, and not at all while DecimalAI is known
        not to answer. The sender (`_one_attempt_per_request`), a CI step and
        ``decimalai.register_manifest()`` (`_patiently`) have nothing else to go by, and wait.
        """
        payload = _outgoing_manifest(_scrub_text(manifest.model_dump(mode="json")))

        # `_request_with_retry`, not a bare `_http.post` — the same fix as the
        # agent-prompt read above, for the same reason.
        #
        # This is the FIRST call `flush_manifest_for_ci` makes, and that helper
        # exists to be run from someone else's CI. A bare post has no 429 ladder
        # at all, so one rate-limited response is an unhandled DecimalAPIError
        # that fails their build on its first request. It is not hypothetical:
        # decimal-labs/regression-check's own dogfood job failed this way on two
        # consecutive runs (2026-09-03) while the backend was shedding load —
        # `DecimalAPIError: HTTP 429 Too Many Requests: Rate exceeded.` straight
        # out of `register_manifest`.
        #
        # Registration is keyed on the manifest hash and answers "created" or
        # "existing", so replaying it is safe. `idempotent=True` is deliberately
        # NOT set: that flag only adds 500 to the retry set, and a 500 here means
        # the write may have partly happened. 429 and the transient 502/503/504
        # are retried without it, which is the whole gap being closed.
        from ._config import _is_manifest_only

        if _outer_ladder.get() is None and not _patient.get() and not _is_manifest_only():
            resp = self._register_while_a_run_waits(payload)
        else:
            resp = self._request_with_retry("POST", "/api/v1/manifests", json=payload)
        _raise_for_status(resp)
        logger.debug("Registered manifest %s (hash=%s)", manifest.id, manifest.manifest_hash)
        return cast(ManifestRegistrationResponse, resp.json())

    #: Until then (`time.monotonic`), no run waits to have its version stored.
    _registers_later_until = 0.0

    def _register_while_a_run_waits(self, payload: Dict[str, Any]) -> httpx.Response:
        """One short registration. After one that got no answer, the next runs don't wait for
        theirs, nor does one that starts while skill routing knows the host to be silent."""
        from . import skill_router

        host = skill_router._hot_path_breakers.for_host(self.base_url)
        if time.monotonic() < self._registers_later_until or host.is_open():
            raise httpx.ReadTimeout("DecimalAI gave no answer a moment ago, so this run didn't wait for one")
        try:
            with _answer_within(_PROGRAM_WAIT_S):
                resp = self._request_with_retry("POST", "/api/v1/manifests", json=payload)
        except httpx.TransportError as exc:
            host.record_failure(exc)
            if isinstance(exc, httpx.TimeoutException):
                self._registers_later_until = time.monotonic() + _REGISTER_LATER_S
            raise
        host.record_reachable()
        return resp

    def list_manifests(
        self,
        limit: int = 20,
        offset: int = 0,
        agent_name: Optional[str] = None,
    ) -> ManifestListResponse:
        """List manifests from the platform."""
        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if agent_name:
            params["agent_name"] = agent_name
        resp = self._request_with_retry("GET", "/api/v1/manifests", params=params)
        return cast(ManifestListResponse, resp.json())

    def get_manifest(
        self, manifest_id: str,
    ) -> Dict[str, Any]:
        """Get a single manifest with full component details."""
        resp = self._request_with_retry("GET", f"/api/v1/manifests/{_q(manifest_id)}")
        return resp.json()

    def diff_manifest(
        self, manifest_id: str,
    ) -> ManifestDiffResponse:
        """Get a diff between this manifest and its predecessor (parent).

        Returns:
            An envelope ``{"diff": <ManifestDiff | None>}``. The structural diff
            lives under the ``"diff"`` key (with ``changed_surfaces`` and
            ``summary``); ``diff`` is ``None`` with a ``"message"`` when there is
            no parent to compare against, and ``None`` with
            ``"verdict": "self_comparison"`` on a self-diff. Read
            ``result["diff"]["changed_surfaces"]``, not ``result[...]`` directly.
        """
        resp = self._request_with_retry("GET", f"/api/v1/manifests/{_q(manifest_id)}/diff")
        return cast(ManifestDiffResponse, resp.json())

    # ── Regression Check ─────────────────────────────────────────

    def run_regression_check(
        self,
        agent_name: str,
        candidate_manifest_id: str,
        pr_context: Optional[Dict[str, Any]] = None,
        trace_window_days: int = 30,
        dry_run: bool = False,
        source: Optional[str] = None,
    ) -> RegressionCheckResponse:
        """Run a manifest impact analysis for a candidate manifest.

        The backend computes the structural diff vs the agent's baseline
        manifest and returns a severity-classified impact report (which
        historical traces will break, may behave differently, or are
        unaffected).

        Args:
            agent_name: Agent name (matches the value passed to decimalai.init()).
            candidate_manifest_id: Manifest ID returned by flush_manifest_for_ci().
            pr_context: Optional PR metadata dict (repo, pr_number, branch,
                commit_sha). Persisted with the regression check for traceability.
            trace_window_days: How far back to look for affected traces.

        Returns:
            Impact report dict with verdict, severity counts, and per-surface
            impact entries. See ``RegressionCheckResponse`` in
            ``decimalai._responses`` for the full schema.
        """
        payload: Dict[str, Any] = {
            "agent_name": agent_name,
            "candidate_manifest_id": candidate_manifest_id,
            "trace_window_days": trace_window_days,
        }
        if pr_context:
            payload["pr_context"] = pr_context
        # 048: explicit source attribution. The CLI passes source="cli";
        # direct SDK callers can override, otherwise the backend defaults
        # to "api" (or "github_action" when pr_context is set).
        if source is not None:
            payload["source"] = source

        params: Dict[str, Any] = {}
        if dry_run:
            params["dry_run"] = "true"

        resp = self._http.post("/api/v1/regression-check", json=payload, params=params)
        _raise_for_status(resp)
        return cast(RegressionCheckResponse, resp.json())

    def get_regression_check(self, regression_check_id: str) -> RegressionCheckResponse:
        """Fetch a previously-run regression check by ID."""
        resp = self._request_with_retry("GET", f"/api/v1/regression-check/{_q(regression_check_id)}")
        return cast(RegressionCheckResponse, resp.json())

    def list_regression_checks(
        self,
        agent_name: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> RegressionCheckListResponse:
        """List regression checks for an agent, most recent first."""
        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if agent_name:
            params["agent_name"] = agent_name
        resp = self._request_with_retry("GET", "/api/v1/regression-check", params=params)
        return cast(RegressionCheckListResponse, resp.json())

    # ── Eval Scores ──────────────────────────────────────────────

    def push_eval_scores(
        self,
        trace_id: str | UUID,
        source: str,
        scores: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Push external evaluation scores to a trace.

        Args:
            trace_id: The trace to attach scores to.
            source: Origin of the scores (e.g., "deepeval", "langsmith", "custom").
            scores: List of score dicts, each with at least "name" and "score".
                    Optional fields: "passed", "reason", "category".
            metadata: Optional source-specific metadata (e.g., a ``source_label``
                display name, run_id, metric version). Forwarded to the backend
                ``metadata`` field, which reads ``source_label`` to override the
                source's display name.

        Returns:
            Ingestion response with stored score count.

        Example::

            client.push_eval_scores(
                trace_id="abc123",
                source="deepeval",
                scores=[
                    {"name": "correctness", "score": 0.92, "reason": "Accurate"},
                    {"name": "faithfulness", "score": 0.85},
                ],
            )
        """
        payload: Dict[str, Any] = {"source": source, "scores": scores}
        if metadata:
            payload["metadata"] = metadata
        resp = self._request_with_retry(
            "POST", f"/api/v1/traces/{_q(trace_id)}/eval-scores", json=_scrub_text(payload),
        )
        logger.debug("Pushed %d eval scores to trace %s", len(scores), str(trace_id)[:8])
        return resp.json()

    def register_evals(
        self,
        evals: List[Any],
        agent_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Register SDK-defined @eval functions with the platform.

        Tells the backend "these named evaluators exist in user code" so the
        UI can surface them in the evaluator list before any scores arrive.
        Idempotent — safe to call repeatedly. Fail-open: returns an empty
        result on transport errors instead of raising.

        Args:
            evals: List of DecimalEval (or compatible) instances. Each must
                expose ``to_registration_dict(agent_name=...)``.
            agent_name: Optional agent scope. If None, the registration is
                org-wide (visible across all agents).

        Returns:
            The backend's registration response, or {"registered": [], "total": 0}
            on failure.
        """
        items = []
        for ev in evals:
            try:
                items.append(ev.to_registration_dict(agent_name=agent_name))
            except AttributeError:
                logger.debug(
                    "register_evals: skipping %r — no to_registration_dict()",
                    ev,
                )

        if not items:
            return {"registered": [], "total": 0}

        try:
            resp = self._request_with_retry(
                "POST",
                "/api/v1/evaluators/register",
                json={"evaluators": items},
            )
            logger.debug(
                "Registered %d SDK evaluator(s) with platform", len(items),
            )
            return resp.json()
        except Exception as e:
            logger.warning(
                "register_evals failed (%s: %s) — evals will still emit "
                "scores but may not appear in UI until first trace lands",
                type(e).__name__,
                e,
            )
            return {"registered": [], "total": 0}

    # ── Evaluator config (deterministic + LLM judge templates) ──

    def list_evaluators(
        self,
        agent_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """List configured evaluators (server-managed) for an agent or workspace.

        Args:
            agent_name: If provided, list only evaluators attached to this agent.

        Returns:
            ``{"evaluators": [...]}`` — each entry has id, name, eval_type,
            category, enabled, etc.
        """
        params: Dict[str, Any] = {}
        if agent_name:
            params["agent_name"] = agent_name
        resp = self._request_with_retry("GET", "/api/v1/evaluators", params=params)
        return resp.json()

    def list_evaluator_templates(self) -> Dict[str, Any]:
        """List available evaluator templates (pre-built deterministic / LLM judges).

        Returns:
            ``{"templates": [...], "categories": {...}}``.
        """
        resp = self._request_with_retry("GET", "/api/v1/evaluators/templates")
        return resp.json()

    def add_evaluator(
        self,
        *,
        agent_name: Optional[str] = None,
        template_id: Optional[str] = None,
        name: Optional[str] = None,
        eval_type: Optional[str] = None,
        category: Optional[str] = None,
        prompt_template: Optional[str] = None,
        threshold: Optional[float] = None,
        display_name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Configure a new evaluator for an agent (or workspace-wide).

        Two modes:

        - **Template-based** — pass ``template_id`` (e.g. ``"skill_output_check"``
          or ``"helpfulness"``) to instantiate a pre-built evaluator.
        - **Custom** — pass ``name``, ``eval_type`` (``"deterministic"`` |
          ``"llm_judge"``), and for LLM judges, a ``prompt_template`` containing
          ``{input}`` / ``{output}`` placeholders.

        Args:
            agent_name: Agent to attach this evaluator to. Omit for workspace-wide.
            template_id: Pre-built template ID — overrides custom fields.
            name: Evaluator name (required if no template_id).
            eval_type: ``"deterministic"`` or ``"llm_judge"``.
            category: ``"quality"``, ``"safety"``, ``"rag"``, ``"agentic"``, ``"custom"``.
            prompt_template: Rubric prompt for LLM judges.
            threshold: Pass threshold (default 0.5).
            display_name: Human-readable name shown in the dashboard.
            description: One-line explanation of what this evaluator checks.
        """
        payload: Dict[str, Any] = {}
        if agent_name:
            payload["agent_name"] = agent_name
        if template_id:
            payload["template_id"] = template_id
        if name:
            payload["name"] = name
        if eval_type:
            payload["eval_type"] = eval_type
        if category:
            payload["category"] = category
        if prompt_template:
            payload["prompt_template"] = prompt_template
        if threshold is not None:
            payload["threshold"] = threshold
        if display_name:
            payload["display_name"] = display_name
        if description:
            payload["description"] = description

        resp = self._request_with_retry("POST", "/api/v1/evaluators", json=payload)
        return resp.json()

    def remove_evaluator(self, evaluator_id: str) -> Dict[str, Any]:
        """Remove an evaluator by id."""
        resp = self._request_with_retry("DELETE", f"/api/v1/evaluators/{_q(evaluator_id)}")
        return resp.json()

    def get_eval_scores(self, trace_id: str | UUID) -> Dict[str, Any]:
        """Get all evaluation scores (quality + compatibility) for a trace.

        Returns:
            Dict with quality_scores, compatibility_scores, and aggregates.
        """
        resp = self._request_with_retry("GET", f"/api/v1/traces/{_q(trace_id)}/eval-scores")
        return resp.json()

    def get_eval_breakdown(self, trace_id: str | UUID) -> Dict[str, Any]:
        """Get the full eval breakdown with provenance for a trace.

        Returns scores grouped by source (Manifest Diff, DeepEval, LangSmith,
        Custom, etc.) with icons, labels, badge colors, and decision reasons
        explaining how the final verdict was computed.

        Returns:
            Dict with eval_verdict, quality_avg, compat_avg, source_groups,
            and decision_reasons.

        Example::

            breakdown = client.get_eval_breakdown("trace-123")
            print(breakdown["eval_verdict"])  # "keep" / "drop" / ...
            for group in breakdown["source_groups"]:
                print(f"{group['source_label']}: {group['source_avg']}")
                for score in group["scores"]:
                    print(f"  {score['name']}: {score['score']}")
        """
        resp = self._request_with_retry("GET", f"/api/v1/traces/{_q(trace_id)}/eval-breakdown")
        return resp.json()

    def get_decision(self, trace_id: str | UUID) -> Dict[str, Any]:
        """Compute and get the unified verdict for a trace.

        Returns:
            Dict with verdict (keep/repair/replay/drop), quality_avg,
            compat_avg, and per-score breakdowns.
        """
        resp = self._request_with_retry(
            "POST", f"/api/v1/traces/{_q(trace_id)}/decision",
        )
        return resp.json()

    def batch_decision(
        self,
        trace_ids: Optional[List[str]] = None,
        manifest_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Batch compute unified verdicts for multiple traces.

        Args:
            trace_ids: Specific trace IDs to score.
            manifest_id: Score all traces from this manifest (alternative to trace_ids).

        Returns:
            Dict with decisions list, total count, and verdict_counts breakdown.
        """
        payload: Dict[str, Any] = {}
        if trace_ids:
            payload["trace_ids"] = trace_ids
        if manifest_id:
            payload["manifest_id"] = manifest_id

        resp = self._request_with_retry(
            "POST", "/api/v1/traces/batch-decision", json=payload,
        )
        return resp.json()

    def get_eval_stats(
        self,
        agent_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get aggregate evaluation statistics.

        Returns:
            Dict with total_evaluated, pass_rate, verdict_breakdown, avg_quality.
        """
        params: Dict[str, Any] = {}
        if agent_name:
            params["agent_name"] = agent_name
        resp = self._request_with_retry("GET", "/api/v1/traces/eval/stats", params=params)
        return resp.json()

    def annotate_trace(
        self,
        trace_id: str | UUID,
        notes: Optional[str] = None,
        *,
        label: Optional[str] = None,
        rating: Optional[int] = None,
        correctness: Optional[str] = None,
        error_categories: Optional[List[str]] = None,
        corrected_output: Optional[str] = None,
        tags: Optional[List[str]] = None,
        score: Optional[float] = None,
        flagged_for_review: Optional[bool] = None,
        add_to_dataset: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Add a human annotation to a trace.

        Mirrors the backend ``CreateAnnotationRequest``. Annotations are
        trace-scoped. Provide at least one of: ``label``
        (``thumbs_up``/``thumbs_down``/``needs_correction``), ``rating`` (1-5),
        ``correctness`` (``correct``/``partial``/``incorrect``),
        ``error_categories``, ``corrected_output``, ``tags``, ``notes``, or
        ``score`` (0..1). ``flagged_for_review`` and ``add_to_dataset`` are
        side-flags that don't count as content on their own.

        Args:
            trace_id: The trace to annotate.
            notes: Free-text note.
            label, rating, correctness, error_categories, corrected_output,
            tags, score, flagged_for_review, add_to_dataset: see above.

        Returns:
            The created annotation (id, timestamp, and the fields you set).
        """
        candidates: Dict[str, Any] = {
            "label": label,
            "rating": rating,
            "correctness": correctness,
            "error_categories": error_categories,
            "corrected_output": corrected_output,
            "tags": tags,
            "notes": notes,
            "score": score,
            "flagged_for_review": flagged_for_review,
            "add_to_dataset": add_to_dataset,
        }
        payload: Dict[str, Any] = {k: v for k, v in candidates.items() if v is not None}
        # The backend requires at least one substantive field (the two flags
        # don't count); fail locally with a clear error instead of a 422.
        _substantive = {
            "label", "rating", "correctness", "error_categories",
            "corrected_output", "tags", "notes", "score",
        }
        if not (_substantive & payload.keys()):
            raise ValueError(
                "annotate_trace() needs at least one of: label, rating, "
                "correctness, error_categories, corrected_output, tags, notes, score."
            )
        resp = self._request_with_retry(
            "POST", f"/api/v1/traces/{_q(trace_id)}/annotations", json=payload,
        )
        logger.debug("Annotated trace %s", str(trace_id)[:8])
        return resp.json()

    # ── Datasets ──────────────────────────────────────────────

    def list_datasets(
        self,
        limit: int = 20,
        offset: int = 0,
        agent_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """List the workspace's datasets, or only those targeting ``agent_name``."""
        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if agent_name:
            params["agent_name"] = agent_name
        resp = self._request_with_retry("GET", "/api/v1/datasets", params=params)
        return resp.json()

    def get_dataset(
        self, dataset_id: str,
    ) -> Dict[str, Any]:
        """Get a dataset with its version history."""
        resp = self._request_with_retry("GET", f"/api/v1/datasets/{_q(dataset_id)}")
        return resp.json()

    def resolve_version_id(
        self,
        dataset_id: str,
        version: Optional[str] = None,
    ) -> str:
        """Resolve a version specifier to a concrete version ID.

        Supports:
            - ``None`` or ``"latest"`` → resolves to the current (latest) version
            - ``"v3"`` or ``"3"`` → resolves by version number
            - A full version UUID → returned as-is

        Args:
            dataset_id: The dataset to look up.
            version: Version specifier (None, "latest", "v3", "3", or UUID).

        Returns:
            The resolved version ID string.

        Raises:
            ValueError: If the version specifier cannot be resolved.
        """
        # Full UUID — return as-is. Parse strictly so human-friendly labels
        # that merely look UUID-ish (e.g. "release-1", "prod-2026") fall
        # through to the "vN"/number resolution path instead of being sent to
        # the backend verbatim (which would 404 opaquely).
        if version:
            try:
                UUID(version)
                return version
            except (ValueError, AttributeError):
                pass

        ds = self.get_dataset(dataset_id)

        # Latest / default
        if not version or version.lower() == "latest":
            current = ds.get("current_version_id")
            if current:
                return current
            # Fallback: pick the highest version_number from versions list
            versions = ds.get("versions", [])
            if not versions:
                raise ValueError(
                    f"Dataset {dataset_id} has no versions. "
                    f"Build one first with client.build_dataset()."
                )
            latest = max(versions, key=lambda v: v.get("version_number", 0))
            return latest["id"]

        # Version number: "v3" or "3"
        version_num_str = version.lstrip("vV")
        try:
            version_num = int(version_num_str)
        except ValueError:
            raise ValueError(
                f"Unrecognized version specifier: '{version}'. "
                f"Use 'latest', 'v3', '3', or a full version UUID."
            )

        versions = ds.get("versions", [])
        for v in versions:
            if v.get("version_number") == version_num:
                return v["id"]

        available = sorted(v.get("version_number", 0) for v in versions)
        raise ValueError(
            f"Version v{version_num} not found for dataset {dataset_id}. "
            f"Available versions: {', '.join(f'v{n}' for n in available)}"
        )

    def build_dataset(
        self,
        dataset_id: str,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a new dataset version from traces.

        Args:
            dataset_id: The dataset to build.
            filters: Optional trace filters (eval_verdict, agent_name, etc.).

        Returns:
            Build result with version_id and row_count.
        """
        payload: Dict[str, Any] = {}
        if filters:
            payload["filters"] = filters
        resp = self._request_with_retry(
            "POST", f"/api/v1/datasets/{_q(dataset_id)}/build", json=payload,
        )
        logger.debug("Built dataset %s", dataset_id[:8])
        return resp.json()

    def export_dataset(
        self,
        dataset_id: str,
        version_id: Optional[str] = None,
        format: str = "jsonl",
    ) -> Any:
        """Export a dataset version in a training-ready format.

        Args:
            dataset_id: The dataset to export.
            version_id: The version to export. Accepts ``None``/``"latest"``
                for the most recent version, ``"v3"`` for version 3, or a
                full version UUID. Defaults to the latest version.
            format: Export format: ``"jsonl"`` (default) or ``"parquet"``.

        Returns:
            For JSONL: the response content as a string (newline-delimited JSON).
            For Parquet: raw bytes of the Parquet file.
            For other formats: parsed JSON response.
        """
        resolved = self.resolve_version_id(dataset_id, version_id)
        resp = self._request_with_retry(
            "GET",
            f"/api/v1/datasets/{_q(dataset_id)}/versions/{_q(resolved)}/export",
            params={"format": format},
        )

        content_type = resp.headers.get("content-type", "")
        if "octet-stream" in content_type:
            return resp.content  # raw bytes (Parquet)
        if "jsonl" in content_type or "ndjson" in content_type:
            return resp.text  # JSONL string
        return resp.text  # default to text for JSONL

    def pull_dataset(
        self,
        dataset_id: str,
        path: str,
        *,
        version: Optional[str] = None,
        format: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Download a dataset version to a local file.

        This is the high-level convenience method for getting training data
        onto disk. It resolves the version, downloads in the requested format,
        and writes to the specified path.

        Args:
            dataset_id: The dataset to download.
            path: Local file path to write to (e.g., ``"./data.jsonl"``).
                  Parent directories are created automatically.
            version: Version specifier: ``None``/``"latest"`` for the most
                     recent version, ``"v3"`` for version 3, or a full UUID.
            format: Export format: ``"jsonl"`` (default) or ``"parquet"``.
                    If not specified, inferred from the file extension.

        Returns:
            Summary dict with ``row_count``, ``file_path``, ``bytes_written``,
            ``format``, ``version_id``, and ``dataset_id``.

        Example::

            client = DecimalAIClient(api_key="dai_sk_...")

            # Pull the latest version as JSONL
            result = client.pull_dataset("ds_abc123", "./training_data.jsonl")

            # Pull a specific version as Parquet
            result = client.pull_dataset(
                "ds_abc123", "./data.parquet", version="v2"
            )
        """
        # Infer format from file extension if not specified
        if format is None:
            if path.endswith(".parquet") or path.endswith(".pq"):
                format = "parquet"
            else:
                format = "jsonl"

        # Resolve version
        resolved_version = self.resolve_version_id(dataset_id, version)

        # Download
        data = self.export_dataset(dataset_id, resolved_version, format=format)

        # Write to disk
        if format == "parquet":
            from .export.parquet import write_parquet
            result = write_parquet(data, path)
        else:
            from .export.jsonl import write_jsonl
            result = write_jsonl(data, path)

        result["version_id"] = resolved_version
        result["dataset_id"] = dataset_id
        return result

    # ── Replay ────────────────────────────────────────────────

    def create_replay_batch(
        self,
        source_manifest_id: str,
        target_manifest_id: str,
        trace_ids: List[str],
    ) -> Dict[str, Any]:
        """Create a replay batch from traces.

        Args:
            source_manifest_id: Manifest the traces were recorded against.
            target_manifest_id: New manifest version to replay against.
            trace_ids: List of trace IDs to include in the batch.

        Returns:
            Batch details including batch_id, status, and task count.
        """
        payload = {
            "source_manifest_id": source_manifest_id,
            "target_manifest_id": target_manifest_id,
            "trace_ids": trace_ids,
        }
        resp = self._request_with_retry("POST", "/api/v1/replay/batches", json=payload)
        logger.debug("Created replay batch with %d traces", len(trace_ids))
        return resp.json()

    def get_replay_batch(self, batch_id: str) -> Dict[str, Any]:
        """Get a replay batch with task details.

        Returns:
            Batch details including status, progress, and task list.
        """
        resp = self._request_with_retry("GET", f"/api/v1/replay/batches/{_q(batch_id)}")
        return resp.json()

    def list_replay_batches(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """List replay batches.

        Returns:
            Dict with batches list and total count.
        """
        resp = self._request_with_retry("GET", "/api/v1/replay/batches", params={"limit": limit, "offset": offset})
        return resp.json()

    def submit_replay_result(
        self,
        task_id: str,
        replayed_trace_id: Optional[str] = None,
        eval_score: Optional[float] = None,
        eval_verdict: Optional[str] = None,
        status: str = "completed",
    ) -> Dict[str, Any]:
        """Submit the result of a replay task.

        Args:
            task_id: The replay task ID.
            replayed_trace_id: ID of the new trace from the replay.
            eval_score: Optional quality score (0.0 to 1.0).
            eval_verdict: Optional verdict (pass/fail).
            status: Task status (completed/failed/skipped).

        Returns:
            Updated task details.
        """
        payload: Dict[str, Any] = {"status": status}
        if replayed_trace_id:
            payload["replayed_trace_id"] = replayed_trace_id
        if eval_score is not None:
            payload["eval_score"] = eval_score
        if eval_verdict is not None:
            payload["eval_verdict"] = eval_verdict

        resp = self._request_with_retry(
            "POST", f"/api/v1/replay/tasks/{_q(task_id)}/submit", json=payload,
        )
        logger.debug("Submitted replay result for task %s", task_id[:8])
        return resp.json()

    def get_replay_prompts(
        self,
        agent_name: str,
        verdict: Optional[str] = None,
        limit: int = 500,
    ) -> Dict[str, Any]:
        """Get stale prompts that need to be replayed.

        Downloads prompts from traces classified as needing replay
        based on the compatibility report. Users should re-run these
        prompts through their agent and submit the results back.

        Args:
            agent_name: Agent name to get replay prompts for.
            verdict: Filter by verdict (replay, drop, repair).
                     Defaults to replay + drop.
            limit: Maximum number of prompts (default 500, max 5000).

        Returns:
            Dict with agent_name, total count, and prompts list.
            Each prompt has: trace_id, user_input, original_output,
            verdict, agent_name, manifest_id, created_at.
        """
        params: Dict[str, Any] = {
            "agent_name": agent_name,
            "format": "json",
            "limit": limit,
        }
        if verdict:
            params["verdict"] = verdict

        resp = self._request_with_retry("GET", "/api/v1/replay/export", params=params)
        return resp.json()

    def get_replay_task(self, task_id: str) -> Dict[str, Any]:
        """Get a single replay task with its input for execution.

        Args:
            task_id: The replay task ID.

        Returns:
            Task details including task_input and replayability.
        """
        resp = self._request_with_retry("GET", f"/api/v1/replay/tasks/{_q(task_id)}")
        return resp.json()

    def link_replay(
        self,
        original_trace_id: str,
        replayed_trace_id: str,
    ) -> Dict[str, Any]:
        """Link a replayed trace to its original and auto-score.

        Creates a replay task connecting the two traces without requiring
        an explicit batch. The backend auto-scores the comparison.

        Args:
            original_trace_id: ID of the original trace.
            replayed_trace_id: ID of the replayed trace.

        Returns:
            Dict with task_id, eval_score, eval_verdict, batch_id.
        """
        payload = {
            "original_trace_id": original_trace_id,
            "replayed_trace_id": replayed_trace_id,
        }
        resp = self._request_with_retry("POST", "/api/v1/replay/link", json=payload)
        logger.debug(
            "Linked replay: %s → %s",
            original_trace_id[:8], replayed_trace_id[:8],
        )
        return resp.json()

    def get_replay_sessions(
        self,
        agent_name: str,
        verdict: Optional[str] = None,
        limit: int = 50,
    ) -> Dict[str, Any]:
        """Get session-grouped replay prompts for multi-turn replay.

        Groups replay-eligible traces by session_id and includes all
        turns in each session (including context-only turns) in
        chronological order.

        Args:
            agent_name: Agent name to get replay sessions for.
            verdict: Filter trigger turns by verdict.
            limit: Maximum number of sessions (default 50, max 500).

        Returns:
            Dict with agent_name, total, and sessions list.
            Each session has: session_id, turns[], verdict, agent_name.
        """
        params: Dict[str, Any] = {
            "agent_name": agent_name,
            "format": "json",
            "limit": limit,
        }
        if verdict:
            params["verdict"] = verdict

        resp = self._request_with_retry("GET", "/api/v1/replay/export/sessions", params=params)
        return resp.json()


    # ── Compatibility ──────────────────────────────────────────

    def compat_check(
        self,
        agent_name: str,
        recompute: bool = False,
    ) -> Dict[str, Any]:
        """Check training data compatibility for an agent's latest manifest transition.

        Compares the two most recent manifests and returns how many traces
        are affected (keep/repair/replay/drop). If a cached report exists
        it is returned; pass ``recompute=True`` to force fresh analysis.

        Args:
            agent_name: Agent to check compatibility for.
            recompute: Force a fresh analysis (ignore cached report).

        Returns:
            Dict with status, version info, verdict counts, and component impact.
            If the agent has fewer than 2 manifests, returns status="no_transition".

        Example::

            result = client.compat_check("my-agent")
            if result["status"] == "ok":
                print(f"Keep: {result['keep']}, Repair: {result['repair']}")
                print(f"Replay: {result['replay']}, Drop: {result['drop']}")
            else:
                print(result["message"])
        """
        params: Dict[str, Any] = {}
        if recompute:
            params["recompute"] = True
        resp = self._request_with_retry(
            "GET", f"/api/v1/agents/{_q(agent_name)}/compat-summary", params=params
        )
        return resp.json()

    def impact_report(
        self,
        agent_name: str,
        manifest_id: Optional[str] = None,
        baseline_manifest_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Aggregate Impact Report for an agent's manifest transition.

        One call returns everything the dashboard's Impact Report shows:
        ``surface_changes`` (the manifest diff with per-change severity and
        sample trace IDs), ``affected_trace_count`` (the canonical "N traces
        affected" number), ``compat_summary`` (keep/repair/replay/drop),
        ``severity`` + ``severity_reason``, and ``human_summary``.

        Defaults to the agent's latest transition (newest manifest vs its
        parent); pass ``manifest_id`` and/or ``baseline_manifest_id`` to pin
        either side of the comparison.

        Args:
            agent_name: Agent to report on.
            manifest_id: Candidate manifest (default: newest).
            baseline_manifest_id: Baseline manifest (default: candidate's parent).

        Returns:
            Dict with status ("ok" / "no_transition"), surface_changes,
            affected_trace_count, compat_summary, severity, human_summary.

        Example::

            report = client.impact_report("my-agent")
            if report["status"] == "ok":
                print(report["human_summary"])
                print(f"{report['affected_trace_count']} traces affected")
        """
        params: Dict[str, Any] = {}
        if manifest_id:
            params["manifest_id"] = manifest_id
        if baseline_manifest_id:
            params["baseline_manifest_id"] = baseline_manifest_id
        resp = self._request_with_retry(
            "GET", f"/api/v1/agents/{_q(agent_name)}/impact-report", params=params
        )
        return resp.json()

    # ── Repair ────────────────────────────────────────────────────
    # Closes the detect→impact→REPAIR→export loop without the dashboard.

    def repair_preview(
        self, old_manifest_id: str, new_manifest_id: str, sample_size: int = 5
    ) -> Dict[str, Any]:
        """Preview mechanical repair rules for an old→new manifest transition.

        Returns ``{"rules": [...], "previews": [...], "total_eligible": int}``,
        or ``{"rules": [], "previews": [], "message"/"error": ...}`` when there
        is nothing to repair / a manifest is not found. Each rule in ``rules`` is
        positionally indexed; pass those 0-based indices to
        ``repair_apply(..., approved_rule_indices=...)`` to apply a subset.
        ``sample_size`` must be 1..50 (server-enforced).
        """
        payload: Dict[str, Any] = {
            "old_manifest_id": old_manifest_id,
            "new_manifest_id": new_manifest_id,
            "sample_size": sample_size,
        }
        resp = self._request_with_retry(
            "POST", "/api/v1/repair/preview", json=payload, idempotent=True
        )
        return resp.json()

    def repair_apply(
        self,
        old_manifest_id: str,
        new_manifest_id: str,
        approved_rule_indices: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Apply repairs for an old→new manifest transition.

        With ``approved_rule_indices=None`` applies ALL eligible rules
        (``POST /repair/apply`` → ``{batch_id, status, total_episodes,
        repaired_count, failed_count}``). With a non-empty list applies only
        those rules (``POST /repair/apply-selective`` → ``{batch_id, status,
        total_episodes, repaired_count, rules_applied}``). The indices are
        0-based positions into the ``rules`` array returned by
        :meth:`repair_preview`.
        """
        if approved_rule_indices:
            payload: Dict[str, Any] = {
                "old_manifest_id": old_manifest_id,
                "new_manifest_id": new_manifest_id,
                "approved_rule_indices": approved_rule_indices,
            }
            resp = self._http.post("/api/v1/repair/apply-selective", json=payload)
        else:
            payload = {
                "old_manifest_id": old_manifest_id,
                "new_manifest_id": new_manifest_id,
            }
            resp = self._http.post("/api/v1/repair/apply", json=payload)
        _raise_for_status(resp)
        return resp.json()

    def get_repair_batch(self, batch_id: str) -> Dict[str, Any]:
        """Fetch a repair batch's status + per-trace results (GET /repair/{id})."""
        resp = self._request_with_retry("GET", f"/api/v1/repair/{_q(batch_id)}")
        return resp.json()

    def get_dataset_examples(
        self, dataset_id: str, version_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get the materialized examples of a dataset version.

        Args:
            dataset_id: The dataset to read.
            version_id: The version to read. Accepts ``None``/``"latest"`` for
                the most recent version, ``"v3"`` for version 3, or a full
                version UUID. Defaults to the latest version.

        Returns:
            ``{"dataset_id", "version_id", "count", "examples": [...]}`` where
            each example is the per-row JSON from the export (typically
            ``{"messages": [...], ...}``).

        Notes:
            There is no dedicated ``/examples`` endpoint on the backend —
            example rows are served by the version ``export`` route
            (``GET /api/v1/datasets/{id}/versions/{vid}/export``) as JSONL.
            This method resolves the version, pulls that JSONL, and parses it
            into a list so callers get structured rows without a 404.
        """
        resolved = self.resolve_version_id(dataset_id, version_id)
        resp = self._request_with_retry(
            "GET",
            f"/api/v1/datasets/{_q(dataset_id)}/versions/{_q(resolved)}/export",
            params={"format": "jsonl"},
        )
        examples = [
            json.loads(line) for line in resp.text.splitlines() if line.strip()
        ]
        return {
            "dataset_id": dataset_id,
            "version_id": resolved,
            "count": len(examples),
            "examples": examples,
        }

    # ── Lifecycle ──────────────────────────────────────────────

    def discard_undelivered(self, when: str = "Closing") -> None:
        """Report and drop traces that ``flush()`` kept when nothing will retry.

        ``flush()`` deliberately hangs on to a batch a *later* flush could still
        deliver. ``close()`` and interpreter shutdown ARE the last attempt, so
        leaving the caller with "preserving N trace(s) for the next flush" would
        be a promise nobody is left to keep. Say the traces were lost, plainly,
        at the one moment it becomes true.
        """
        # Read and clear in ONE critical section, then log. Reading the counts
        # outside the lock would report a number that had already changed by the
        # time the buffer was cleared — the last thing a caller sees about lost
        # traces should not itself be a race.
        with self._buffer_lock:
            lost = len(self._trace_buffer)
            if not lost:
                return
            dropped = self._dropped_while_buffer_full
            self._trace_buffer = []
            self._dropped_while_buffer_full = 0
        logger.warning(
            "%s with %d buffered trace(s) that never reached the platform — "
            "the last flush failed and there is no later attempt.%s Call "
            "decimalai.export_status() for the cause.",
            when,
            lost,
            (
                f" A further {dropped} trace(s) were "
                "dropped earlier at the buffer cap."
                if dropped
                else ""
            ),
        )

    def close(self) -> None:
        """Flush remaining traces and close the HTTP client."""
        self.flush()
        self.discard_undelivered("Closing the client")
        self._http.close()

    def __enter__(self) -> "DecimalAIClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
