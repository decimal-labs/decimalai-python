"""Global configuration for the DecimalAI SDK.

Manages a singleton config + client that all integrations share.
Populated by ``decimalai.init()``.
"""

from __future__ import annotations

import atexit
import logging
import os
import queue
import sys
import threading
from collections import OrderedDict
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional

logger = logging.getLogger("decimalai")

# Try to load .env if python-dotenv is available.
#
# `find_dotenv(usecwd=True)` is load-bearing. Bare `load_dotenv()` resolves from the CALLING
# FRAME's file — this module, inside site-packages — and walks UP from there. With a project-local
# venv (`myapp/.venv/`) that walk escapes site-packages and happens to land on `myapp/.env`, so it
# works on a laptop. With the interpreter anywhere else — a container's
# /usr/local/lib/python3.x/site-packages with the app at /app, a Lambda layer, a shared venv — the
# walk never reaches the project and returns '', so the .env is silently ignored and init() dies
# with "No API key provided". Same code, same .env, opposite outcome, decided by venv placement.
# `usecwd=True` walks up from the working directory instead, i.e. from next to the user's agent.py.
try:
    from dotenv import find_dotenv, load_dotenv

    _dotenv_path = find_dotenv(usecwd=True)
    if _dotenv_path:
        load_dotenv(_dotenv_path, override=False)
    else:
        load_dotenv(override=False)
except Exception:
    # ImportError when python-dotenv is absent; anything else means a malformed .env,
    # which must not stop the SDK from importing.
    pass


def _tristate_env(name: str) -> Optional[bool]:
    """Read a boolean env var that distinguishes "unset" from "explicitly false".

    Returns None when the variable is absent or empty, so a caller can tell
    "the user did not say" from "the user said no".
    """
    raw = os.environ.get(name)
    if raw is None:
        return None
    raw = raw.strip().lower()
    if not raw:
        return None
    return raw in ("1", "true", "yes", "on")


# The two spellings of the key variable, in precedence order. `DECIMAL_API_KEY`
# is primary and is what every error message names; `DECIMALAI_API_KEY` is an
# accepted alias because the CLI has taken both since it shipped
# (`envvar=["DECIMAL_API_KEY", "DECIMALAI_API_KEY"]`) and the install snippet on
# the marketing site exports the alias. Until 0.10.2 the library took only the
# primary, so pasting that snippet and calling `decimalai.init()` raised
# "No API key provided" with the key sitting right there in the environment.
_API_KEY_ENV_VARS = ("DECIMAL_API_KEY", "DECIMALAI_API_KEY")
_BASE_URL_ENV_VARS = ("DECIMAL_BASE_URL", "DECIMALAI_BASE_URL")

#: The agent name ``init()`` falls back to when it is not given one.
AGENT_NAME_ENV_VAR = "DECIMAL_AGENT_NAME"


def _api_key_from_env() -> str:
    """First non-empty key among the accepted env-var spellings.

    Whitespace-only counts as empty: an exported-but-blank primary should fall
    through to the alias rather than shadow it.
    """
    for name in _API_KEY_ENV_VARS:
        value = os.environ.get(name, "")
        if isinstance(value, str):
            value = value.strip()
        if value:
            return value
    return ""


def checked_key(key: str) -> str:
    """``key`` without the line break or space a copy picks up. DecimalConfigError, which
    doesn't repeat it, for a character no key has: the request's header can't carry a curly
    quote, and httpx's own error prints the whole header."""
    key = key.strip()
    odd = next((c for c in key if not "!" <= c <= "~"), None)
    if odd is not None:
        raise DecimalConfigError(
            f"The API key holds {ascii(odd)}, a character no DecimalAI key has. Copy the key again, "
            "or make a new one, at https://app.decimal.ai/settings (Settings → API keys)."
        )
    return key


def _base_url_from_env(default: str = "https://api.decimal.ai") -> str:
    """First non-empty base URL among accepted env-var spellings, else ``default``."""
    for name in _BASE_URL_ENV_VARS:
        value = os.environ.get(name, "")
        if isinstance(value, str):
            value = value.strip()
        if value:
            return value
    return default


def _agent_name_from_env() -> Optional[str]:
    """``DECIMAL_AGENT_NAME``, or None when it is unset or blank."""
    value = (os.environ.get(AGENT_NAME_ENV_VAR) or "").strip()
    return value or None


# ── SDK identity ───────────────────────────────────────────────
#
# Every request the SDK makes must say which SDK version made it.
#
# Why this exists: before this change the ONLY request that identified itself
# was the one-off ``init()`` auth-verify probe. Trace ingest — the path that
# matters — went out over an httpx.Client whose default User-Agent is
# ``python-httpx/<x.y.z>``, so 285,660 production traces recorded the
# TRANSPORT's version and nothing about the SDK. The consequence was
# concrete: the synthetic-user fleet ran 0.8.0 against production for six
# weeks while everyone believed it was current, and the only way to notice
# was to grep Cloud Run logs for that single startup probe.
#
# Header choice — ``User-Agent``, and ONLY ``User-Agent``:
#
#   * Cloud Run already extracts it into the indexed ``httpRequest.userAgent``
#     field. That is the exact field the 0.8.0 discovery was made in, so this
#     change pays off with zero backend work:
#         gcloud logging read '... httpRequest.userAgent:"decimalai-sdk"'
#   * A custom ``X-Decimal-SDK-Version`` would parse more cleanly, but it is
#     invisible to that field — Cloud Run does not log arbitrary request
#     headers — so it would buy nothing until the backend is changed to read
#     it. This module already carries the scar of shipping a header the
#     platform silently ignored (``X-Decimal-Project``, see ``api_headers``);
#     a second unread header repeats that mistake and creates the same false
#     impression that something is being captured.
#   * Sending BOTH was considered and rejected. The only argument for it is
#     to avoid SDK adoption lag — but both headers would ship in the SAME
#     release, so the population of clients sending one is identical to the
#     population sending the other. The custom header's sole benefit over
#     ``decimalai-sdk/(\S+)`` against the User-Agent is parse convenience,
#     which does not justify a second wire format. When the backend actually
#     persists this (see RELEASING/handoff notes), THAT is the moment to add
#     a structured header, coupled to a reader.
#
# Privacy: the comment section carries the Python version and ``sys.platform``
# ("linux" / "darwin" / "win32") and nothing else. Those two answer the
# immediate follow-up question ("is this a container or someone's laptop, and
# on which interpreter?") at zero cost. Deliberately absent: hostname,
# username, filesystem paths, machine architecture, OS build — none of which
# triage anything and all of which identify a user or a machine.

# Static across the life of the process; computed once.
_PY_VERSION = (
    f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
)
_PLATFORM = sys.platform


def sdk_user_agent(context: Optional[str] = None) -> str:
    """Build the SDK's ``User-Agent`` string.

    Shape follows the conventional ``product/version (comment)`` form::

        decimalai-sdk/<version> (python/<x.y.z>; <sys.platform>)
        decimalai-sdk/<version> (python/<x.y.z>; <sys.platform>; init-verify)

    ``context`` appends a label to the comment so a caller can distinguish
    its traffic without restating the product token. ``init()``'s auth-verify
    probe passes ``"init-verify"``, which preserves the previous ability to tell
    a one-off startup probe apart from steady-state ingest — the substring
    ``init-verify`` is still present, so log filters written against the old
    ``decimalai-sdk/0.8.0 (init-verify)`` format keep matching.

    The version is read from ``decimalai.__version__`` at call time rather
    than copied into a constant here, so it can never drift from the package
    (``TestVersion.test_version_matches_pyproject`` pins that to pyproject in
    turn, making one source of truth for the whole chain).
    """
    # Lazy: this module is imported *by* ``decimalai/__init__.py``, so a
    # module-level ``from . import __version__`` would be a circular import.
    from . import __version__

    comment = f"python/{_PY_VERSION}; {_PLATFORM}"
    if context:
        comment = f"{comment}; {context}"
    return f"decimalai-sdk/{__version__} ({comment})"


def sdk_headers(api_key: str, context: Optional[str] = None) -> dict[str, str]:
    """The headers EVERY DecimalAI request sends.

    This is the single shared builder. ``DecimalConfig.api_headers``,
    ``DecimalAIClient``'s httpx client, ``SkillRouter._headers`` and the
    ``init()`` verify probe all route through here so that adding a header
    once adds it everywhere — the property that was missing when the version
    lived only on the verify probe.
    """
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": sdk_user_agent(context),
    }


@dataclass
class DecimalConfig:
    """Configuration for the DecimalAI SDK."""

    api_key: str = ""
    base_url: str = "https://api.decimal.ai"
    enabled: bool = True
    # The agent this process traces and routes for when a call does not name
    # one: init(agent_name=...), else DECIMAL_AGENT_NAME. Read it through
    # `default_agent_name()`: every adapter's instrument(), start_trace(),
    # @trace and SkillRouter fall back to it that way, so the name is
    # given once instead of in five places that had to agree. A mismatch
    # between those places was silent: the traces went to one agent and the
    # skills were routed for another (or for none).
    agent_name: Optional[str] = field(default_factory=_agent_name_from_env)
    # When True, the SDK runs in CI manifest-extraction mode:
    # - Background trace sender does NOT start
    # - Framework integrations capture manifest data but do not send traces
    # - The user's init script is expected to call decimalai.flush_manifest_for_ci()
    #   to upload the captured manifest as a candidate for regression check.
    # Set automatically when DECIMALAI_MODE=manifest_only env var is present.
    manifest_only: bool = False
    # Populated by the init-time verify probe (None if verify=False).
    # When True, the backend requires every ingested trace to carry a
    # manifest_id; the SDK uses this to surface a clearer error if its
    # own auto-manifest registration fails.
    backend_require_manifest_on_ingest: Optional[bool] = None
    # When True, framework adapters inject the routed skill's BODY (the knowledge K) into the
    # prompt at runtime — not just a menu row — so a benchmarked skill's value actually reaches the
    # agent.
    #
    # TRI-STATE, and the None is load-bearing. Unset (None) means "let the adapter decide", which
    # `resolve_inject_body()` below answers from whether that adapter owns a tool loop. An explicit
    # True/False — from init(inject_skill_body=...) or DECIMALAI_INJECT_SKILL_BODY=0/1 — always wins.
    #
    # This was a plain `bool` defaulting False until 2026-08-28, and that default silently broke the
    # whole point of the skill rail on every adapter with no tool loop: langchain (and anthropic,
    # before its 0.21 agent_config()) registers no `load_skill` tool, so prompt injection is its ONLY
    # body channel, and False meant the model got a menu of titles it could never read. Verified end to end — a skill body saying
    # "opened boxes carry a 23.5% restocking fee" against a real model produced 15% (confabulated)
    # with the old default and 23.5% with injection on. Do not flatten this back to a bool.
    inject_skill_body: Optional[bool] = field(
        default_factory=lambda: _tristate_env("DECIMALAI_INJECT_SKILL_BODY")
    )
    # Progressive disclosure: every agent_config() (openai_agents, pydantic_ai,
    # adk, anthropic) hands the model the load_skill tool beside its skill
    # list — so a surfaced description is always executable. On by default;
    # kill switch DECIMALAI_LOAD_SKILL_TOOL=0 or
    # init(load_skill_tool=False).
    load_skill_tool: bool = field(
        default_factory=lambda: os.environ.get("DECIMALAI_LOAD_SKILL_TOOL", "1").strip().lower()
        not in ("0", "false", "no", "off")
    )
    # Whether text written by a person or a model may leave the process. False (set via
    # init(send_text=False) or DECIMALAI_SEND_TEXT=0) for an app whose prompts carry
    # private documents: traces keep their shape, timings, token counts, models, prompt
    # versions and skill versions, and lose every message, completion, preview, tool
    # input and output and error message (`decimalai._text_free`); manifests keep each
    # prompt's hash and lose its text; the conversation id a framework had is sent as its
    # hash; and runs are ranked without their message (the agent's whole skill list). Explicit calls that exist to send text
    # (`SkillRouter.smart_route(query)`, dataset uploads, trace imports) are unchanged.
    send_text: bool = field(
        default_factory=lambda: os.environ.get("DECIMALAI_SEND_TEXT", "1").strip().lower()
        not in ("0", "false", "no", "off")
    )
    # Which channel is authoritative for delivering skills to the model:
    #   "harness" — a native skill-loading runtime (Claude Code/Cursor) loads
    #               skills from disk; the adapters read the project's SKILL.md
    #               files and sync the ones you wrote (disk_sync on). The SDK
    #               writes no skill to disk: registry skills get there through
    #               `decimalai skills add` / `decimalai skills install`.
    #   "router"  — the SDK router is the single injection channel; the adapters
    #               do not read local skills (disk_sync off), so the router is
    #               the one source and nothing is injected twice.
    #   "auto"    — router when an adapter's skill loader is active, else harness.
    # Only affects an adapter once its router loader is enabled — a no-op otherwise.
    # Set via init(skill_authority=...) or DECIMALAI_SKILL_AUTHORITY.
    skill_authority: str = field(
        default_factory=lambda: (
            os.environ.get("DECIMALAI_SKILL_AUTHORITY", "").strip().lower() or "auto"
        )
    )
    # `_max_batch_size = 50` and `_flush_interval_seconds = 5.0` used to sit
    # here. Both were DELETED on 2026-08-29 rather than wired up, because
    # neither described anything this SDK does, and a config field that reads
    # like a knob but turns nothing is worse than no field: someone reasoning
    # about trace latency would have concluded there was a 5-second periodic
    # flush, and there never was one.
    #
    # There is no periodic flush because there is nothing for it to drain.
    # `BackgroundSender.submit` hands each trace straight to the sender's
    # worker thread, which starts the send immediately — the send path
    # holds no queue that time could bound. The ONE buffer in the SDK is
    # `DecimalAIClient._trace_buffer`, and it is bounded by COUNT
    # (`_AUTO_FLUSH_THRESHOLD` in _client.py) plus the explicit
    # `flush()`/`close()`/atexit drains, not by a clock. A daemon timer would
    # be a thread guarding a queue that does not exist.
    #
    # `_max_batch_size` was dead the same way: the real batch size is
    # `_AUTO_FLUSH_THRESHOLD`, which this value never fed and never agreed with.
    # If a time-based flush is ever wanted, it belongs on that buffer in
    # _client.py, next to the threshold it would sit beside.

    @property
    def api_headers(self) -> dict[str, str]:
        # Traces are scoped by the API key alone; group them with workspaces
        # (resolved from the key, or the X-Workspace-Id header the dashboard sends).
        return sdk_headers(self.api_key)

    def resolve_disk_sync(self, loader_active: bool) -> bool:
        """Whether an adapter reads the project's SKILL.md files and syncs the ones you
        wrote to the platform (disk_sync). It never writes skills to disk either way:
        registry skills get there only through ``decimalai skills add`` / ``install``.

        Router authority => False (the router is the sole injector, so local skills
        are not read). Harness authority => True. "auto" resolves to router only when
        the adapter's router skill loader is active.
        """
        authority = (self.skill_authority or "auto").lower()
        if authority == "router":
            return False
        if authority == "harness":
            return True
        return not loader_active  # auto

    def resolve_inject_body(self, *, has_tool_loop: bool) -> bool:
        """Whether this adapter should inject the routed skill's BODY into the prompt.

        An explicit setting always wins — init(inject_skill_body=...) or
        DECIMALAI_INJECT_SKILL_BODY=0/1. Unset, the answer comes from the adapter:

          no tool loop  (crewai)                    => True
              Prompt injection is the ONLY body channel these have. Without it the model
              is handed a menu of skill titles it has no mechanism to read, which is not a
              degraded rail — it is a rail that cannot work.

          has tool loop (every agent_config(): langchain, openai_agents, pydantic_ai, adk,
                         anthropic) => False
              These register a real `load_skill` tool, so the model fetches on demand.
              Injecting as well would double-deliver and double the token cost.

        Only reached once an adapter's skills were asked for — CrewAI's skill loader enabled
        (`enable_skill_loader=True`, off by default) or an `agent_config()` — so nobody who
        never asked for skills is affected.
        """
        if self.inject_skill_body is not None:
            return bool(self.inject_skill_body)
        return not has_tool_loop


class DecimalConfigError(Exception):
    """Raised when the SDK is misconfigured."""

    pass


# ── Global singleton ───────────────────────────────────────────

_config: Optional[DecimalConfig] = None
_client: Optional["DecimalAIClient"] = None  # type: ignore[name-defined]


def _get_config() -> DecimalConfig:
    """Return the global config, raising if init() hasn't been called."""
    if _config is None:
        raise DecimalConfigError(
            "DecimalAI SDK not initialized. Call decimalai.init(api_key=...) first."
        )
    return _config


def _get_client() -> "DecimalAIClient":  # type: ignore[name-defined]
    """Return the global HTTP client, raising if init() hasn't been called."""
    if _client is None:
        raise DecimalConfigError(
            "DecimalAI SDK not initialized. Call decimalai.init(api_key=...) first."
        )
    return _client


def default_agent_name(explicit: Optional[str] = None) -> Optional[str]:
    """The agent name to use: ``explicit`` when given, else the process default.

    The default is ``init(agent_name=...)``, else ``DECIMAL_AGENT_NAME``
    (read by ``init()``; read here directly when ``init()`` has not run). None
    when nothing names one. Only None counts as "not given": an explicit value
    always wins, even one the caller's validation will then reject.
    """
    if explicit is not None:
        return explicit
    if _config is not None:
        return _config.agent_name
    return _agent_name_from_env()


def default_api_key(explicit: Optional[str] = None) -> str:
    """The API key to use: ``explicit`` when given, else ``init()``'s key, else
    ``DECIMAL_API_KEY`` / ``DECIMALAI_API_KEY``. Empty when there is none."""
    if explicit is not None:
        return explicit
    if _config is not None and _config.api_key:
        return _config.api_key
    return _api_key_from_env()


def _is_enabled() -> bool:
    """Check if tracing is enabled (False = no-op mode)."""
    return _config is not None and _config.enabled


def _disabled_by_init() -> bool:
    """True when the last ``init()`` said ``enabled=False``: the kill switch.

    Unlike ``not _is_enabled()``, False before any ``init()``. The skill
    loaders read it at their one door to the platform (each adapter's
    ``_get_skill_router``): a loader an earlier ``init(crewai=True)``
    installed hooks the framework for the life of the process, so without
    this a later ``init(enabled=False)`` stopped traces while every user
    message still went to ``/skills/route`` and skills were still injected.
    """
    return _config is not None and not _config.enabled


def _keyless() -> bool:
    """True when nothing gives the SDK a key: no ``init()`` and no key in the environment.

    Every ``agent_config()`` then runs keyless (``decimalai._keyless``): the
    ``fallback=`` prompt and the skills the project lists, read from disk, and
    nothing sent. Read at each ``agent_config()``
    call, after the import-time ``.env`` load, so a key added to ``.env`` switches
    the next process over.
    """
    return _config is None and _client is None and not _api_key_from_env()


def _is_manifest_only() -> bool:
    """True if the SDK is in CI manifest-extraction mode.

    Framework integrations should call this to decide whether to skip
    trace emission while still allowing manifest capture. Set via the
    DECIMALAI_MODE=manifest_only env var (handled in init()).
    """
    return _config is not None and _config.manifest_only


def _sends_text() -> bool:
    """False when ``init(send_text=False)`` (or ``DECIMALAI_SEND_TEXT=0``) is in force.

    Read at the moment something is sent, so a re-init applies to the next send. With no
    ``init()`` the environment variable decides: a process that set it never sends text,
    whichever path initialized the SDK.
    """
    if _config is not None:
        return bool(_config.send_text)
    return os.environ.get("DECIMALAI_SEND_TEXT", "1").strip().lower() not in ("0", "false", "no", "off")


# ── Export observability ──────────────────────────────────────

@dataclass(frozen=True)
class ExportStatus:
    """Snapshot of the background trace exporter's state.

    Returned by ``decimalai.export_status()``. Use this in production
    health checks, CI assertions, or any monitoring code that needs
    to answer "are my traces actually arriving at the backend?"

    Example::

        st = decimalai.export_status()
        if st.consecutive_failures >= 3:
            alert_oncall(f"DecimalAI traces failing: {st.last_error!r}")
        if st.sent == 0 and st.failed > 0:
            raise RuntimeError("All traces are failing — check API key.")

    ``last_manifest_error`` is reported separately from ``last_error``
    so callers can distinguish "manifest registration failed (then the
    trace was rejected for missing manifest_id)" from "the trace POST
    itself failed for an unrelated reason like 401 or timeout".
    """

    sent: int
    failed: int
    queue_depth: int
    consecutive_failures: int
    last_error: Optional[str]
    last_error_at: Optional[datetime]
    last_success_at: Optional[datetime]
    last_manifest_error: Optional[str] = None
    last_manifest_error_at: Optional[datetime] = None
    dropped: int = 0


# Type alias for the on_export_error callback. Receives (exception,
# trace_id_or_None). Called from the background sender thread; user
# code must be thread-safe.
ExportErrorCallback = Callable[[BaseException, Optional[str]], None]


# ── Background Sender ─────────────────────────────────────────

#: How long process exit waits on a send that has stopped making progress.
#: Exit waits for every queued send while sends keep completing, and gives up
#: once one has run this long: a platform that is down or not answering holds
#: the process this long, not for the 31-62 s re-registration ladder of a
#: held trace (`_MANIFEST_RETRY_BACKOFFS_S`) or the client's own retries.
_EXIT_STALL_TIMEOUT_S = 5.0


class _SenderThread:
    """Runs submitted work in order on one DAEMON thread.

    What the sender used from ``ThreadPoolExecutor(max_workers=1)``, minus the
    exit behaviour. Since Python 3.9 that pool's worker is a non-daemon thread
    the interpreter joins at shutdown, after it has run every queued item and
    before any ``atexit`` handler, so nothing could bound the wait: with
    DecimalAI unreachable a process that had printed its answer stayed open
    for 31-62 s per held trace. A daemon thread is not joined; the sender's
    own exit drain (``BackgroundSender.shutdown``) decides how long to wait.
    """

    def __init__(self, name: str) -> None:
        self._work: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, fn: Callable[[], Any]) -> "Future[Any]":
        future: "Future[Any]" = Future()
        self._work.put((future, fn))
        return future

    def _run(self) -> None:
        while True:
            item = self._work.get()
            if item is None:
                return
            future, fn = item
            if not future.set_running_or_notify_cancel():
                continue  # cancelled while queued: the exit drain gave up on it
            try:
                result = fn()
            except BaseException as exc:  # noqa: BLE001 — same contract as ThreadPoolExecutor
                future.set_exception(exc)
            else:
                future.set_result(result)

    def shutdown(self, wait: bool = False) -> None:
        self._work.put(None)
        if wait:
            self._thread.join()

    def is_alive(self) -> bool:
        return self._thread.is_alive()


#: Default cap on queued/in-flight background export tasks. Bounds memory in
#: long-running agent processes if the backend is slow or unreachable; excess
#: items are dropped non-blockingly and counted in ``ExportStatus.dropped``.
#: Overridable via ``DECIMAL_MAX_EXPORT_QUEUE_SIZE`` or ``BackgroundSender(max_queue_size=...)``.
DEFAULT_MAX_QUEUE_SIZE = 1000


def _default_max_queue_size() -> int:
    raw = os.environ.get("DECIMAL_MAX_EXPORT_QUEUE_SIZE", "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_MAX_QUEUE_SIZE


class BackgroundSender:
    """Non-blocking trace sender using a single daemon thread.

    Traces are submitted to a worker thread so the calling thread (the
    user's agent) is never blocked on HTTP I/O.

    Tracks send-side observability (sent/failed/dropped/streaks/timestamps) so
    callers can introspect via ``decimalai.export_status()`` or react
    via ``decimalai.on_export_error(cb)`` without polling logs. Pre-2026
    the only signal was a per-failure WARNING log + a single
    ``_last_send_error`` field — enough to debug but not enough to
    monitor in production.
    """

    def __init__(self, max_queue_size: Optional[int] = None) -> None:
        self._max_queue_size: int = (
            max(1, int(max_queue_size))
            if max_queue_size is not None
            else _default_max_queue_size()
        )
        self._executor: Optional[_SenderThread] = None
        self._pending: list[Any] = []  # Futures for flush()
        # submit() runs on arbitrary caller
        # threads; without a lock the read-modify-write on self._pending (append
        # + reassign-on-prune) can lose futures, so flush() may exit before some
        # work is awaited (silent trace drop on a fast exit). Guard every
        # _pending mutation/snapshot with this dedicated lock — held only around
        # list ops, never across future.result().
        self._pending_lock = threading.Lock()

        # Observability — read/written from the sender thread on
        # completion AND from the caller thread via export_status().
        # All numeric fields go behind _state_lock; the lock is taken
        # only at completion + read time, so it's not on the hot path.
        self._state_lock = threading.Lock()
        self._executor_lock = threading.Lock()
        self._sent_count: int = 0
        self._failed_count: int = 0
        self._dropped_count: int = 0
        self._drop_warned: bool = False
        self._consecutive_failures: int = 0
        self._last_send_error: Optional[BaseException] = None
        self._last_send_error_at: Optional[datetime] = None
        self._last_success_at: Optional[datetime] = None

        # Manifest-registration errors are tracked separately from
        # trace-send errors so callers can tell the two failure modes
        # apart (the trace POST then rejects with a confusingly
        # different error — "manifest_id required" — when manifest
        # registration silently fell back to a synthetic UUID). Set by
        # ``record_manifest_error`` (called from generic.py /
        # langchain.py / openai_agents.py after retries are exhausted).
        self._last_manifest_error: Optional[BaseException] = None
        self._last_manifest_error_at: Optional[datetime] = None

        # User callbacks for failures. Called from the sender thread.
        self._error_callbacks: List[ExportErrorCallback] = []

        # Has the consecutive-failure escalation banner already fired
        # in this streak? Reset on success. Prevents log spam when the
        # backend goes down and 50 traces all fail with the same error.
        self._escalation_fired: bool = False

        # Set when the exit drain gave up on a stalled send. The worker thread
        # is a daemon and may still finish that send while the interpreter
        # shuts down; it must not write to the logs or call user code then.
        self._abandoned: bool = False

    # ---- executor lifecycle ----

    def _ensure_executor(self) -> _SenderThread:
        # A child made by os.fork() inherits this object but not its thread:
        # without the liveness check its sends would queue and never run.
        with self._executor_lock:
            if self._executor is None or not self._executor.is_alive():
                self._executor = _SenderThread("decimal-sender")
            return self._executor

    # ---- public observability ----

    def register_error_callback(self, cb: ExportErrorCallback) -> None:
        """Register a callback fired on each background-send failure.

        Called from the sender thread, so user code must be thread-safe.
        Use this to route export failures into Sentry/Datadog/PagerDuty
        or to raise a custom exception in a background monitor thread.
        Multiple callbacks are supported and called in registration order.
        """
        self._error_callbacks.append(cb)

    def status(self, queue_depth_hint: Optional[int] = None) -> ExportStatus:
        """Snapshot the current send-side state.

        ``queue_depth_hint`` is the count of in-flight futures, computed
        outside the lock to avoid contending with the sender thread.
        Pass None to have status() count under the lock.
        """
        if queue_depth_hint is not None:
            queue_depth = queue_depth_hint
        else:
            with self._pending_lock:
                queue_depth = len([f for f in self._pending if not f.done()])
        with self._state_lock:
            return ExportStatus(
                sent=self._sent_count,
                failed=self._failed_count,
                queue_depth=queue_depth,
                consecutive_failures=self._consecutive_failures,
                last_error=(
                    f"{type(self._last_send_error).__name__}: "
                    f"{str(self._last_send_error)[:200]}"
                    if self._last_send_error is not None
                    else None
                ),
                last_error_at=self._last_send_error_at,
                last_success_at=self._last_success_at,
                last_manifest_error=(
                    f"{type(self._last_manifest_error).__name__}: "
                    f"{str(self._last_manifest_error)[:200]}"
                    if self._last_manifest_error is not None
                    else None
                ),
                last_manifest_error_at=self._last_manifest_error_at,
                dropped=self._dropped_count,
            )

    def record_manifest_error(self, exc: BaseException) -> None:
        """Record a manifest-registration failure (synchronous, caller-thread).

        Called by ``_maybe_register_manifest`` paths after exhausting
        retries. Surfaces in ``ExportStatus.last_manifest_error`` so
        callers can tell "manifest registration failed → trace then
        rejected as missing manifest_id" apart from "trace POST itself
        failed".
        """
        with self._state_lock:
            self._last_manifest_error = exc
            self._last_manifest_error_at = datetime.now(timezone.utc)

    # ---- internal completion handlers ----

    def _record_success(self) -> None:
        with self._state_lock:
            self._sent_count += 1
            self._last_success_at = datetime.now(timezone.utc)
            self._consecutive_failures = 0
            self._escalation_fired = False
            self._drop_warned = False

    def _record_failure(self, exc: BaseException, trace_id: Optional[str] = None) -> None:
        with self._state_lock:
            self._failed_count += 1
            self._last_send_error = exc
            self._last_send_error_at = datetime.now(timezone.utc)
            self._consecutive_failures += 1
            consec = self._consecutive_failures
            fired = self._escalation_fired
            if consec >= 3 and not fired:
                self._escalation_fired = True
                escalate = True
            else:
                escalate = False
            if self._abandoned:
                return  # the process is exiting; the exit summary already spoke

        # Per-failure log (current behavior) — kept WARNING so the line
        # remains greppable. Escalation banner only fires once per streak.
        logger.warning(
            "decimalai: Background send failed — %s: %s. "
            "The trace was NOT ingested. "
            "Call decimalai.export_status() for a summary.",
            type(exc).__name__,
            str(exc)[:200],
        )
        logger.debug("Background send failed", exc_info=(type(exc), exc, exc.__traceback__))

        if escalate:
            logger.error(
                "decimalai: %d consecutive trace exports have failed. "
                "Last error: %s: %s. "
                "Check your API key, base_url, and backend logs. "
                "Use decimalai.on_export_error(cb) for programmatic alerting.",
                consec,
                type(exc).__name__,
                str(exc)[:200],
            )

        # Fire user callbacks. Don't let one bad callback break the chain.
        for cb in list(self._error_callbacks):
            try:
                cb(exc, trace_id)
            except Exception:
                logger.debug("on_export_error callback raised", exc_info=True)

    # ---- submit / flush / shutdown ----

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> bool:
        """Submit work to the background thread.

        Wraps the user-supplied callable so success/failure both update
        the observability counters even when the caller never calls
        flush() — e.g., long-running daemons that just submit traces
        and rely on the sender thread to drain them.

        Enforces ``self._max_queue_size`` on in-flight work so an unreachable
        or stalled backend can never grow memory without bound. Returns True
        when queued and False when dropped due to queue saturation.
        """
        with self._pending_lock:
            self._pending = [f for f in self._pending if not f.done()]
            if len(self._pending) >= self._max_queue_size:
                with self._state_lock:
                    self._dropped_count += 1
                    dropped_total = self._dropped_count
                    should_warn = (not self._drop_warned) or (dropped_total % 100 == 0)
                    self._drop_warned = True
                if should_warn:
                    logger.warning(
                        "decimalai: Export queue full (%d pending, cap=%d) — dropping export item "
                        "(total dropped=%d). Backend may be slow or unreachable.",
                        len(self._pending),
                        self._max_queue_size,
                        dropped_total,
                    )
                return False

            executor = self._ensure_executor()

            def _runner() -> Any:
                try:
                    result = fn(*args, **kwargs)
                    self._record_success()
                    return result
                except Exception as exc:
                    # Try to dig out a trace_id for the callback. The
                    # caller's args may be a Trace object or dict; best-effort.
                    tid = _extract_trace_id(args)
                    self._record_failure(exc, tid)
                    raise

            future = executor.submit(_runner)
            # Tag so flush() knows _runner has already recorded the outcome
            # (success counter or failure callback). Futures injected by tests
            # bypass _runner and need flush() to record on their behalf.
            try:
                setattr(future, "_dai_recorded_in_runner", True)
            except (AttributeError, TypeError):
                pass
            self._pending.append(future)
            return True

    def flush(self, timeout: float = 5.0, *, give_up_on_stall: bool = False) -> int:
        """Wait for all pending work to complete.

        Counters and last_send_error are normally updated inside the
        ``_runner`` wrapper added by ``submit``. For futures that were
        injected into ``_pending`` directly (test fixtures, advanced
        callers wiring their own queues), flush() records the outcome
        here as a safety net.

        Work runs one item at a time, in order, so ``timeout`` bounds how long
        any one item may run once the one before it is done. With
        ``give_up_on_stall`` the first item to exceed it ends the wait: it and
        everything queued behind it are abandoned (queued items never start),
        and the count of them is returned. Without it, every item still gets
        its own ``timeout`` and 0 is returned.
        """
        # Snapshot-and-clear under the lock, then await OUTSIDE it so submit()
        # and status() never block on the (potentially multi-second) drain.
        with self._pending_lock:
            pending = self._pending
            self._pending = []
        for index, future in enumerate(pending):
            try:
                future.result(timeout=timeout)
                # Future succeeded — only record if it wasn't already
                # counted by _runner.
                if not getattr(future, "_dai_recorded_in_runner", False):
                    self._record_success()
            except FutureTimeoutError as exc:
                # On 3.11+ this is the builtin TimeoutError, which a send can
                # raise itself (a socket timeout). Only a future still running
                # timed out HERE.
                if not future.done() and give_up_on_stall:
                    left = [f for f in pending[index:] if not f.done()]
                    for f in left:
                        f.cancel()  # a no-op on the one already running
                    return len(left)
                if not future.done():
                    with self._pending_lock:
                        self._pending.append(future)
                if not getattr(future, "_dai_recorded_in_runner", False):
                    self._record_failure(exc)
            except Exception as exc:
                # Recorded by _runner unless the future was injected
                # directly into _pending (tests do this); record here
                # in that case so observability stays accurate.
                if not getattr(future, "_dai_recorded_in_runner", False):
                    self._record_failure(exc)
        return 0

    def shutdown(self) -> int:
        """Drain pending work for process exit and stop the worker.

        Waits while sends keep completing; gives up on one that runs longer
        than ``_EXIT_STALL_TIMEOUT_S``. Returns how many were left unsent.
        """
        unsent = self.flush(_EXIT_STALL_TIMEOUT_S, give_up_on_stall=True)
        if unsent:
            with self._state_lock:
                self._abandoned = True
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        return unsent


def _extract_trace_id(args: tuple) -> Optional[str]:
    """Best-effort: pull a trace_id off the first positional arg.

    The sender is called with (client.ingest_trace, trace) where trace
    is a pydantic model with an `.id` attr. Return that id as a string
    if available, else None. Never raise — this is callback metadata.
    """
    if not args:
        return None
    first = args[0]
    tid = getattr(first, "id", None)
    if tid is None and isinstance(first, dict):
        tid = first.get("id") or first.get("trace_id")
    if tid is None:
        return None
    try:
        return str(tid)
    except Exception:
        return None


# Global sender instance
_sender = BackgroundSender()

# The newest run this process delivered for each agent, so a replay links the run it made and not
# one the live agent recorded in the same second.
delivered_runs: Dict[str, str] = {}


# ---- deferred manifest registration ------------------------------------
#
# A trace may only carry a manifest_id the platform actually STORED:
# `require_manifest_on_ingest` is true on the hosted API, so an id it has never
# seen is answered 400 "Trace validation failed: manifest_id '...' does not
# exist" and the trace is LOST. Every adapter registers on the CALLER's thread
# at root-run end, where the budget has to stay in the hundreds of milliseconds
# or the customer's agent waits on us -- far too short to outlast a Cloud Run
# revision with no available instance, which answers 429 for tens of seconds.
# Measured on production: 1,315 of exactly those 400s in the 48 h to
# 2026-09-04T09:33Z, every one from this SDK.
#
# So the long ladder lives HERE, on the background sender, where waiting costs
# the customer's agent nothing. Each step is ONE request
# (`_client._one_attempt_per_request`). Until 2026-10-20 each of five steps re-ran
# the client's own 4-attempt ladder inside it, and the first went out the instant
# the caller's ladder had been refused, so one held trace sent up to 20
# registrations to a platform that was refusing them (60 through the LangChain
# adapter, which adds a ladder of its own in between).
#
# Every step waits first, under a ceiling that doubles. Each wait is drawn
# between half its ceiling and the ceiling: random, so a fleet of processes that
# lost their instance together does not re-attempt in lockstep, and never under
# half, so the ladder spans 31-62 s whatever the draws -- long enough to bridge a
# restart, short enough that one trace cannot own the sender thread. A
# Retry-After the platform sent is added under the next wait. The tuple IS the
# bound -- there is no wall-clock cap to drift out of test.
_MANIFEST_RETRY_BACKOFFS_S = (2.0, 4.0, 8.0, 16.0, 32.0)
_MAX_MANIFEST_RETRY_AFTER_S = 60.0


def submit_trace_pending_manifest(
    client: Any, trace: Any, reregister: Callable[[], Optional[str]]
) -> None:
    """Queue one trace whose manifest registration was refused.

    ``reregister`` re-attempts the adapter's own registration and returns the
    id the platform stored, or None. The trace is HELD -- never posted under a
    local id -- until it returns one.
    """
    _sender.submit(_ingest_when_manifest_lands, client, trace, reregister)


def _ingest_when_manifest_lands(
    client: Any, trace: Any, reregister: Callable[[], Optional[str]]
) -> Any:
    import random
    import time as _time

    from ._client import _one_attempt_per_request

    retry_after = 0.0
    for ceiling in _MANIFEST_RETRY_BACKOFFS_S:
        _time.sleep(retry_after + random.uniform(ceiling / 2, ceiling))
        with _one_attempt_per_request() as ladder:
            manifest_id = reregister()
        if manifest_id:
            trace.manifest_id = manifest_id
            return client.ingest_trace(trace)
        raw_retry_after = float(ladder.retry_after or 0.0)
        retry_after = min(max(0.0, raw_retry_after), _MAX_MANIFEST_RETRY_AFTER_S)

    # Still refused. Do NOT post: the platform's answer to a local id is a
    # certainty, and a certain 400 is only noise on top of a loss that has
    # already happened. Raising here is what routes it through the sender's
    # `_record_failure`, so `export_status().last_error` names the real cause
    # next to `last_manifest_error` instead of the platform's confusing
    # "manifest_id does not exist".
    raise RuntimeError(
        "decimalai: manifest registration for agent %r is still refused after "
        "%d attempts; trace %s was NOT sent rather than shipped under an id the "
        "platform never stored. See decimalai.export_status()."
        % (
            getattr(trace, "agent_name", "?"),
            len(_MANIFEST_RETRY_BACKOFFS_S),
            getattr(trace, "id", "?"),
        )
    )


# ---- versions registered by hand ----------------------------------------

#: What ``register_manifest()`` was told of each agent in this process.
_declared: Dict[str, Dict[str, Any]] = {}


def declare(agent_name: str, **parts: Any) -> None:
    """From now on the agent's runs go under what a person wrote down of it, see :func:`version_of`."""
    _declared[agent_name] = {name: part for name, part in parts.items() if part}


def declared(agent_name: str) -> Dict[str, Any]:
    """What a person wrote down of this agent, by the names of ``register_manifest()``'s arguments."""
    return _declared.get(agent_name, {})


#: The kinds of parts an agent can have, as a version names those it may not hold all of, and the type
#: of such a part. ``flush_manifest_for_ci()`` names what it couldn't read by the same words.
_KINDS = {
    "tools": "tool", "model": "model", "prompt": "prompt", "subagents": "subagent", "skills": "skill", "guardrails": "guardrail",
    **{kind: kind for kind in ("output_schema", "context_config", "workflow", "behavioral_policy", "environment")},
}


def version_of(agent_name: str, *, shows: Iterable[str] = (), **shown: Any) -> Any:
    """The version of the agent that a run belongs to: what its runs show of it, unless somebody declared it.

    A kind of part that ``register_manifest()`` was given counts as given, also when a run uses
    another tool or model. That run breaks the contract; the agent is the same. The version used
    to be what the run showed, so the first run replaced the contract and nothing was ever held
    to it.

    Runs don't show everything. Traced by hand, they show the tools they called and never the prompt.
    So the version says under ``not_shown`` which kinds it may not hold all of. Without that, an agent
    nobody had touched was told that a tool was gone, each time it was started again and asked
    something else first. ``shows`` names the kinds that these runs show whenever there are any: one
    that isn't there doesn't exist. Any other kind counts as shown once there is one, except the
    tools, which may be only those that were called.
    """
    from .schema.manifest import extract_from_config

    said = declared(agent_name)
    version = extract_from_config(agent_name=agent_name, **{**shown, **said})
    by_hand = {part.component_type for part in extract_from_config(agent_name=agent_name, **said).components}
    held = {part.component_type for part in version.components}
    summary = {**(version.component_summary_json or {}), "not_shown": [
        word for word, kind in _KINDS.items()
        if word not in shows and kind not in by_hand and (kind == "tool" or kind not in held)]}
    if version.is_closed_world and held - by_hand:  # nobody promised these, so no run is held to them
        summary["observed"] = sorted(held - by_hand)
    version.component_summary_json = summary
    return version


# ---- versions the platform refused to store ------------------------------
#
# What waits is a run for ITS version. Until 2026-12-24 most adapters kept one
# refused registration per AGENT, so an agent that went back and forth between two
# versions (two models tried side by side) had the runs of its other version held
# as well, and what had waited was filed under whichever version came last, or
# given up together with it.

def _is_final(refusal: Optional[BaseException]) -> bool:
    """Whether waiting cannot change this answer: a wrong key, a used-up plan, a version the platform won't take.

    There is one sender. While it waits a minute for nothing, every other run waits behind.
    """
    from ._client import DecimalQuotaExceededError

    if isinstance(refusal, DecimalQuotaExceededError):
        return True
    status = getattr(getattr(refusal, "response", None), "status_code", None)
    if isinstance(status, int):
        return 400 <= status < 500 and status not in (408, 409, 425, 429)
    return "401" in str(refusal) or "403" in str(refusal)


class _RefusedVersion:
    """A version of an agent that the platform refused to store, shared by every run that waits for it."""

    def __init__(
        self, snapshot: Any, refusal: BaseException, remember: Callable[[Any, str], None]
    ) -> None:
        self.snapshot = snapshot
        self.refusal = refusal
        self.remember = remember
        self.stored_id: Optional[str] = None

    def ask_again(self) -> Optional[str]:
        """Ask the platform once more: the id it stored the version under, or None while it can't."""
        try:
            answer = _get_client().register_manifest(self.snapshot)
        except Exception as exc:  # noqa: BLE001 - whatever it is, the run goes on waiting
            self.refusal = exc
            if _is_final(exc):
                raise self.given_up() from exc
            return None
        stored = answer.get("manifest_id") if isinstance(answer, dict) else None
        if not stored:
            return None
        self.stored_id = str(stored)
        self.remember(self.snapshot, self.stored_id)
        return self.stored_id

    def given_up(self) -> RuntimeError:
        return RuntimeError(
            "decimalai: the platform won't store this version of agent %r (%s: %s); its trace was NOT sent. "
            "See decimalai.export_status()."
            % (self.snapshot.agent_name, type(self.refusal).__name__, str(self.refusal)[:200])
        )


#: The id a run carries while its version is refused -> that version.
_refused_versions: "OrderedDict[str, _RefusedVersion]" = OrderedDict()
_refused_lock = threading.Lock()
_MOST_REFUSED_VERSIONS = 1_000


def version_refused(
    snapshot: Any, refusal: BaseException, remember: Callable[[Any, str], None]
) -> str:
    """The platform refused to store this version. Returns the id its run carries until it is stored.

    The platform doesn't know that id: send the run with :func:`submit_trace`, which holds it
    and has the background sender ask again. ``remember(snapshot, manifest_id)`` runs there once
    the version is stored, so that the agent's next run doesn't register it again.
    """
    _sender.record_manifest_error(refusal)
    local_id = str(snapshot.id)
    shape = (snapshot.agent_name, snapshot.manifest_hash)
    with _refused_lock:
        version = next((known for known in reversed(_refused_versions.values())
                        if (known.snapshot.agent_name, known.snapshot.manifest_hash) == shape), None)
        if version is None:
            version = _RefusedVersion(snapshot, refusal, remember)
        else:
            version.refusal, version.remember, version.stored_id = refusal, remember, None
        _refused_versions[local_id] = version
        while len(_refused_versions) > _MOST_REFUSED_VERSIONS:
            _refused_versions.popitem(last=False)
    return local_id


def submit_trace(client: Any, trace: Any) -> None:
    """Queue one finished trace. It waits for its version when the platform refused to store that."""
    with _refused_lock:
        version = _refused_versions.get(str(trace.manifest_id))
    if version is None:
        _sender.submit(client.ingest_trace, trace)
    else:
        _sender.submit(_ingest_when_stored, client, trace, version)


def _ingest_when_stored(client: Any, trace: Any, version: _RefusedVersion) -> Any:
    if version.stored_id is None:
        if _is_final(version.refusal):
            raise version.given_up()
        return _ingest_when_manifest_lands(client, trace, version.ask_again)
    # A run that waited before this one got it stored.
    trace.manifest_id = version.stored_id
    return client.ingest_trace(trace)


# ---- atexit summary ----------------------------------------------------

def _emit_shutdown_summary(unsent: int = 0) -> None:
    """Print a one-line stderr summary on process exit IF anything failed.

    Silent on the happy path (sent_count > 0 and failed_count == 0).
    Loud at the right moment — users notice startup banners more than
    mid-session warnings, so flushing the diagnostic at shutdown catches
    "wait, where were my traces?" cases without spamming healthy runs.

    ``unsent`` is how many sends the exit drain gave up on; when there are
    any, that is the one line.
    """
    try:
        st = _sender.status(queue_depth_hint=0)
        if unsent:
            err = st.last_error or st.last_manifest_error
            sys.stderr.write(
                f"decimalai: {unsent} trace{'' if unsent == 1 else 's'} not sent: "
                f"DecimalAI did not respond within {_EXIT_STALL_TIMEOUT_S:g} s of exit"
                + (f" (last error: {err})" if err else "")
                + ".\n"
            )
            return
        if st.failed == 0 and st.sent > 0:
            return  # happy path — stay silent
        if st.failed == 0 and st.sent == 0:
            # User never sent anything; could be a no-op script.
            return
        # Anything failed → emit summary.
        sys.stderr.write(
            "decimalai: shutdown summary — "
            f"{st.sent} trace(s) sent, {st.failed} failed"
            + (f" (last error: {st.last_error})" if st.last_error else "")
            + ". Call decimalai.export_status() for details.\n"
        )
    except Exception:
        # Never crash on the way out.
        pass


def _shutdown() -> None:
    """Flush pending traces, emit summary, clean up. Called via atexit."""
    global _client
    unsent = 0
    try:
        unsent = _sender.shutdown()
    except Exception:
        pass
    try:
        _emit_shutdown_summary(unsent)
    except Exception:
        pass
    # A send the drain gave up on may still be using the client on the
    # sender's thread; closing it under that send gains nothing at exit.
    if _client is not None and not unsent:
        try:
            if hasattr(_client, "close"):
                _client.close()
        except Exception:
            pass


atexit.register(_shutdown)
