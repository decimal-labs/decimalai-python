"""DecimalAI SDK — a registry of agent skills with test results. See what a skill changes, then add it to the agent you already have.

Quick start::

    import decimalai
    decimalai.init()  # reads DECIMAL_API_KEY from env

    # LangChain: traces; the agent's prompt and skills come from its middleware
    decimalai.init(langchain=True)
    from decimalai.langchain import agent_config
    support = agent_config("support")
    agent = create_agent(model, tools=[...], middleware=[support.middleware])

    # Generic / any framework
    @decimalai.trace(agent_name="my-agent")
    def run_agent(query):
        msgs = [{"role": "user", "content": query}]
        resp = openai.chat.completions.create(model="gpt-4o", messages=msgs)
        decimalai.log_llm_call(
            model="gpt-4o",
            input=msgs,
            output={"content": resp.choices[0].message.content},
        )
        return resp.choices[0].message.content
"""

__version__ = "0.32.0"

import atexit
import logging
import os
import signal
import socket
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from .schema.manifest import ManifestSnapshot

logger = logging.getLogger("decimalai")

# Ensures the atexit handler is only registered once even if init() is
# called multiple times (e.g., re-init in a test or after a config change).
_atexit_registered = False
# Same, for the SIGTERM handler installed alongside it.
_sigterm_registered = False


_SIGTERM_DRAIN_TIMEOUT_S = 5.0


def _register_sigterm_flush() -> None:
    """Flush on SIGTERM as well as at exit.

    Python's default SIGTERM disposition terminates the process WITHOUT running
    atexit handlers. SIGTERM is exactly what Cloud Run, Kubernetes, ECS and
    `docker stop` send, so before this every deploy, rolling restart and
    scale-down silently destroyed the tail of the trace stream — measured at
    0 of 40 traces delivered under SIGTERM against 40 of 40 on a clean exit.
    Invisible on a laptop, where `python agent.py` exits normally and Ctrl-C
    raises KeyboardInterrupt (which does run atexit).

    Deliberately conservative:
      * only on the main thread, where signal handlers can be installed at all;
      * never clobbers a handler the user already installed — we chain to it;
      * opt out with DECIMALAI_HANDLE_SIGTERM=0.
    This is what the OpenTelemetry and Sentry SDKs do.
    """
    global _sigterm_registered
    if _sigterm_registered:
        return
    if os.environ.get("DECIMALAI_HANDLE_SIGTERM", "").strip().lower() in (
        "0", "false", "no", "off",
    ):
        return
    if threading.current_thread() is not threading.main_thread():
        return
    try:
        previous = signal.getsignal(signal.SIGTERM)
    except (ValueError, AttributeError, OSError):
        return

    _draining = False

    def _drain() -> None:
        # The OpenTelemetry pipelines first: a CrewAI run is still a queue of
        # spans until they are exported, and the default SIGTERM disposition
        # re-raised below skips the provider's own exit hook, so they would
        # never become a trace at all. Bounded, so a wedged export cannot use up
        # the grace period before SIGKILL.
        _flush_otel_pipelines()
        # Then the BACKGROUND SENDER, then the client buffer. Adapters
        # hand traces to `_sender.submit(...)`, so a trace can be sitting in the
        # executor's queue having never reached the client — flushing only the
        # client leaves those behind. Measured: client-flush alone delivered 2 of
        # 6 on SIGTERM; draining the sender first delivers all of them.
        try:
            from ._config import _sender
            _sender.flush()
        except Exception:  # noqa: BLE001 — a signal handler must not raise
            pass
        _atexit_flush()

    def _handler(signum: int, frame: Any) -> Any:
        nonlocal _draining
        if not _draining:
            _draining = True
            # Offload lock-acquiring I/O to a daemon thread with a hard join cap:
            # acquiring a non-reentrant threading.Lock directly in the signal frame
            # self-deadlocks forever if SIGTERM interrupted the thread holding it.
            try:
                drain_thread = threading.Thread(
                    target=_drain, name="decimalai-sigterm-flush", daemon=True,
                )
                drain_thread.start()
                drain_thread.join(timeout=_SIGTERM_DRAIN_TIMEOUT_S)
            except Exception:  # noqa: BLE001 — a signal handler must not raise
                pass
        if callable(previous) and previous not in (
            signal.SIG_DFL, signal.SIG_IGN,
        ):
            return previous(signum, frame)
        # Restore the default and re-raise so the process still dies of SIGTERM
        # with the conventional 143 exit status rather than continuing to run.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)
        return None

    try:
        signal.signal(signal.SIGTERM, _handler)
        _sigterm_registered = True
    except (ValueError, OSError):
        # Not the main thread of the main interpreter, or the platform refuses.
        return


def _flush_otel_pipelines() -> None:
    """Export what is still queued in the OTel pipelines this SDK assembles from.

    CrewAI's, and the one ``otel.instrument()`` built. A CrewAI run reaches DecimalAI as spans, queued in a
    ``BatchSpanProcessor`` for up to five seconds before the exporter turns them
    into a trace and hands it to the sender — so a flush that only drains the
    sender can finish before the run's trace exists. Bounded by
    ``decimalai.crewai._FLUSH_TIMEOUT_S``.

    A no-op for a pipeline this SDK did not set up: each module is only looked up,
    never imported, and flushes only the providers it built. Never raises.

    Not called from :func:`_atexit_flush`. At a normal exit those providers have
    already been shut down — and so flushed, by the SDK's bounded
    ``BatchSpanProcessor.shutdown`` — from ``otel._register_flush_atexit``,
    which runs during ``threading._shutdown()``, before any plain ``atexit``
    handler.
    """
    # First the Anthropic and OpenAI runs that closed while a routing decision was still
    # in flight: their trace is sent when the run span ends, at most a few seconds on.
    provider_runs = sys.modules.get(f"{__name__}._provider_run")
    if provider_runs is not None:
        try:
            provider_runs._drain_finishing()
        except Exception:  # noqa: BLE001 — flushing must never raise into the caller
            logger.debug("provider run drain failed", exc_info=True)
    crewai = sys.modules.get(f"{__name__}.crewai")
    if crewai is not None:
        try:
            crewai._flush_tracing()
        except Exception:  # noqa: BLE001 — flushing must never raise into the caller
            logger.debug("CrewAI trace pipeline flush failed", exc_info=True)
    # And the pipeline `init(otel=True)` / `otel.instrument()` built, which is what
    # carries a framework traced only through OTel (Strands, Microsoft Agent Framework).
    otel = sys.modules.get(f"{__name__}.otel")
    if otel is not None:
        try:
            otel.flush_installed()
        except Exception:  # noqa: BLE001
            logger.debug("OTel trace pipeline flush failed", exc_info=True)


def _atexit_flush() -> None:
    """Flush any buffered traces on interpreter shutdown.

    The DecimalAI client buffers up to 50 traces before auto-flushing.
    Scripts that exit before reaching the threshold would silently drop
    their traces — this handler is the safety net.

    Must never raise: atexit handlers run during shutdown when the
    interpreter may already be in a degraded state.

    ``flush()`` keeps the buffer when the failure was transient (a 503, a
    connection blip) so a later flush can still deliver it — but this IS the
    last flush. ``discard_undelivered`` turns that "kept for next time" into an
    explicit "these N traces were lost", which is the only honest thing to say
    on the way out.
    """
    try:
        from . import _config as _cfg
        client = getattr(_cfg, "_client", None)
        if client is not None:
            client.flush()
            client.discard_undelivered("Exiting")
    except Exception:
        # Swallow — atexit shouldn't crash a process that's already exiting.
        pass


def last_send_error() -> Optional[BaseException]:
    """Return the most recent background-send failure, if any.

    Returns the exception captured by ``BackgroundSender`` the last time
    a queued trace failed to reach the backend, or None if no failure
    has been recorded yet.

    Added alongside the change that raised failed-send logging from
    DEBUG to WARNING, so a rejected trace is never silent. The log line
    tells the operator something failed; this helper lets a program
    assert it in tests / CI / production health checks::

        decimalai.flush()
        if (err := decimalai.last_send_error()) is not None:
            raise RuntimeError(f"Trace ingest failed: {err}")

    Prefer ``decimalai.export_status()`` for richer programmatic state
    (counts, streaks, timestamps). This function is kept for backward
    compatibility with code that pre-dates the structured surface.
    """
    try:
        from . import _config as _cfg
        sender = getattr(_cfg, "_sender", None)
        if sender is None:
            return None
        return getattr(sender, "_last_send_error", None)
    except Exception:
        return None


def export_status():
    """Return the current export-side state as an ``ExportStatus`` snapshot.

    Use this for production health checks, CI assertions, or any
    monitoring code that needs to answer "are my traces actually
    arriving at the backend?" without grepping logs.

    Example::

        st = decimalai.export_status()
        if st.consecutive_failures >= 3:
            alert_oncall(f"DecimalAI traces failing: {st.last_error}")

    Returns an ``ExportStatus`` dataclass with ``sent``, ``failed``,
    ``queue_depth``, ``consecutive_failures``, ``last_error``,
    ``last_error_at``, and ``last_success_at`` fields.

    No-op safe: returns a zero-filled ``ExportStatus`` if ``init()``
    hasn't been called.
    """
    from . import _config as _cfg
    from ._config import ExportStatus

    sender = getattr(_cfg, "_sender", None)
    if sender is None:
        return ExportStatus(
            sent=0,
            failed=0,
            queue_depth=0,
            consecutive_failures=0,
            last_error=None,
            last_error_at=None,
            last_success_at=None,
        )
    return sender.status()


def routing_status():
    """Is skill routing actually working in this process?

    The companion to :func:`export_status`, and it answers the question a 200
    response cannot. When the platform is slow, a hot-path routing call times
    out, `smart_route` degrades to an EMPTY menu, and the agent answers without
    skills — successfully. Nothing raises, nothing 500s, and the only symptom is
    that answers quietly get worse.

    That state ran for 21 hours across 93 agents on 2026-09-01 with every other
    health signal green. This is how you see it::

        st = decimalai.routing_status()
        if not st.healthy:
            alert_oncall(f"agents running without skills: {st.last_error!r}")

    Fields: ``healthy``, ``breaker_open``, ``consecutive_failures``,
    ``timeouts``, ``opens``, ``suppressed``, ``read_budget_s``, ``last_error``,
    ``last_error_at``, ``last_success_at``.

    No-op safe: reports healthy before any routing call has been made.
    """
    from .skill_router import routing_status as _rs

    return _rs()


def on_export_error(callback) -> None:
    """Register a callback fired on each background trace-export failure.

    The callback is called from the background sender thread, so user
    code must be thread-safe. Signature::

        def cb(exc: BaseException, trace_id: Optional[str]) -> None: ...

    Multiple callbacks are supported (called in registration order).
    Exceptions raised by the callback are swallowed (logged at DEBUG)
    so one bad alerter doesn't break the chain.

    Use this to route export failures to Sentry, Datadog, PagerDuty, or
    any production alerting surface::

        decimalai.on_export_error(lambda exc, tid: sentry_sdk.capture_exception(exc))

    No-op safe: if ``init()`` hasn't been called yet, the callback is
    discarded (registration is not buffered). Call ``init()`` first.
    """
    from . import _config as _cfg
    sender = getattr(_cfg, "_sender", None)
    if sender is None:
        logger.warning(
            "decimalai.on_export_error called before init(); callback discarded."
        )
        return
    sender.register_error_callback(callback)


def flush() -> None:
    """Synchronously flush any buffered traces.

    The atexit handler at `_atexit_flush` is the safety net for normal
    interpreter shutdown, but it doesn't fire in environments where the
    process is killed before atexit runs: CI runners that SIGKILL on
    timeout, async event loops that exit before the handler completes,
    daemonized workers, Jupyter kernels restarted via interrupt. Calling
    this explicitly before exit/teardown guarantees the buffered traces
    reach the backend.

    No-op if `init()` hasn't been called.

    Before this addition, `decimalai.flush()` raised AttributeError —
    users had to reach into the private `_config._client.flush()` path.

    It also drains the background-sender queue (`_config._sender.flush()`),
    not just the batch buffer. Earlier, `decimalai.flush()` only drained
    the `_client._trace_buffer` batch path — the per-trace
    `auto_send=True` route (used by `start_trace`) went through
    `_sender.submit()` and was NOT awaited. Closing the gap means
    `last_send_error()` returns a meaningful value right after a
    `flush()` call, instead of only after atexit-shutdown.

    With CrewAI tracing on (``init(crewai=True)`` or
    ``decimalai.crewai.instrument()``), it first exports the CrewAI runs whose
    spans are still queued in the OpenTelemetry batch processor, waiting at
    most five seconds — so the run's trace has been assembled, handed to any
    ``on_trace`` observer, and queued before the sender is drained. Before
    that, a short-lived process could report on a run whose trace did not exist
    yet. Processes that never set up CrewAI tracing are unaffected.
    """
    # Before the sender: exporting these spans is what PUTS their trace on it.
    _flush_otel_pipelines()
    try:
        from . import _config as _cfg
        client = getattr(_cfg, "_client", None)
        if client is not None:
            client.flush()
        sender = getattr(_cfg, "_sender", None)
        if sender is not None:
            sender.flush()
            # Emit a one-line summary if anything failed in this batch.
            # Silent on the happy path. The point is to catch "wait, my
            # traces aren't arriving" cases at the moment the user is
            # actively looking (just called flush()) — not buried in a
            # DEBUG log they'd only find in postmortem.
            try:
                st = sender.status()
                if st.failed > 0:
                    logger.warning(
                        "decimalai.flush(): %d trace(s) sent, %d failed%s. "
                        "Call decimalai.export_status() for details.",
                        st.sent,
                        st.failed,
                        f" (last error: {st.last_error})" if st.last_error else "",
                    )
            except Exception:
                pass
    except Exception as e:
        logger.warning("decimalai.flush() failed: %s", e)


def _verify_backend_at_init(
    *,
    base_url: str,
    api_key: str,
    timeout: float,
) -> bool:
    """Probe the backend with the configured key to fail loudly on bad setup.

    Hits ``GET {base_url}/api/v1/auth/verify``:
      - 200          → cache ``require_manifest_on_ingest`` on the global
                       config and return.
      - 401 / 403    → raise ``DecimalConfigError`` with a clear message —
                       the user almost certainly has a typo or revoked key.
      - other 4xx    → log warning, do not raise (the SDK can still try
                       to send; the backend might just be missing the
                       /auth/verify route, which is the case for older
                       backends).
      - 5xx          → log warning, do not raise (backend is up but
                       degraded; let the sender retry).
      - timeout      → log warning, do not raise (transient network).
      - connection   → log a warning that names the URL, do not raise. It
                       raised until 0.32, so an outage of ours stopped every
                       customer's program that started during it.

    Returns whether the backend answered.

    Designed to be safe to call at every init; it does one GET and
    populates global config. No state otherwise.
    """
    import urllib.error
    import urllib.request

    from . import _config as _cfg
    from . import _run_line
    from ._config import DecimalConfigError, sdk_user_agent

    url = f"{base_url.rstrip('/')}/api/v1/auth/verify"
    # The version string is built in exactly ONE place (`_config.sdk_user_agent`)
    # and `context="init-verify"` appends to the User-Agent's comment rather
    # than restating the product token, so a startup probe stays
    # distinguishable from steady-state ingest:
    #     decimalai-sdk/<version> (python/<x.y.z>; <sys.platform>; init-verify)
    # The `init-verify` substring survives from the previous format, so any
    # log filter already written against it keeps matching.
    #
    # This calls sdk_user_agent() rather than the full sdk_headers() on
    # purpose: sdk_headers() also sets Content-Type: application/json, which is
    # meaningless on this bodyless GET, and this is the auth path — a
    # regression here fails init() for every user. Changing exactly one header
    # VALUE and adding nothing to the wire is the conservative trade.
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": sdk_user_agent("init-verify"),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            import json
            body = json.loads(resp.read().decode("utf-8"))
            if _cfg._config is not None:
                _cfg._config.backend_require_manifest_on_ingest = bool(
                    body.get("require_manifest_on_ingest", False)
                )
            _run_line.note_workspace(api_key, body.get("workspace_id"))
            logger.debug(
                "decimalai.init: verify ok (scope=%s, strict_mode=%s)",
                body.get("scope"),
                body.get("require_manifest_on_ingest"),
            )
            return True
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise DecimalConfigError(
                f"Invalid API key — the server rejected it ({url}, HTTP {exc.code}). "
                "The key is invalid, revoked, or scoped to a different "
                "workspace. Get a valid key at "
                "https://app.decimal.ai/settings (Settings → API keys). "
                "Pass init(verify=False) to skip this probe."
            ) from exc
        # Older backends may not have /api/v1/auth/verify at all.
        # 404 should not crash init; the sender will surface real
        # failures via export_status() if traces don't land.
        logger.warning(
            "decimalai.init: verify probe got HTTP %d from %s — continuing. "
            "Trace failures will be surfaced via decimalai.export_status().",
            exc.code,
            url,
        )
        return True
    except urllib.error.URLError as exc:
        # A CONNECT-phase timeout arrives here, not in `except TimeoutError` below —
        # urllib wraps it as URLError(reason=TimeoutError). That is the dominant shape
        # when a host is slow, partitioned, or behind a black-holing firewall, so
        # raising on it made the log-and-continue branch reachable only for read-phase
        # timeouts and crash-looped containers on exactly the transient slowness both
        # this function's docstring and init()'s promise to tolerate.
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            logger.warning(
                "decimalai.init: verify probe timed out connecting to %s — continuing. "
                "Trace failures will be surfaced via decimalai.export_status().",
                url,
            )
            return False
        # Connection refused, DNS failure, etc.: the base_url is wrong or
        # the backend is down, and nothing here can tell which.
        logger.warning(
            "decimalai.init: could not reach DecimalAI at %s (%s). Your program goes on. Its runs are "
            "held in memory and sent once DecimalAI answers; what it can't send before it ends is lost. "
            "If this stays, check DECIMAL_BASE_URL and your network.",
            base_url,
            exc.reason,
        )
        return False
    except TimeoutError:
        # Transient network slowness — don't crash. The sender will
        # surface real failures later.
        logger.warning(
            "decimalai.init: verify probe timed out after %.1fs against %s — "
            "continuing. Trace failures will be surfaced via "
            "decimalai.export_status().",
            timeout,
            url,
        )
        return False
    except Exception as exc:
        # Belt-and-suspenders. Init should never crash from the probe
        # except for the explicit raise branches above.
        logger.warning(
            "decimalai.init: verify probe failed unexpectedly (%s: %s) — "
            "continuing without a backend probe. "
            "Use decimalai.export_status() if traces don't appear.",
            type(exc).__name__,
            exc,
        )
        return False


def _edit_distance_within(a: str, b: str, limit: int) -> bool:
    """Bounded Levenshtein — is ``a`` within ``limit`` edits of ``b``?"""
    if abs(len(a) - len(b)) > limit:
        return False
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(
                previous[j - 1] if ca == cb
                else 1 + min(previous[j - 1], previous[j], current[j - 1])
            )
        if min(current) > limit:
            return False
        previous = current
    return previous[-1] <= limit


def _warn_on_near_miss_agent_name(
    *, base_url: str, api_key: str, agent_name: str, timeout: float,
) -> None:
    """Warn when ``agent_name`` looks like a typo of an agent that exists.

    The failure this exists to catch is silent by construction: an agent is
    identified by a bare string, so a user who creates ``refund-bot`` in the UI
    and writes ``refund_bot`` in code gets a SECOND agent. Traces land, the
    dashboard looks healthy, and the skills they attached are never offered —
    with no error anywhere.

    Deliberately near-miss only, not "this agent does not exist". A brand-new
    name that matches nothing is the NORMAL first-run case — every user who
    names an agent in code before it has traces is in it — so warning there
    would be noise on every fresh install and would train people to ignore
    the message. Firing only when a *similar* name already exists keeps the
    signal rare and almost always actionable.

    Best-effort throughout: any failure returns silently. This runs at import
    time in someone's request path, so it must never raise and never block
    for long.
    """
    import json as _json
    import urllib.request

    from ._config import sdk_user_agent

    try:
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/v1/agents?limit=1000",
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": sdk_user_agent(context="init-agent-check"),
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return
            names = [
                a.get("agent_name")
                for a in _json.loads(resp.read().decode("utf-8")).get("agents", [])
                if a.get("agent_name")
            ]
    except Exception:
        return

    if not names or agent_name in names:
        return

    near = [n for n in names if _edit_distance_within(agent_name.lower(), n.lower(), 2)]
    if near:
        logger.warning(
            "decimalai.init: agent_name=%r does not exist in this workspace, but "
            "%s does. If that is the agent you configured in the UI, traces and "
            "skills will land under a DIFFERENT agent and nothing will error. "
            "Fix the name, or ignore this if %r is genuinely new.",
            agent_name,
            " / ".join(repr(n) for n in near[:3]),
            agent_name,
        )


def _activate_crewai_instrumentation(
    tracer_provider: Any, agent_name: Optional[str] = None
) -> None:
    """Activate CrewAI span emission onto the DecimalAI OTEL exporter.

    Installing the exporter alone is not enough for CrewAI: current CrewAI
    does not emit spans to the global TracerProvider on its own, so
    ``init(crewai=True)`` without an active instrumentor captures NOTHING —
    silently. The OpenInference CrewAI instrumentor supplies the agent/task/
    tool spans, and the per-provider OpenInference instrumentors (OpenAI,
    Anthropic, Google GenAI) supply the LLM request detail — model name,
    token counts — for whichever provider SDKs are importable.

    Missing or broken instrumentor packages warn-and-skip, never raise —
    the same contract as the ``openai``/``anthropic``/``google`` init flags
    (see :mod:`decimalai.providers`). A known failure shape: the CrewAI
    instrumentor can require a newer ``opentelemetry`` than CrewAI itself
    pins, in which case activation fails at import/instrument time and the
    warning below is the only signal.
    """
    # Tell the CrewAI adapter its tracing half is in place, so a later
    # `decimalai.crewai.instrument(enable_skill_loader=True)` adds the skill
    # loader without building a second exporter — one no instrumentor would
    # feed. Set before the attempt: a failed activation has already warned
    # below, and repeating it would not change the answer. The agent name goes
    # along for the same reason langchain's does: the traces are filed under
    # it, so the skills must be routed for it — including on a worker thread,
    # where the run-scoped name the OTel rail stamps does not reach.
    from . import crewai as _crewai_adapter

    _crewai_adapter._tracing_installed = True
    if agent_name:
        _crewai_adapter._install_agent_name = agent_name
    try:
        from openinference.instrumentation.crewai import CrewAIInstrumentor
    except ImportError:
        logger.warning(
            "decimalai.init(crewai=True): CrewAI does not emit OpenTelemetry "
            "spans on its own, and the OpenInference CrewAI instrumentor is "
            "not installed — NO CrewAI traces will be captured. Enable it "
            "with: pip install openinference-instrumentation-crewai"
        )
        return
    from . import providers as _providers

    instrumentor = CrewAIInstrumentor()
    try:
        instrumentor.instrument(tracer_provider=tracer_provider)
    except Exception:
        logger.warning(
            "decimalai.init(crewai=True): failed to activate the OpenInference "
            "CrewAI instrumentor — NO CrewAI traces will be captured. This is "
            "usually an opentelemetry version conflict between the "
            "instrumentor and CrewAI's own pins.",
            exc_info=True,
        )
        return
    # A version it does not support is refused without an exception, so the
    # `except` above never sees it. See `providers._refusal`.
    refusal = _providers._refusal(instrumentor)
    if refusal:
        logger.warning(
            "decimalai.init(crewai=True): the OpenInference CrewAI instrumentor "
            "refused the installed CrewAI — NO CrewAI traces will be captured. "
            "Install a CrewAI in the range it names, or a release of "
            "openinference-instrumentation-crewai that supports this one. It "
            "said: %s",
            refusal,
        )
        return
    # The pipeline CrewAI's spans now leave through: links each run to the
    # `start_trace()` it ran inside and to the `on_trace` observer it started
    # with, and makes `decimalai.flush()` push it out. See decimalai/crewai.py.
    _crewai_adapter._wire_tracer_provider(tracer_provider)
    logger.info("DecimalAI tracing enabled for CrewAI (OpenInference instrumentor)")

    # LLM request detail rides on the provider SDK's spans, not CrewAI's.
    # Mirror decimalai.providers' auto mode — instrument every importable
    # provider SDK — but attach to the exporter's provider directly instead
    # of going through providers.instrument(), whose pipeline setup would
    # add a SECOND exporter and double-ingest every trace.
    for pname, spec in _providers._PROVIDERS.items():
        if not _providers._sdk_present(spec.sdk_module):
            continue
        instrumentor_cls = _providers._load_instrumentor(spec)
        if instrumentor_cls is None:
            logger.info(
                "decimalai.init(crewai=True): the %s SDK is present but its "
                "instrumentor isn't — CrewAI traces will lack %s model/token "
                "detail. Enable it with: pip install %s",
                pname, pname, spec.pip,
            )
            continue
        provider_instrumentor = instrumentor_cls()
        already_on = getattr(provider_instrumentor, "is_instrumented_by_opentelemetry", None) is True
        try:
            provider_instrumentor.instrument(tracer_provider=tracer_provider)
        except Exception:
            logger.warning(
                "decimalai: failed to instrument the %s SDK for CrewAI "
                "(continuing)", pname, exc_info=True,
            )
            continue
        refusal = _providers._refusal(provider_instrumentor)
        if refusal:
            cure = _providers._upgrade_command(provider_instrumentor)
            logger.warning(
                "decimalai: CrewAI runs on %s will be saved without their model calls, tokens and "
                "cost: %s can't record the installed %s package.%s It said: %s",
                pname, spec.pip, pname,
                # crewai[anthropic] is what installs an anthropic too old to record, 0.73.
                f" Fix it with: {cure}. CrewAI runs on the newer one too." if cure else "", refusal,
            )
            continue
        # Mark it globally instrumented so a later init(openai=True) doesn't
        # build a second exporter pipeline for a provider already captured.
        _providers._instrumented.add(pname)
        _providers._note_binding(pname, tracer_provider, provider_instrumentor, already_on)
        logger.info("DecimalAI tracing enabled for %s SDK calls (via CrewAI)", pname)


# The two spellings of the key variable live in `_config`, next to the other
# defaults (`SkillRouter` falls back to them too); re-exported here because the
# CLI's skillpkg client and the tests import them from the package.
from ._config import (  # noqa: E402, F401
    _API_KEY_ENV_VARS,
    _api_key_from_env,
    checked_key,
)


def _router_inputs(config: Any) -> tuple:
    """The config an adapter's ``SkillRouter`` is built from.

    Each skill-capable adapter builds one router lazily, from whatever config is
    live at its first use (``_get_skill_router`` in each adapter module), and
    keeps it — 30 s fragment cache and all — for the life of the process. The
    key and base URL decide whose skills it serves; ``inject_skill_body`` and
    ``load_skill_tool`` are folded into its ``inject_body`` at construction.
    """
    return (
        config.api_key,
        config.base_url,
        config.inject_skill_body,
        config.load_skill_tool,
    )


def _drop_adapter_skill_routers() -> None:
    """Forget every adapter's ``SkillRouter``, so the next call builds a new one.

    Called when a re-init changes what those routers were built from. Without
    it, ``init(api_key=B)`` after ``init(api_key=A)`` sent org B's traces with
    B's key while every adapter kept routing with A's — org A's skills in org
    B's prompts, and nothing anywhere saying so.

    Adapters are looked up in ``sys.modules``, never imported: one that has not
    been imported has built no router, and importing it here would pull its
    framework into a process that never asked for it.
    """
    prefix = __name__ + "."
    for name, module in list(sys.modules.items()):
        if not name.startswith(prefix):
            continue
        if getattr(module, "_skill_router_singleton", None) is not None:
            module._skill_router_singleton = None


def _install_crewai_skill_loader() -> None:
    """The skills half of ``init(crewai=True)``.

    Not ``decimalai.crewai.instrument(enable_skill_loader=True)``: that call
    also republishes the run observer, and ``init()`` passing none would drop an
    ``on_trace`` the caller set with ``crewai.instrument(on_trace=...)`` before
    a re-init. The tracing half is already in place — ``init`` just ran
    ``_activate_crewai_instrumentation`` — so only the hook is left to add.
    """
    from . import crewai as _crewai_adapter
    from .skill_router import _warn_if_disk_runtime_detected

    _warn_if_disk_runtime_detected("crewai")
    _crewai_adapter._install_skill_loader()


#: The environment default of ``init(skills=...)``, like
#: ``DECIMALAI_LOAD_SKILL_TOOL`` for ``load_skill_tool``. It exists for
#: ``DECIMAL_AUTO_TRACE``: that path calls the framework flags at import, and a
#: deployment that set it up to need no code change has no ``init()`` call to
#: pass ``skills=False`` to.
_SKILLS_ENV_VAR = "DECIMALAI_SKILLS"
_SKILLS_ENV_OFF = ("0", "false", "no", "off")
_SKILLS_ENV_ON = ("1", "true", "yes", "on")


class _SkillsFromEnv:
    """The default of ``init(skills=...)``: ``DECIMALAI_SKILLS``, else on.

    A sentinel, not ``None``: ``skills=None`` stays a ``TypeError``, so a
    caller can never mean "on" by passing a value that is not a bool.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "<True unless DECIMALAI_SKILLS=0>"


_SKILLS_FROM_ENV: Any = _SkillsFromEnv()



def _skills_from_env() -> bool:
    """``init(skills=...)`` left unset: what ``DECIMALAI_SKILLS`` says.

    Unset or empty is on. ``0``/``false``/``no``/``off`` is off, and so is a
    value this does not recognise, with a warning: the variable exists to opt
    out (on is the default), so a mistyped opt-out must not quietly route every
    message and rewrite every prompt.
    """
    raw = os.environ.get(_SKILLS_ENV_VAR)
    value = (raw or "").strip().lower()
    if not value or value in _SKILLS_ENV_ON:
        return True
    if value not in _SKILLS_ENV_OFF:
        logger.warning(
            "%s=%r is not a value DecimalAI recognises, so the init() framework "
            "flags install tracing only, as for %s=0. Use 0/false/no/off to keep "
            "them to tracing, or 1/true/yes/on (or unset it) to deliver skills.",
            _SKILLS_ENV_VAR, raw, _SKILLS_ENV_VAR,
        )
    return False


def init(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    enabled: bool = True,
    langchain: bool = False,
    openai_agents: bool = False,
    llamaindex: bool = False,
    claude_agent_sdk: bool = False,
    crewai: bool = False,
    autogen: bool = False,
    otel: bool = False,
    openai: bool = False,
    anthropic: bool = False,
    google: bool = False,
    agent_name: Optional[str] = None,
    verify: bool = True,
    verify_timeout: float = 3.0,
    skill_authority: Optional[str] = None,
    inject_skill_body: Optional[bool] = None,
    load_skill_tool: Optional[bool] = None,
    evidence: bool = False,
    evidence_directory: Optional[str] = None,
    skills: bool = _SKILLS_FROM_ENV,
    send_text: Optional[bool] = None,
) -> None:
    """Initialize the DecimalAI SDK.

    Must be called once before using any integration. Configuration is
    resolved in order: explicit parameter → environment variable → default.

    Supported frameworks::

        decimalai.init(langchain=True)       # LangChain / LangGraph
        decimalai.init(openai_agents=True)   # OpenAI Agents SDK
        decimalai.init(llamaindex=True)      # LlamaIndex
        decimalai.init(claude_agent_sdk=True)  # Anthropic Claude Agent SDK
        decimalai.init(crewai=True)          # CrewAI
        decimalai.init(otel=True)            # Any OpenTelemetry framework

    ``crewai`` is the one flag with a skill loader: it both traces and delivers
    the agent's skills, the same install as ``decimalai.crewai.instrument(
    enable_skill_loader=True)`` after a bare ``init()``. ``skills=False``, or
    ``DECIMALAI_SKILLS=0`` in the environment, keeps it to tracing only.
    ``langchain`` and ``openai_agents`` trace only: an agent gets its prompt and
    skills from ``agent_config(name)`` — for LangChain,
    ``create_agent(..., middleware=[decimalai.langchain.agent_config(name).middleware])``;
    for OpenAI Agents, ``decimalai.openai_agents.agent_config(name)``.

    ``decimalai.init(autogen=True)`` still runs, but AutoGen / AG2 is no longer
    a supported integration: the flag is now an alias for ``otel=True`` that
    warns. See :mod:`decimalai.autogen`.

    No-framework direct provider-SDK calls (the one-liner for raw
    ``openai`` / ``anthropic`` / ``google.genai`` usage with no agent
    framework in between)::

        decimalai.init(openai=True)          # trace raw OpenAI SDK calls
        decimalai.init(anthropic=True)       # ...or Anthropic
        decimalai.init(google=True)          # ...or Google GenAI

    Args:
        api_key: API key. Falls back to the ``DECIMAL_API_KEY`` env var, then
            to its accepted alias ``DECIMALAI_API_KEY`` (the spelling the CLI
            also takes). A ``SkillRouter`` built without ``api_key=`` uses
            this one.
        base_url: Backend URL. Falls back to ``DECIMAL_BASE_URL``, then
            ``https://api.decimal.ai``.
        enabled: Set ``False`` to disable all tracing. This is a real kill
            switch: no client is created, and the framework flags below
            (``langchain``/``openai_agents``/``llamaindex``/
            ``claude_agent_sdk``/``otel``/``crewai``/``autogen``) are ignored —
            no adapter is installed, no call is made to the DecimalAI API, and
            no skill files are written to disk. It also stops a skill loader an
            EARLIER ``init()`` installed: while disabled, no message is routed
            and no skill is injected or loaded. A later ``init(enabled=True)``
            turns it back on.
        langchain: If ``True``, trace LangChain / LangGraph. Tracing only since
            0.25: an agent gets its prompt and skills from
            ``decimalai.langchain.agent_config(name).middleware``.
        openai_agents: If ``True``, trace the OpenAI Agents SDK. Tracing only:
            an agent gets its DecimalAI prompt and skills from
            ``decimalai.openai_agents.agent_config(name)``, which you pass into
            your own ``Agent(...)``. ``skills`` does not apply to it.
        llamaindex: If ``True``, instrument LlamaIndex. Tracing only: this
            adapter has no skill loader.
        claude_agent_sdk: If ``True``, instrument Anthropic's Claude Agent SDK
            (``claude-agent-sdk``) by wrapping its ``query()`` stream.
            Anthropic-native. Tracing only: this adapter has no skill loader.
        crewai: If ``True``, instrument CrewAI, and deliver skills into each
            agent's model calls through CrewAI's ``before_llm_call`` hook (see
            ``skills``). CrewAI emits no OTel spans by itself, so this
            activates the OpenInference CrewAI instrumentor (plus provider
            instrumentors for importable LLM SDKs); if
            ``openinference-instrumentation-crewai`` isn't installed, a
            warning explains that no traces will be captured. A crew run
            inside ``start_trace()`` is filed as that trace's child. The
            per-run ``on_trace`` observer is a separate step:
            ``decimalai.crewai.instrument(on_trace=...)``.
        autogen: RETIRED. AutoGen / AG2 is no longer a supported integration —
            this flag now installs the generic OpenTelemetry exporter (exactly
            what ``otel=True`` does) and warns. Kept so existing code keeps
            running; see :mod:`decimalai.autogen` for why, and for the AG2
            one-liners that make AG2 emit spans onto that exporter.
        otel: If ``True``, install a generic OpenTelemetry exporter.
            Use this for any OTEL-compatible framework not listed above.
        openai: If ``True``, auto-trace direct OpenAI SDK calls (no
            framework) via the OpenAI OpenInference instrumentor. Don't
            combine with a framework flag that already traces OpenAI
            (e.g. ``openai_agents``/``langchain``) or the call is captured
            twice — see :mod:`decimalai.providers`.
        anthropic: If ``True``, auto-trace direct Anthropic SDK calls.
            Tracing only, deliberately: this flag is also the tracing half
            under adapters that deliver skills themselves (Pydantic AI on an
            Anthropic model), where a second injector would put every skill in
            the prompt twice. For an agent's prompt and skills on the
            Messages API, use ``decimalai.anthropic.agent_config()``, which turns
            this tracing on for its own runs.
        google: If ``True``, auto-trace direct Google GenAI
            (``google.genai``) SDK calls.
        agent_name: The agent this process traces and routes skills for.
            Falls back to the ``DECIMAL_AGENT_NAME`` env var. It is the
            default wherever a name is not given: the framework flags above,
            a later ``instrument()`` of any adapter, ``start_trace()``,
            ``@trace`` and ``SkillRouter``. On OpenAI Agents it names the trace
            of an agent no agent config built, over ``Agent(name=...)``.
            An explicit name passed to any of those still wins over this one.
        verify: If ``True`` (default), synchronously probe the backend
            during init to (a) validate the API key, (b) detect a
            wrong/unreachable ``base_url``, and (c) cache the backend's
            strict-mode flag so the SDK can warn about
            ``manifest_id``-required misconfigurations at the source.
            Raises ``DecimalConfigError`` on 401/403 — failing loud at
            init beats a silent day of background-send 401s. When nothing
            answers at all, it logs a warning and your program goes on.
            Pass ``verify=False`` in CI / cold-
            start sensitive code paths where the ~50-200ms probe is
            unacceptable.
        verify_timeout: Seconds before the verify probe gives up.
            On timeout, init() logs a warning and continues (does not
            raise) so a transiently slow backend doesn't break startup.
        skills: Whether the ``crewai`` flag also turns on CrewAI's skill
            loader. ``True`` makes the flag form deliver the agent's skills;
            ``False`` installs tracing only, exactly as ``instrument()`` does
            without ``enable_skill_loader``. With ``langchain``, ``False`` says
            the app traces only, so a run with no ``agent_config()`` middleware
            gets no warning. Left unset,
            it falls back to the ``DECIMALAI_SKILLS`` env var (``0``/``false``/
            ``no``/``off`` is ``False``; a value it does not recognise is
            ``False`` too, with a warning), then to ``True``. That variable is
            how ``DECIMAL_AUTO_TRACE`` is kept to tracing only, since that path
            has no ``init()`` call to pass this to. It is this argument's
            default and nothing more: an explicit
            ``instrument(enable_skill_loader=True)`` is not affected. Ignored
            when no skill-capable framework flag is set, and when ``enabled``
            is ``False``. Whatever it says, the LangChain and OpenAI Agents
            adapters read local SKILL.md files (and sync the ones you wrote to
            the platform) only when asked: ``skill_dirs=``, ``disk_sync=True``
            or ``skill_authority="harness"``. No adapter writes skills to disk
            either way: registry skills get there through
            ``decimalai skills add``.
        send_text: ``False`` for an app whose prompts carry private text, such
            as documents a user uploaded. Nothing a person or a model wrote
            leaves the process: traces keep their timings, token counts,
            models, tool names, scores, prompt versions and skill versions,
            and lose every message, completion, preview, tool input and
            output and error message; a manifest keeps each prompt's hash and
            not its text; and runs are ranked without their message, so each
            gets the agent's whole skill list (or the skills it names with
            ``run(skills=[...])``). A LangGraph ``thread_id``, an OpenAI
            Agents SDK ``group_id``, a Google ADK session id or a Pydantic AI
            ``conversation_id``, which can be an email address, is sent as its
            SHA-256 hash: a chat's runs stay together. A ``session_id`` you
            give DecimalAI itself is sent as you gave it. What stays in the
            process is unchanged (``on_trace`` observers, local evaluators).
            Calls that exist to send text (``SkillRouter.smart_route(query)``, dataset uploads,
            trace imports) still do. Unset, it falls back to the
            ``DECIMALAI_SEND_TEXT`` env var (``0``/``false``/``no``/``off`` is
            ``False``), then to ``True``.

    Re-initializing with a different key, base URL, ``inject_skill_body`` or
    ``load_skill_tool`` drops every adapter's cached ``SkillRouter``, so the
    next model call routes with the new configuration.

    Raises:
        TypeError: If ``skills`` is not a bool.
        DecimalConfigError: If ``api_key`` is not provided and not in env,
            OR (when ``verify=True``) if the backend rejects the key
            (401/403).
    """
    import decimalai._config as _cfg

    from ._client import DecimalAIClient
    from ._config import DecimalConfig, DecimalConfigError

    # `skills` is an on/off switch. The adapters' `instrument(skills=[...])` is
    # a list of skill dicts for the manifest, and a list here would otherwise
    # read as truthy — "on" — while meaning something else entirely. Unset, it
    # is the `_SKILLS_FROM_ENV` sentinel, read only where a flag needs it.
    skills_from_env = skills is _SKILLS_FROM_ENV
    if not skills_from_env and not isinstance(skills, bool):
        raise TypeError(
            "decimalai.init(skills=...) takes True or False: whether a framework "
            f"flag also delivers the agent's skills. Got {type(skills).__name__}. "
            "To declare skills for a manifest, pass skills=[...] to the "
            "adapter's instrument() instead."
        )

    # Resolve API key. Env fallback accepts DECIMAL_API_KEY (primary) and
    # DECIMALAI_API_KEY (alias), matching the CLI.
    resolved_key = api_key or _api_key_from_env()
    if isinstance(resolved_key, str):
        resolved_key = checked_key(resolved_key) if enabled else resolved_key.strip()
    if not resolved_key and enabled:
        raise DecimalConfigError(
            "No API key provided. Pass api_key= to decimalai.init() "
            "or set the DECIMAL_API_KEY environment variable."
        )
    if enabled and resolved_key:
        # Warn (don't raise) on unrecognized key shape — keeps custom-deployment
        # keys working while flagging obvious typos like 'sk-...' (OpenAI key).
        if not (resolved_key.startswith("dai_sk_") or resolved_key.startswith("dai_pk_")):
            logger.warning(
                "API key does not look like a DecimalAI key (expected prefix "
                "'dai_sk_' or 'dai_pk_'). Traces will fail at the backend if "
                "the key is invalid. Got prefix: %r",
                resolved_key[:8],
            )

    # Resolve base URL (accept both DECIMAL_BASE_URL and DECIMALAI_BASE_URL, matching the CLI)
    resolved_url = (
        (base_url.strip() if isinstance(base_url, str) else base_url)
        or _cfg._base_url_from_env()
    )

    # Detect CI manifest-extraction mode from env var.
    # When set, framework integrations skip trace emission and the
    # background sender doesn't start. The user's init script is expected
    # to call decimalai.flush_manifest_for_ci() to upload the captured
    # manifest as a regression-check candidate.
    manifest_only = (
        os.environ.get("DECIMALAI_MODE", "").strip().lower() == "manifest_only"
    )

    # explicit param → env var → default. Omit when None so DecimalConfig's
    # env-reading default_factory runs (DECIMALAI_SKILL_AUTHORITY /
    # DECIMALAI_INJECT_SKILL_BODY).
    _config_kwargs = dict(
        api_key=resolved_key,
        base_url=resolved_url.rstrip("/"),
        enabled=enabled,
        manifest_only=manifest_only,
    )
    if skill_authority is not None:
        _config_kwargs["skill_authority"] = skill_authority.strip().lower()
    if inject_skill_body is not None:
        _config_kwargs["inject_skill_body"] = inject_skill_body
    if load_skill_tool is not None:
        _config_kwargs["load_skill_tool"] = load_skill_tool
    if send_text is not None:
        _config_kwargs["send_text"] = bool(send_text)
    if agent_name:
        _config_kwargs["agent_name"] = agent_name
    config = DecimalConfig(**_config_kwargs)
    # From here on `agent_name` is the resolved one (the argument, else
    # DECIMAL_AGENT_NAME), so the flags below install every adapter under the
    # name this config now holds, and the near-miss check covers a typo in the
    # env var as well as in the argument.
    agent_name = config.agent_name
    previous_config = _cfg._config
    previous_client = _cfg._client

    if enabled:
        skip_verify_env = os.environ.get("DECIMALAI_SKIP_VERIFY", "").strip().lower() in (
            "1", "true", "yes", "on",
        )
        new_client = DecimalAIClient(
            api_key=config.api_key,
            base_url=config.base_url,
        )
        # Verify before swapping global state so a bad key
        # never leaves _cfg._config/_cfg._client half-updated or leaks the httpx pool.
        answers = False
        if verify and not manifest_only and not skip_verify_env:
            try:
                answers = _verify_backend_at_init(
                    base_url=config.base_url,
                    api_key=config.api_key,
                    timeout=verify_timeout,
                )
            except BaseException:
                try:
                    new_client.close()
                except Exception:  # noqa: BLE001
                    pass
                raise

        _cfg._config = config
        if previous_config is not None and (
            _router_inputs(previous_config) != _router_inputs(config)
        ):
            _drop_adapter_skill_routers()
        _cfg._client = new_client
        if previous_client is not None and previous_client is not new_client:
            try:
                previous_client.close()
            except Exception:  # noqa: BLE001
                pass
        if evidence and not manifest_only:
            try:
                from .evidence import enable
                enable(config.api_key, config.base_url, evidence_directory)
            except Exception:
                logger.warning("Evidence collection is pending: local exporter unavailable")
        # A re-init means a different key, workspace or base_url. A prompt cached
        # under the previous one must not be served for the same agent name.
        try:
            from ._agent import _reset_prompt_cache
            _reset_prompt_cache()
        except Exception:  # noqa: BLE001 — never let cache hygiene break init()
            logger.debug("prompt cache reset failed", exc_info=True)

        global _atexit_registered
        if not _atexit_registered:
            atexit.register(_atexit_flush)
            _atexit_registered = True
        # atexit alone does not survive SIGTERM, which is how every container
        # runtime stops a process. See _register_sigterm_flush.
        _register_sigterm_flush()

        # Rides the same opt-out as the verify probe: anyone who turned
        # verify off did so to avoid exactly this kind of startup round-trip.
        # Nor is a backend that just didn't answer asked again.
        if answers and agent_name:
            _warn_on_near_miss_agent_name(
                base_url=config.base_url,
                api_key=config.api_key,
                agent_name=agent_name,
                timeout=verify_timeout,
            )

        if manifest_only:
            logger.info(
                "DecimalAI SDK initialized in manifest_only mode "
                "(CI manifest extraction; trace emission suppressed)"
            )
        else:
            logger.info(
                "DecimalAI SDK initialized: base_url=%s",
                config.base_url,
            )
    else:
        _cfg._config = config
        if previous_config is not None and (
            _router_inputs(previous_config) != _router_inputs(config)
        ):
            _drop_adapter_skill_routers()
        _cfg._client = None
        if previous_client is not None:
            try:
                previous_client.close()
            except Exception:  # noqa: BLE001
                pass
        logger.info("DecimalAI SDK initialized in disabled mode (no-op)")

    # Update module-level client ref
    import decimalai as _self
    _self._global_client = _cfg._client

    # Framework auto-install is gated on `enabled`. This is the kill switch:
    # an adapter's instrument() is not a passive no-op — it patches the
    # framework and calls the DecimalAI API to register the agent and sync the
    # skills you wrote. Running any of that after the caller said enabled=False
    # is exactly the behaviour the flag exists to prevent, so the whole block is
    # skipped: no adapter installed, no HTTP call, nothing written to disk.
    if not enabled:
        if langchain or openai_agents or llamaindex or claude_agent_sdk \
                or otel or crewai or autogen:
            logger.info(
                "DecimalAI SDK disabled (enabled=False) — skipping framework "
                "instrumentation; no adapter installed and no skills synced."
            )
    else:
        # `crewai=True` installs tracing AND CrewAI's skill loader. `skills=False`
        # is the tracing-only install, and so is `DECIMALAI_SKILLS=0` when the
        # argument is left unset — the opt-out for `DECIMAL_AUTO_TRACE`, which
        # calls these flags with no `init()` line anyone could add it to. For
        # `langchain=True` it only says whether a run without agent_config() is
        # worth a warning: that flag traces, and nothing more, since 0.25.
        if skills_from_env:
            skills = (
                _skills_from_env()
                if (langchain or crewai)
                else True
            )
            if not skills:
                logger.info(
                    "DecimalAI: %s turns the skill loader off; the init() "
                    "framework flags install tracing only.",
                    _SKILLS_ENV_VAR,
                )
        if langchain:
            from . import langchain as _lc_adapter

            _lc_adapter.instrument(agent_name=agent_name)
            _lc_adapter._say_runs_get_no_skills = bool(skills)

        if openai_agents:
            from .openai_agents import instrument as _oai_install
            _oai_install(agent_name=agent_name)

        # Auto-install LlamaIndex span handler if requested
        if llamaindex:
            from .llamaindex import instrument as _li_install
            _li_install(agent_name=agent_name)

        # Auto-install Claude Agent SDK stream tracing if requested
        if claude_agent_sdk:
            from .claude_agent_sdk import instrument as _cas_install
            _cas_install(agent_name=agent_name)

        # Auto-install OTEL exporter for CrewAI, AutoGen, or generic OTEL.
        # The exporter is shared, but the exporter alone only *receives* spans —
        # CrewAI emits none to the global TracerProvider by default, so that flag
        # must also activate the matching instrumentation or it is a silent no-op
        # (zero traces). `autogen` no longer activates anything: AutoGen/AG2 is
        # not an integration any more, so the flag installs the exporter and
        # warns that the user is on the generic OTel rail.
        if otel or crewai or autogen:
            # Use the manifest-capable exporter (decimalai.otel) — it buffers spans
            # by root span (no per-batch fragmentation) AND registers a manifest
            # from the captured model/tools/prompt, so manifest versioning works
            # for CrewAI/generic-OTel. (The older integrations.otel exporter
            # did neither.)
            from .otel import instrument as _otel_install
            _otel_provider = _otel_install(agent_name=agent_name)
            if crewai:
                _activate_crewai_instrumentation(_otel_provider, agent_name=agent_name)
                # Whether or not activation found its instrumentor: delivery
                # rides CrewAI's own hook, not the spans.
                if skills:
                    _install_crewai_skill_loader()
            if autogen:
                from .autogen import _warn_autogen_not_supported
                _warn_autogen_not_supported()

    # Auto-trace direct provider-SDK calls (no framework) if requested.
    # Each flag enables the matching provider's OpenInference instrumentor,
    # routed through decimalai's OTEL exporter. See decimalai.providers.
    #
    # Tracing only, unlike the framework flags above. The docs pair these with
    # adapters that deliver skills themselves (`init(anthropic=True)` under
    # `decimalai.pydantic_ai`), so a skill loader here would be a second
    # injector on the same model call.
    if openai or anthropic or google:
        from .providers import instrument as _provider_instrument
        _provider_instrument(
            openai=openai,
            anthropic=anthropic,
            google=google,
            agent_name=agent_name,
        )


def send(trace) -> None:
    """Manually send a trace to the backend.

    For advanced usage when ``auto_send=False``.
    """
    from ._config import _get_client

    client = _get_client()
    client.ingest_trace(trace)


def ingest_raw(payload: dict) -> dict:
    """Send a raw trace dict directly to the DecimalAI backend.

    This is the lowest-level interface — pass any dict that conforms
    to the RunTrace JSON schema. No Pydantic model, no SDK overhead.
    Useful for custom pipelines, batch imports, and non-Python sources.

    Args:
        payload: A dict matching the RunTrace JSON schema. Must include
            at minimum ``agent_name``, ``started_at``, ``ended_at``.

    Returns:
        The server response as a dict.

    Raises:
        DecimalConfigError: If the SDK has not been initialized.

    Example::

        import decimalai
        decimalai.init(api_key="...")

        decimalai.ingest_raw({
            "agent_name": "my-agent",
            "status": "success",
            "started_at": "2025-01-01T00:00:00Z",
            "ended_at": "2025-01-01T00:00:01Z",
            "llm_calls": [{"model_name": "gpt-4o", ...}],
        })
    """
    from ._config import _get_client

    client = _get_client()
    return client.ingest_raw_trace(payload)


def ingest_raw_batch(payloads: list) -> dict:
    """Send a batch of raw trace dicts to the DecimalAI backend.

    Args:
        payloads: A list of dicts, each matching the RunTrace JSON schema.

    Returns:
        The server response as a dict.

    Example::

        from datetime import datetime, timezone

        decimalai.ingest_raw_batch([
            {
                "agent_name": "support-agent",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "ended_at": datetime.now(timezone.utc).isoformat(),
                "status": "success",
                "user_input_preview": "How do I reset my password?",
            },
            {
                "agent_name": "support-agent",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "ended_at": datetime.now(timezone.utc).isoformat(),
                "status": "success",
                "user_input_preview": "Where is my receipt?",
            },
        ])
    """
    from ._config import _get_client

    client = _get_client()
    return client.ingest_raw_traces_batch(payloads)


def register_manifest(
    agent_name: str,
    tools: Optional[list] = None,
    prompts: Optional[dict] = None,
    models: Optional[dict] = None,
    subagents: Optional[list] = None,
    output_schema: Optional[dict] = None,
    guardrails: Optional[list] = None,
    context_config: Optional[dict] = None,
    skills: Optional[list] = None,
    workflow: Optional[dict] = None,
    behavioral_policy: Optional[dict] = None,
    environment: Optional[dict] = None,
    version_label: Optional[str] = None,
    contract_mode: str = "closed",
) -> dict:
    """Register an agent manifest for version tracking.

    Call this once at startup, in the program that runs the agent, to declare
    your agent's contract. DecimalAI will hash the manifest and auto-detect
    changes across deployments, triggering compatibility reports.

    The agent's runs then go under this version. Each kind of part you pass
    (tools, models, prompts, ...) counts as you passed it, also when a run
    uses another one. What you leave out is filled in from what the runs show.

    This is the **explicit** manifest registration method — for full
    control over what gets tracked. For automatic detection, use
    ``decimalai.init(langchain=True)`` or ``@decimalai.tool``.

    Args:
        agent_name: Name of the agent.
        tools: List of tool descriptors ``[{"name": ..., "schema": ...}]``.
        prompts: Dict of prompt templates ``{"system": "..."}``.
        models: Dict of model configs ``{"default": {"model": "gpt-4o", ...}}``.
        subagents: List of subagent descriptors ``[{"name": ...}]``.
        output_schema: Output schema dict.
        guardrails: List of guardrail descriptors ``[{"name": ..., "type": ...}]``
            (declares the safety/validation surface; ``"closed"`` mode flags
            missing/failed guardrails in production).
        context_config: Retrieval/memory context descriptor
            ``{"sources": [...], ...}`` (declares the context surface; ``"closed"``
            mode flags undeclared context sources).
        skills: List of skill descriptors ``[{"name": ..., "hash": ...}]``
            (declares the agent's skill set so skill changes are versioned).
        workflow: Workflow/graph topology descriptor ``{"name": ..., "hash": ...}``
            (declares the agent's graph topology so topology changes diff as a
            version change).
        behavioral_policy: Versioned policy-document surface ``{"policy_id",
            "policy_hash", "rules"?}`` — binds the agent to a named policy
            artifact (refund rules, a safety guardrail set, an escalation SOP…)
            by hash. The dict is opaque (hashed whole, or by ``policy_hash``), so
            any change to the bound policy diffs as breaking and a policy flip
            doesn't hide in the prompt hash.
        environment: Deployment/infra surface ``{"deployment_id", "region",
            "infra_image_hash", "runtime_versions", ...}``.
        version_label: Human-readable version label (e.g., ``"v2.1"``).
        contract_mode: ``"closed"`` (default) or ``"descriptive"``.

            * ``"closed"`` — each kind of part you pass is a complete
              list, a contract the agent's runs are held to. The backend flags
              production traces that exercise components outside the manifest
              as contract violations (undeclared tools, out-of-scope models,
              off-schema outputs, undeclared context sources, missing/failed
              guardrails). A kind you leave out isn't checked. This
              is the default because explicit declaration IS the act of
              declaring a contract.
            * ``"descriptive"`` — the manifest records what the agent has,
              but new components in production are not flagged. Useful during
              prototyping when you're still enumerating components.

            Override via ``decimalai.register_manifest(..., contract_mode="descriptive")``
            if you want strict capture without violation detection.

    Returns:
        API response with ``manifest_id`` and compatibility info.

    Raises:
        ValueError: If ``contract_mode`` is not ``"closed"`` or ``"descriptive"``.

    Example::

        import decimalai
        decimalai.init()

        decimalai.register_manifest(
            agent_name="my-agent",
            tools=[{"name": "search", "schema": {"type": "object"}}],
            prompts={"system": "You are a helpful assistant."},
            models={"default": {"provider": "openai", "model": "gpt-4o"}},
        )
    """
    if contract_mode not in ("closed", "descriptive"):
        raise ValueError(
            f"contract_mode must be 'closed' or 'descriptive', got {contract_mode!r}"
        )

    from . import _config
    from ._client import _patiently
    from .schema.manifest import extract_from_config

    declared = dict(
        tools=tools,
        prompts=prompts,
        models=models,
        subagents=subagents,
        output_schema=output_schema,
        guardrails=guardrails,
        context_config=context_config,
        skills=skills,
        workflow=workflow,
        behavioral_policy=behavioral_policy,
        environment=environment,
        version_label=version_label,
        is_closed_world=(contract_mode == "closed"),
    )
    snapshot = extract_from_config(agent_name=agent_name, **declared)
    if _config._is_manifest_only():
        # A pull request's step. What production's runs are held to is up to the code that runs, and
        # this may be the very version it runs, with another contract_mode.
        snapshot.is_closed_world = False
    else:
        snapshot.contract_mode = contract_mode

    try:
        with _patiently():
            response = _config._get_client().register_manifest(snapshot)
    except Exception as exc:
        if not _config._is_final(exc):  # else the agent's runs would wait for a version that never comes
            _config.declare(agent_name, **declared)
        raise
    _config.declare(agent_name, **declared)
    return response


def export_manifest(
    snapshot: "ManifestSnapshot",
    format: str = "agentversion",
    *,
    version_label: Optional[str] = None,
    created_by: Optional[dict] = None,
    parent_manifest_id: Optional[str] = None,
    description: Optional[str] = None,
) -> dict:
    """Export an SDK manifest snapshot to an external manifest format.

    The SDK stores a manifest in component-list shape (:class:`ManifestSnapshot`,
    e.g. from :func:`decimalai.schema.manifest.extract_from_config`). The OSS
    ``agentversion`` tool reads the contract-keyed shape its ``diff`` /
    ``validate`` commands consume. This is the seam between the two: a pure,
    offline conversion that mints a canonical ``amf_<ULID>`` id and emits a dict
    that validates against ``agentversion.AgentManifest``.

    ``agentversion`` is an **optional** dependency — it is never imported unless
    present. When it (and its ``jcs`` dep) is installed, the canonical
    ``jcs-sha256`` hash is computed so the export validates with zero warnings;
    otherwise the SDK's surface hash is carried under an honest algorithm label.

    Args:
        snapshot: The :class:`ManifestSnapshot` to convert.
        format: Target format. Only ``"agentversion"`` is supported today.
        version_label, created_by, parent_manifest_id, description:
            Forwarded to the agentversion exporter (all optional).

    Returns:
        A manifest dict in the requested format.

    Raises:
        ValueError: If ``format`` is not a supported target.

    Example::

        import decimalai
        from decimalai.schema.manifest import extract_from_config

        snap = extract_from_config(
            agent_name="support-agent",
            prompts={"system": "You are a helpful assistant."},
            models={"default": {"provider": "openai", "model": "gpt-4o"}},
        )
        manifest = decimalai.export_manifest(snap)  # -> agentversion dict
    """
    if format == "agentversion":
        return snapshot.to_agentversion(
            version_label=version_label,
            created_by=created_by,
            parent_manifest_id=parent_manifest_id,
            description=description,
        )
    raise ValueError(
        f"Unsupported manifest export format {format!r}; supported: 'agentversion'"
    )


def repair_preview(
    old_manifest_id: str,
    new_manifest_id: str,
    sample_size: int = 5,
) -> dict:
    """Preview mechanical repair rules for a manifest transition.

    Lets you complete the detect→impact→**repair**→export loop from CI/SDK
    without the dashboard. Returns the preview dict from the platform; each rule
    in ``result["rules"]`` is positionally indexed for :func:`repair_apply`.
    Requires :func:`init`.
    """
    from ._config import _get_client

    client = _get_client()
    return client.repair_preview(
        old_manifest_id, new_manifest_id, sample_size=sample_size
    )


def repair_apply(
    old_manifest_id: str,
    new_manifest_id: str,
    approved_rule_indices: Optional[list] = None,
) -> dict:
    """Apply repairs for a manifest transition.

    Applies all eligible rules, or only the given 0-based indices into the
    :func:`repair_preview` ``rules`` array. Returns the repair-batch summary.
    Requires :func:`init`.
    """
    from ._config import _get_client

    client = _get_client()
    return client.repair_apply(
        old_manifest_id, new_manifest_id, approved_rule_indices=approved_rule_indices
    )


def flush_manifest_for_ci(
    agent_name: str,
    *,
    chain: Optional[Any] = None,
    tools: Optional[list] = None,
    prompts: Optional[dict] = None,
    models: Optional[dict] = None,
    subagents: Optional[list] = None,
    output_schema: Optional[dict] = None,
    guardrails: Optional[list] = None,
    context_config: Optional[dict] = None,
    skills: Optional[list] = None,
    workflow: Optional[dict] = None,
    behavioral_policy: Optional[dict] = None,
    environment: Optional[dict] = None,
    version_label: Optional[str] = None,
    output_path: Optional[str] = None,
) -> dict:
    """Upload a manifest as a CI regression-check candidate and write the ID.

    This is the helper your CI init script calls when running under
    ``DECIMALAI_MODE=manifest_only``. It:

    1. Registers the manifest via the standard /api/v1/manifests endpoint
       (the backend stores it; the regression-check service will treat it
       as a candidate when invoked with this manifest_id).
    2. Reads PR context from GitHub Actions environment variables
       (GITHUB_REPOSITORY, GITHUB_HEAD_REF, GITHUB_REF, GITHUB_SHA).
    3. Writes the resulting manifest_id to one of:
       - $GITHUB_OUTPUT (the standard GitHub Actions output mechanism)
       - The path passed in `output_path`, if provided
       - decimal_manifest_id.txt in the current directory (fallback)

       The next step in the GitHub Action workflow reads this ID and
       passes it to the regression-check API.

    Args:
        agent_name: Name of the agent.
        chain: Your built LangChain or LangGraph agent. Its tools, prompt, model
            and answer format are read from it, without running it. What the
            object doesn't show, such as a prompt a middleware writes for each
            question, is recorded as unknown rather than absent, and a warning
            names the argument to pass for it.
        tools, prompts, models, subagents, output_schema, guardrails,
        context_config, skills, workflow, behavioral_policy, environment,
        version_label: Same as register_manifest(). With ``chain``, each one
            passed here is used instead of what ``chain`` shows. What your app
            passed to register_manifest() when it was imported counts too, so
            CI describes the agent as production does. A kind of part you leave
            out is recorded as unknown, and an empty list says there are none.
            Agents traced with start_trace() or decimalai.otel.instrument() list
            the skills in the project's folders: pass
            ``skills=decimalai.skills.discover_skills()`` to have those compared.
            This call never makes a contract: a pull request doesn't change what
            production's runs are held to.
        output_path: Optional explicit file path to write the manifest_id.
            If not provided, falls back to $GITHUB_OUTPUT or
            ./decimal_manifest_id.txt.

    Returns:
        Dict with at minimum:
            - manifest_id (str)
            - pr_context (dict): the PR context derived from env vars
            - output_path (str): where the manifest_id was written

    Raises:
        DecimalConfigError: if SDK is not initialized.
        DecimalAPIError: if DecimalAI refuses the version, for example because of a wrong key.
            While DecimalAI can't be reached it tries for about a minute, then logs an error and
            returns the id anyway, so that the check can say that it did not run.

    Example::

        # In scripts/init_for_decimal.py, called by the GitHub Action
        import decimalai
        decimalai.init()  # picks up DECIMALAI_MODE=manifest_only from env

        from myapp.agent import build_agent
        agent = build_agent()  # captures into framework integration state

        decimalai.flush_manifest_for_ci(
            agent_name="support-agent",
            tools=[...],
            prompts={...},
            models={...},
        )

        # LangChain and LangGraph: read from the agent, no dicts needed.
        from langchain.agents import create_agent
        agent = create_agent("openai:gpt-4o", tools=[...], system_prompt="...")
        decimalai.flush_manifest_for_ci(agent_name="support-agent", chain=agent)
    """
    from . import _config
    from .schema.manifest import extract_from_config

    passed = dict(
        tools=tools,
        prompts=prompts,
        models=models,
        subagents=subagents,
        output_schema=output_schema,
        guardrails=guardrails,
        context_config=context_config,
        skills=skills,
        workflow=workflow,
        behavioral_policy=behavioral_policy,
        environment=environment,
        version_label=version_label,
    )
    # What this step was told, else what the app declares when it is imported, as in production.
    parts = {**_config.declared(agent_name), **{name: part for name, part in passed.items() if part}}
    # A kind of part nobody told it of may well be there, such as the skills in the project's folders. It
    # says which kinds, so that the check doesn't call them removed. An empty list says there are none.
    unread = [{"prompts": "prompt", "models": "model"}.get(name, name) for name, part in passed.items()
              if part is None and name not in parts and name != "version_label"]
    if chain is not None:
        from .integrations.langchain_introspect import read_agent

        read = read_agent(chain, agent_name)
        parts = {"tools": read.tools, "prompts": read.prompts, "models": read.models,
                 "output_schema": read.output_schema, **parts}
        shown = {"tools", "model", "prompt", "output_schema"}.difference(read.unread)
        unread = [part for part in unread if part not in shown]
        arguments = {"tools": "tools=", "model": "models=", "prompt": "prompts="}
        missing = [part for part in arguments if part in unread]
        if missing:
            logger.warning(
                "chain= doesn't show this agent's %s, so the check can't tell when that changes. "
                "Pass %s to flush_manifest_for_ci() as well to have it compared.",
                " or ".join(missing), " and ".join(arguments[part] for part in missing),
            )

    # Never a contract, whatever it was made of: a version is one and the same wherever it is
    # registered, and a check on a pull request must not change what production's runs are held to.
    snapshot = extract_from_config(agent_name=agent_name, **{**parts, "is_closed_world": False})
    if unread:
        snapshot.component_summary_json = {**(snapshot.component_summary_json or {}), "not_recorded": unread}
    response = _register_for_ci(snapshot)

    manifest_id = response.get("manifest_id")
    if not manifest_id:
        raise RuntimeError(
            f"Manifest registration did not return a manifest_id. Response: {response!r}"
        )

    pr_context = _read_github_pr_context()
    written_to = _write_manifest_id_for_ci(manifest_id, output_path)

    logger.info(
        "Manifest %s registered as CI candidate; id written to %s. "
        "Next: run `decimalai regression-check` to compute the impact report.",
        manifest_id,
        written_to,
    )

    return {
        "manifest_id": manifest_id,
        "pr_context": pr_context,
        "output_path": written_to,
        "registration_response": response,
    }


def _register_for_ci(snapshot: Any) -> dict:
    """Register a pull request's version, or let the job go on without it while DecimalAI is down.

    An outage of ours isn't a fault of the pull request. The check itself says so ("check did not run")
    and passes, or fails the job if the workflow sets ``on-error: fail``. This step comes before it, so
    after a minute it hands on the id the version would have had, for the check to come to that.
    """
    import httpx

    from . import _config
    from ._client import DecimalRateLimitError, _one_attempt_per_request

    for pause in (*_config._MANIFEST_RETRY_BACKOFFS_S, None):
        try:
            with _one_attempt_per_request():
                return _config._get_client().register_manifest(snapshot)
        except (httpx.HTTPError, DecimalRateLimitError) as refusal:
            if isinstance(refusal, httpx.HTTPStatusError) and refusal.response.status_code < 500:
                raise  # a wrong key, a plan's limit, a version it won't take: waiting changes nothing
            if pause is None:
                logger.error(
                    "DecimalAI can't be reached (%s: %s), so this version isn't registered and the check "
                    "can't run. This is not your change: run the job again later.", type(refusal).__name__, refusal,
                )
                return {"manifest_id": str(snapshot.id), "action": "unreachable"}
            logger.warning("DecimalAI can't take this version right now (%s). Trying again in %.0fs.", refusal, pause)
            time.sleep(pause)
    raise AssertionError("unreachable")


def _read_github_pr_context() -> dict:
    """Read GitHub Actions PR context from environment variables.

    Returns an empty dict if not running under GitHub Actions or if the
    relevant env vars are missing. Best-effort — callers should treat
    missing fields as expected (e.g., when running via CLI locally).
    """
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if not repo:
        return {}

    pr_number = None
    ref_name = os.environ.get("GITHUB_REF_NAME", "").strip()
    # GITHUB_REF for PRs is "refs/pull/<number>/merge"
    github_ref = os.environ.get("GITHUB_REF", "")
    if github_ref.startswith("refs/pull/"):
        try:
            pr_number = int(github_ref.split("/")[2])
        except (IndexError, ValueError):
            pr_number = None

    return {
        "repo": repo,
        "pr_number": pr_number,
        "branch": os.environ.get("GITHUB_HEAD_REF") or ref_name or None,
        "commit_sha": os.environ.get("GITHUB_SHA", "").strip() or None,
    }


def _write_manifest_id_for_ci(manifest_id: str, output_path: Optional[str]) -> str:
    """Write the manifest_id to a path the next CI step can read.

    Resolution order:
        1. Explicit `output_path` argument
        2. $GITHUB_OUTPUT (standard GitHub Actions output mechanism)
        3. ./decimal_manifest_id.txt (fallback for local CLI use)

    For $GITHUB_OUTPUT, writes in the `key=value` format expected by Actions:
        decimal_manifest_id=<id>

    Returns the path written to.
    """
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(manifest_id)
        return output_path

    github_output = os.environ.get("GITHUB_OUTPUT", "").strip()
    if github_output:
        # Append in key=value format so the next step can `${{ steps.x.outputs.decimal_manifest_id }}`
        with open(github_output, "a", encoding="utf-8") as f:
            f.write(f"decimal_manifest_id={manifest_id}\n")
        return github_output

    fallback = "decimal_manifest_id.txt"
    with open(fallback, "w", encoding="utf-8") as f:
        f.write(manifest_id)
    return fallback


def get_replay_prompts(
    agent_name: str,
    verdict: Optional[str] = None,
    limit: int = 500,
) -> dict:
    """Get stale prompts that need to be re-run through your agent.

    Returns prompts from traces that were classified as needing replay
    after a manifest change. Download these, run them through your
    updated agent, and send the new traces back via the SDK.

    Args:
        agent_name: Agent name to get replay prompts for.
        verdict: Filter by verdict (replay, drop, repair).
                 Defaults to replay + drop.
        limit: Maximum number of prompts (default 500, max 5000).

    Returns:
        Dict with ``agent_name``, ``total``, and ``prompts`` list.

    Example::

        import decimalai
        decimalai.init()

        result = decimalai.get_replay_prompts("my-agent")
        for prompt in result["prompts"]:
            print(prompt["user_input"])
    """
    from ._config import _get_client

    client = _get_client()
    return client.get_replay_prompts(agent_name, verdict=verdict, limit=limit)


def create_replay_batch(
    source_manifest_id: str,
    target_manifest_id: str,
    trace_ids: list,
) -> dict:
    """Create a replay batch from stale traces.

    Groups traces into tasks that can be pulled, replayed externally,
    and submitted back.

    Args:
        source_manifest_id: Manifest the traces were recorded against.
        target_manifest_id: New manifest version to replay against.
        trace_ids: List of trace IDs to include in the batch.

    Returns:
        Dict with ``batch_id``, ``total_tasks``, ``batch_status``.
    """
    from ._config import _get_client

    client = _get_client()
    return client.create_replay_batch(source_manifest_id, target_manifest_id, trace_ids)


def get_replay_batch(batch_id: str) -> dict:
    """Get replay batch progress, including per-task status.

    Args:
        batch_id: The batch ID returned from ``create_replay_batch()``.

    Returns:
        Dict with batch status, progress counts, and task list.
    """
    from ._config import _get_client

    client = _get_client()
    return client.get_replay_batch(batch_id)


def submit_replay_result(
    task_id: str,
    replayed_trace_id: Optional[str] = None,
    eval_score: Optional[float] = None,
    eval_verdict: Optional[str] = None,
    status: str = "completed",
) -> dict:
    """Submit the result of a replay task.

    After re-running a prompt through your updated agent,
    submit the result back so DecimalAI can score it.

    Args:
        task_id: The replay task ID.
        replayed_trace_id: ID of the new trace (auto-captured by SDK).
        eval_score: Optional quality score (0.0 to 1.0).
        eval_verdict: Optional verdict (pass/fail).
        status: Task status (completed/failed/skipped).

    Returns:
        Updated task details with eval results.
    """
    from ._config import _get_client

    client = _get_client()
    return client.submit_replay_result(
        task_id,
        replayed_trace_id=replayed_trace_id,
        eval_score=eval_score,
        eval_verdict=eval_verdict,
        status=status,
    )


def eval(
    trace_id: str,
    name: str,
    score: float,
    *,
    source: str = "custom",
    source_label: Optional[str] = None,
    passed: Optional[bool] = None,
    reason: Optional[str] = None,
    category: str = "quality",
) -> dict:
    """Push a single eval score to a trace.

    This is the simplest way to attach evaluation results to a trace.
    All scores are visible in the dashboard's Evaluation Breakdown card
    grouped by source.

    Args:
        trace_id: The trace to attach the score to.
        name: Metric name (e.g., "factual_accuracy", "coherence").
        score: Score value between 0.0 and 1.0.
        source: Eval source identifier. Defaults to "custom".
        source_label: Human-readable display name (e.g., "My RAG Eval").
        passed: Binary pass/fail. Defaults to score >= 0.5.
        reason: Human-readable explanation of the score.
        category: "quality" (default) or "compatibility".

    Returns:
        API response with stored score details and recomputed verdict.

    Example::

        import decimalai
        decimalai.init()

        decimalai.eval(
            trace_id="abc123",
            name="factual_accuracy",
            score=0.75,
            reason="3/4 facts verified against source docs",
        )
    """
    from ._config import _get_client

    client = _get_client()
    score_entry = {
        "name": name,
        "score": score,
        "passed": passed if passed is not None else score >= 0.5,
    }
    if reason:
        score_entry["reason"] = reason

    metadata = {}
    if source_label:
        metadata["source_label"] = source_label

    return client.push_eval_scores(
        trace_id=trace_id,
        source=source,
        scores=[score_entry],
        metadata=metadata or None,
    )


def score(
    trace_id: str,
    name: str,
    value: float,
    reason: Optional[str] = None,
) -> dict:
    """Shorthand for pushing a single eval score.

    Args:
        trace_id: The trace to attach the score to.
        name: Metric name.
        value: Score between 0.0 and 1.0.
        reason: Optional explanation.

    Returns:
        API response.

    Example::

        decimalai.score("abc123", "factual_accuracy", 0.75)
    """
    return eval(
        trace_id=trace_id,
        name=name,
        score=value,
        reason=reason,
    )


def get_eval_breakdown(trace_id: str) -> dict:
    """Get the full eval breakdown for a trace with provenance info.

    Returns scores grouped by source (Manifest Diff, DeepEval, LangSmith,
    Custom, etc.) with icons, labels, and decision reasons.

    Returns:
        Dict with eval_verdict, quality_avg, compat_avg, source_groups,
        and decision_reasons.

    Example::

        import decimalai
        decimalai.init()

        bd = decimalai.get_eval_breakdown("abc123")
        print(f"Verdict: {bd['eval_verdict']}")
    """
    from ._config import _get_client

    client = _get_client()
    return client.get_eval_breakdown(trace_id)


def pull_dataset(
    dataset_id: str,
    path: str,
    *,
    version: Optional[str] = None,
    format: Optional[str] = None,
) -> dict:
    """Download a dataset to a local file for training.

    This is the primary way to get training data from DecimalAI onto disk.
    It handles version resolution, download, and file writing in a single call.

    Args:
        dataset_id: The dataset to download.
        path: Local file path to write to (e.g., ``"./training_data.jsonl"``).
              Parent directories are created automatically.
        version: Which version to pull:

            - ``None`` or ``"latest"`` → the most recent version (default)
            - ``"v3"`` or ``"3"`` → version 3 specifically
            - A full version UUID → that exact version

        format: Export format: ``"jsonl"`` (default) or ``"parquet"``.
                If not specified, inferred from the file extension.

    Returns:
        Summary dict with ``row_count``, ``file_path``, ``bytes_written``,
        ``format``, ``version_id``, and ``dataset_id``.

    Example::

        import decimalai
        decimalai.init()

        # Pull the latest version
        result = decimalai.pull_dataset("ds_abc123", "./training_data.jsonl")
        print(f"Wrote {result['row_count']} rows to {result['file_path']}")

        # Pull a specific version as Parquet
        result = decimalai.pull_dataset(
            "ds_abc123",
            "./data.parquet",
            version="v2",
        )

        # Pull by version number
        result = decimalai.pull_dataset(
            "ds_abc123", "./data.jsonl", version="3"
        )
    """
    from ._config import _get_client

    client = _get_client()
    return client.pull_dataset(
        dataset_id, path, version=version, format=format,
    )


def push_to_hub(
    dataset_id: str,
    repo_id: str,
    *,
    version: Optional[str] = None,
    token: Optional[str] = None,
    private: bool = True,
    commit_message: Optional[str] = None,
    split: str = "train",
) -> dict:
    """Push a DecimalAI dataset to HuggingFace Hub.

    Once pushed, the dataset is immediately loadable by Axolotl, Unsloth,
    TRL, and any tool that supports ``load_dataset()``.

    Args:
        dataset_id: The DecimalAI dataset ID.
        repo_id: HuggingFace repo in ``"org/dataset-name"`` format.
        version: Version to push (``None``/``"latest"``, ``"v3"``, or UUID).
        token: HuggingFace API token. Falls back to ``HF_TOKEN`` env var.
        private: Create a private repo (default ``True``).
        commit_message: Custom commit message.
        split: Dataset split name (default ``"train"``).

    Returns:
        Dict with ``repo_url``, ``repo_id``, ``row_count``,
        ``version_id``, and ``dataset_id``.

    Example::

        import decimalai
        decimalai.init()

        result = decimalai.push_to_hub(
            "ds_abc123", "my-org/support-agent-sft"
        )
        print(f"Pushed to {result['repo_url']}")

        # Now usable in Axolotl, Unsloth, TRL:
        # from datasets import load_dataset
        # ds = load_dataset("my-org/support-agent-sft")
    """
    from .integrations.huggingface import push_to_hub as _push

    return _push(
        dataset_id, repo_id,
        version=version,
        token=token,
        private=private,
        commit_message=commit_message,
        split=split,
    )


def load_hf_dataset(
    dataset_id: str,
    *,
    version: Optional[str] = None,
) -> "Any":
    """Load a DecimalAI dataset as a HuggingFace Dataset object.

    Returns a ``datasets.Dataset`` that plugs directly into TRL,
    Axolotl, Unsloth, or any HuggingFace-compatible trainer — no
    intermediate file needed.

    Args:
        dataset_id: The DecimalAI dataset ID.
        version: Version to load (``None``/``"latest"``, ``"v3"``, or UUID).

    Returns:
        A ``datasets.Dataset`` object.

    Example::

        import decimalai
        decimalai.init()

        ds = decimalai.load_hf_dataset("ds_abc123")
        print(ds)  # Dataset({features: ['messages'], num_rows: 500})

        # Plug into TRL
        from trl import SFTTrainer
        trainer = SFTTrainer(model=model, train_dataset=ds, ...)
    """
    from .integrations.huggingface import load_dataset as _load

    return _load(dataset_id, version=version)


# ── Re-export generic tracing API ──────────────────────────────

# Module-level client reference
import decimalai._config as _cfg  # noqa: E402

from ._evaluation import EvaluationNotApplied  # noqa: E402, F401
from .decorators import tool  # noqa: E402, F401

# Re-export eval adapters from new location — but wrap them so the
# user-facing API auto-fetches the client instead of leaking it as a
# required parameter.
# Before: `decimalai.push_custom_scores(trace_id, scores, source)` →
#   `TypeError: missing 1 required positional argument: 'client'`.
# Now: works exactly like that. The advanced raw-adapter form is
# still available as `decimalai.evals.adapters.push_custom_scores` for
# callers that want to pass their own client.
from .evals import adapters as _adapters  # noqa: E402
from .evals import (  # noqa: E402, F401
    batch_eval,
    evaluate,
    evaluate_async,
)


def push_custom_scores(
    trace_id: str,
    scores: list,
    source: str = "custom",
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Push custom evaluation scores to a DecimalAI trace.

    `client` is fetched from the SDK's initialized state if not passed.
    Most callers should just do `decimalai.init(...)` then call this
    without thinking about the client.
    """
    if client is None:
        from . import _config as _cfg
        client = _cfg._get_client()
    return _adapters.push_custom_scores(client, trace_id, source, scores)


def push_deepeval_results(
    test_results: Any,
    trace_id_field: str = "input",
    client: Optional[Any] = None,
) -> list:
    """Push DeepEval test results as scores. Auto-fetches client if not passed."""
    if client is None:
        from . import _config as _cfg
        client = _cfg._get_client()
    return _adapters.push_deepeval_results(client, test_results, trace_id_field)


def push_langsmith_scores(
    trace_id: str,
    run_scores: list,
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Push LangSmith run scores. Auto-fetches client if not passed."""
    if client is None:
        from . import _config as _cfg
        client = _cfg._get_client()
    return _adapters.push_langsmith_scores(client, trace_id, run_scores)
# Eager, unlike SkillRouter below: `agent_config()` and the binding it returns cost
# the `import decimalai` path nothing (the router and the HTTP client load at call
# time), and `AgentConfig` being a real symbol at import is what makes a misspelt
# attribute fail at the attribute instead of deep inside user code later.
# `load_agent` is the 0.20 name, kept so an old call fails with the new one's name in the error.
from ._agent import (  # noqa: E402, F401
    AgentConfig,
    Conversation,
    Run,
    agent_config,
    load_agent,
)
from ._agent_binding import MissingPromptVariable  # noqa: E402, F401
from .dataset import Dataset  # noqa: E402, F401
from .generic import (  # noqa: E402, F401
    log_llm_call,
    log_skill_activation,
    log_skill_delivered,
    log_skill_loaded,
    log_skill_offered,
    log_tool_call,
    set_routing_id,
    start_trace,
    trace,
)

_global_client = None

def _refresh_global_client():
    """Update _global_client from config (called after init)."""
    global _global_client
    _global_client = getattr(_cfg, '_client', None)


def __getattr__(name: str):
    """Resolve top-level names that are imported lazily on first access.

    `from decimalai import SkillRouter` is the spelling most people reach for
    (and the one the published docs use), but eagerly importing
    `decimalai.skill_router` at module level would pull httpx into every
    `import decimalai`, including the many that never touch skill routing.
    Defining this module-level `__getattr__` (PEP 562) keeps the name working
    while deferring the import — and its cost — to the first attribute access.
    """
    if name == "SkillRouter":
        from .skill_router import SkillRouter
        return SkillRouter
    if name == "AgentNotFoundError":
        # Lazy for the same reason: it lives in `_client`, which imports httpx.
        # Exported at all because it is the one `agent_config()` failure the
        # caller can fix themselves, and catching it should not require
        # string-matching a message or importing a private module.
        from ._client import AgentNotFoundError
        return AgentNotFoundError
    if name == "skills_dir":
        # The managed skills root that `decimalai skills install` writes, for a
        # framework's native skill loader. Lazy because its module is the package
        # manager's, which `import decimalai` has no other reason to load.
        from .skillpkg.project import skills_dir
        return skills_dir
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AgentConfig",
    "Conversation",
    "Run",
    "AgentNotFoundError",
    "MissingPromptVariable",
    "SkillRouter",
    "skills_dir",
    "__version__",
    "init",
    "agent_config",
    "flush",
    "last_send_error",
    "export_status",
    "routing_status",
    "on_export_error",
    "send",
    "eval",
    "score",
    "get_eval_breakdown",
    "register_manifest",
    "export_manifest",
    "flush_manifest_for_ci",
    "repair_preview",
    "repair_apply",
    "get_replay_prompts",
    "create_replay_batch",
    "get_replay_batch",
    "submit_replay_result",
    "pull_dataset",
    "push_to_hub",
    "load_hf_dataset",
    "trace",
    "start_trace",
    "log_llm_call",
    "log_tool_call",
    "log_skill_activation",
    "log_skill_offered",
    "log_skill_delivered",
    "log_skill_loaded",
    "set_routing_id",
    "tool",
    "push_deepeval_results",
    "push_langsmith_scores",
    "push_custom_scores",
    "batch_eval",
    "evaluate",
    "evaluate_async",
    "EvaluationNotApplied",
]


# ── Auto-init from environment variable ────────────────────────
# Setting DECIMAL_AUTO_TRACE=langchain will auto-init and install tracing; =crewai
# adds CrewAI's skill loader unless DECIMALAI_SKILLS=0.

def _auto_init_from_env() -> None:
    """Auto-initialize from environment variables if configured.

    Two paths:
    1. `DECIMAL_AUTO_TRACE=<framework>` — full framework auto-install, the same
       as passing that framework's flag to `init()`: on crewai that includes
       the skill loader.
       `DECIMALAI_SKILLS=0` keeps it to tracing only (`init()` reads it as its
       `skills=` default, and this path passes none).
    2. `DECIMAL_API_KEY` present AND `DECIMAL_AUTOINIT != "false"` — bare
       init() so users get ingest + atexit flush without a line of
       boilerplate. Opt out with `DECIMAL_AUTOINIT=false`.

    The key is read through `_api_key_from_env()`, so `DECIMALAI_API_KEY`
    works here too — otherwise a reader who exported the alias would get the
    "key missing" warning from path 1 and no bare init from path 2, both
    while holding a usable key.
    """
    auto_trace = os.environ.get("DECIMAL_AUTO_TRACE", "").strip().lower()
    api_key = _api_key_from_env()

    _known_auto_trace = (
        "anthropic", "autogen", "crewai", "google", "langchain",
        "llamaindex", "openai", "openai-agents", "otel",
    )
    if auto_trace == "adk":
        # ADK has no process-wide install since 0.20: say so, or this value would
        # quietly trace nothing.
        logger.warning(
            "DecimalAI: DECIMAL_AUTO_TRACE=adk traces nothing since decimalai 0.20. Add "
            "decimalai.adk.DecimalAIPlugin() to your App(plugins=[...]); an agent gets its "
            "prompt and skills from decimalai.adk.agent_config(name)."
        )
    elif auto_trace and auto_trace not in _known_auto_trace:
        hint = ""
        hyphenated = auto_trace.replace("_", "-")
        if hyphenated in _known_auto_trace:
            hint = f" Did you mean {hyphenated!r}?"
        logger.warning(
            "DecimalAI auto-init: unrecognized DECIMAL_AUTO_TRACE=%r — no framework "
            "instrumentation installed.%s Valid values: %s.",
            auto_trace,
            hint,
            ", ".join(_known_auto_trace),
        )
        return
    if auto_trace:
        if not api_key:
            logger.warning(
                "DecimalAI auto-init: DECIMAL_AUTO_TRACE=%s set but DECIMAL_API_KEY is "
                "missing — no auto-tracing active. Set DECIMAL_API_KEY to enable.",
                auto_trace,
            )
            return
        try:
            init(
                langchain=(auto_trace == "langchain"),
                openai_agents=(auto_trace == "openai-agents"),
                llamaindex=(auto_trace == "llamaindex"),
                # `crewai` is its own flag, not `otel`: the exporter alone
                # receives nothing, because CrewAI emits no spans until its
                # instrumentor is activated. `autogen` stays on the generic
                # exporter, as documented.
                crewai=(auto_trace == "crewai"),
                otel=(auto_trace in ("otel", "autogen")),
                # Direct/no-framework provider SDKs. "openai" is the raw SDK;
                # the OpenAI Agents framework is the distinct "openai-agents".
                openai=(auto_trace == "openai"),
                anthropic=(auto_trace == "anthropic"),
                google=(auto_trace == "google"),
            )
            logger.info("DecimalAI auto-initialized via DECIMAL_AUTO_TRACE=%s", auto_trace)
        except Exception:
            logger.warning(
                "DecimalAI auto-init from DECIMAL_AUTO_TRACE=%s failed — no auto-tracing "
                "active. Set logging to DEBUG for the full traceback.",
                auto_trace,
            )
            logger.debug("Auto-init failed", exc_info=True)
        return

    # Bare auto-init: API key present, no framework hint, opt-out not set.
    # Env-var presence is the consent signal; the explicit `=false` flag is
    # for side-effect-sensitive contexts (testing, library callers that
    # want to control init themselves).
    if api_key and os.environ.get("DECIMAL_AUTOINIT", "").strip().lower() != "false":
        try:
            # verify=False is load-bearing. This runs at MODULE SCOPE, before the
            # user's own init(base_url=...) line has executed, so a verifying bare
            # auto-init sends `Authorization: Bearer <key>` to the DEFAULT
            # api.decimal.ai even when the file explicitly configures a different
            # host — a compliance problem for self-hosted or egress-allowlisted
            # deployments, and a blocking round trip nobody asked for. The user's
            # own init() call still verifies; this one has not been requested.
            init(verify=False)
            logger.debug("DecimalAI auto-init from DECIMAL_API_KEY (bare mode)")
        except Exception:
            # Bare init was never explicitly requested (env-var presence is the
            # consent signal), so its failure is informational — a WARNING here
            # prefixes every CLI invocation that imports the package.
            logger.info(
                "DecimalAI bare auto-init failed — call decimalai.init() manually. "
                "Set logging to DEBUG for the traceback."
            )
            logger.debug("Bare auto-init failed", exc_info=True)


_auto_init_from_env()
